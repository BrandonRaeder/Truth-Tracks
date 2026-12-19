"""Mapped distribution poles/spans and bounded, labelled roadside inference.

Never connect arbitrary neighbouring poles or treat buried cables as overhead.
Inferred roadside extensions need a mapped pole anchor; this is an appearance
prior, not recovery of the local electrical network or engineering clearance.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import Point,LineString,Polygon,box
from shapely.ops import unary_union
from prepare_scene import local_point,number
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights

def elements(payload):
    if not payload.lstrip().startswith(b'<'):
        raw=json.loads(payload)['elements']
        nodes={str(e['id']):e for e in raw if e['type']=='node'};ways=[e for e in raw if e['type']=='way']
        for way in ways:
            for ref,point in zip(way.get('nodes',[]),way.get('geometry',[])):
                if point and 'lat' in point:nodes.setdefault(str(ref),{'id':ref,**point,'tags':{}})
        return nodes,ways
    root=ET.fromstring(payload)
    nodes={n.get('id'):{'id':n.get('id'),'lat':float(n.get('lat')),'lon':float(n.get('lon')),'tags':{t.get('k'):t.get('v') for t in n.findall('tag')}} for n in root.findall('node')}
    ways=[{'id':w.get('id'),'nodes':[n.get('ref') for n in w.findall('nd')],'tags':{t.get('k'):t.get('v') for t in w.findall('tag')}} for w in root.findall('way')]
    return nodes,ways

def generate(scene,payload,infer=True):
    if hashlib.sha256(payload).hexdigest()!=scene['source']['raw_sha256']:raise ValueError('OSM source hash mismatch')
    nodes,ways=elements(payload);t=render_terrain(scene)
    bounds=box(t['west_m']+2,t['south_m']+2,t['east_m']-2,t['north_m']-2)
    buildings=unary_union([Polygon([p[:2] for p in b['footprint']]) for b in scene['buildings']]).buffer(1.5)
    water=unary_union([Polygon(r['exterior'],r.get('holes',[])) for r in scene.get('coastal_surface',scene.get('coast',{})).get('water_regions',[])])
    roads=[(r,LineString([p[:2] for p in r['points']])) for r in scene['roads']]
    pavement=unary_union([line.buffer(r.get('width_m',7.4)/2+.3) for r,line in roads])
    poles={};spans=[];used=set();skip={}
    def rejected(reason):skip[reason]=skip.get(reason,0)+1
    def point_free(p):return bounds.contains(p) and not (buildings.intersects(p) or water.intersects(p) or pavement.intersects(p))
    def add_pole(key,xy,tags,source):
        p=Point(xy)
        if not point_free(p):rejected('pole_obstacle_or_boundary');return None
        height=number(tags.get('height'),10.5);height=height if 7<=height<=30 else 10.5
        poles[key]={'id':key,'position':[xy[0],xy[1],0],'height_m':height,'height_source':'osm' if 'height' in tags and number(tags['height'],-1)==height else 'inferred_10.5m','position_source':source,'tags':tags}
        return key
    for key,node in sorted(nodes.items()):
        if node.get('tags',{}).get('power')=='pole':
            xy=local_point(node['lat'],node['lon'],scene['origin']['latitude'],scene['origin']['longitude'])[:2]
            add_pole('osm_node_'+key,xy,node['tags'],'OpenStreetMap mapped node')
    def add_span(a,b,source,key,cables=3):
        pair=tuple(sorted((a,b)))
        if a==b or pair in used:return False
        A=poles[a];B=poles[b];xy=np.array([A['position'][:2],B['position'][:2]]);length=float(np.linalg.norm(xy[1]-xy[0]))
        if not 5<=length<=100:rejected('unsupported_span_length');return False
        line=LineString(xy)
        # Full wire bundle footprint, not just its centreline.
        if line.buffer(1.2).intersects(buildings) or line.intersects(water):rejected('span_building_or_water');return False
        sag=max(.25,min(1.5,length*.018));u=np.linspace(0,1,max(17,math.ceil(length)+1));samples=xy[0]+u[:,None]*(xy[1]-xy[0])
        tops=terrain_heights(t,xy)+np.array([A['height_m'],B['height_m']])-.15
        wire=tops[0]*(1-u)+tops[1]*u-4*sag*u*(1-u)
        clearance=float(np.min(wire-terrain_heights(t,samples)))
        if clearance<6.5:rejected('terrain_clearance');return False
        spans.append({'id':key,'a':a,'b':b,'cables':cables,'sag_m':sag,'diameter_m':.016,'source':source,'minimum_sampled_clearance_m':clearance})
        used.add(pair);return True
    connected=set()
    # Any mapped electrical topology defeats speculative roadside completion,
    # including buried lines and unsupported transmission infrastructure.
    topology_nodes={'osm_node_'+str(n) for w in ways if w.get('tags',{}).get('power') in {'line','minor_line','cable'} for n in w.get('nodes',[])}
    for way in sorted(ways,key=lambda w:str(w['id'])):
        tags=way.get('tags',{})
        if tags.get('power')!='minor_line' or tags.get('location','overhead')!='overhead':continue
        refs=[str(n) for n in way.get('nodes',[])];previous=None;shape=[]
        cables=number(tags.get('cables'),3);cables=int(cables) if cables==int(cables) and 1<=cables<=6 else 3
        for ref in refs:
            node=nodes.get(ref);key='osm_node_'+ref
            if not node:previous=None;shape=[];continue
            xy=local_point(node['lat'],node['lon'],scene['origin']['latitude'],scene['origin']['longitude'])[:2];shape.append(xy)
            if key not in poles:continue
            if previous:
                segment=LineString([poles[previous]['position'][:2],xy])
                if max(segment.distance(Point(p)) for p in shape)<=1:
                    if add_span(previous,key,'OpenStreetMap minor_line topology; inferred sag/attachment/diameter',f"osm_way_{way['id']}_{ref}",cables):connected.update([previous,key])
                else:rejected('unresolved_bent_span')
            previous=key;shape=[xy]
    # Modest completion around isolated observed poles; no city-name rules.
    if infer:
        for anchor in list(poles):
            if anchor in connected or anchor in topology_nodes:continue
            A=poles[anchor];p=Point(A['position'][:2]);candidates=[]
            for road,line in roads:
                tags=road.get('tags',{})
                if tags.get('highway') not in {'tertiary','residential','living_street','unclassified'}:continue
                if tags.get('bridge') not in (None,'no') or tags.get('tunnel') not in (None,'no'):continue
                if line.distance(p)<25:candidates.append((line.distance(p),road['id'],road,line))
            if not candidates:continue
            _,_,road,line=min(candidates,key=lambda item:item[:2]);d=line.project(p)
            before=line.interpolate(max(0,d-.5));after=line.interpolate(min(line.length,d+.5));dx,dy=after.x-before.x,after.y-before.y
            side=1 if dx*(p.y-before.y)-dy*(p.x-before.x)>=0 else -1
            offset=road.get('width_m',7.4)/2+2.5
            for direction in [-1,1]:
                previous=anchor
                for i in range(1,4):
                    distance=d+direction*i*32
                    if not 3<=distance<=line.length-3:break
                    q=line.interpolate(distance);a=line.interpolate(distance-.5);b=line.interpolate(distance+.5);length=math.hypot(b.x-a.x,b.y-a.y)
                    if length<.01:break
                    xy=[q.x-side*(b.y-a.y)/length*offset,q.y+side*(b.x-a.x)/length*offset]
                    if any(Point(xy).distance(Point(old['position'][:2]))<20 for old in poles.values()):break
                    key=f'inferred_{anchor}_{direction}_{i}'
                    if not add_pole(key,xy,{},'inferred roadside extension near mapped pole'):break
                    if not add_span(previous,key,'inferred roadside topology; not surveyed',key+'_span'):
                        del poles[key];break
                    previous=key
    if len(poles)>2000 or len(spans)>3000:raise ValueError('Utility network exceeds bounded scene budget')
    result={'poles':list(poles.values()),'spans':spans,'source_sha256':scene['source']['raw_sha256'],'inference_enabled':infer,'skipped':skip,
            'policy':'Mapped distribution pole/line evidence first. Isolated mapped poles may anchor up to three 32 m roadside spans in either direction; obstacle/terrain checks can stop earlier.',
            'limitations':['Missing inventory and underground distribution are not reconstructed. Transmission towers, transformers and service drops are pending.',
                            'Generic poles, crossarms, insulators and static parabolic sag. No electrical, mechanical, wind-load or regulatory-clearance model.',
                            'Inferred roadside topology, heights, cable counts and dimensions are appearance priors, not surveyed infrastructure.']}
    scene['utilities']=result
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);p.add_argument('--mapped-only',action='store_true');a=p.parse_args()
    s=json.loads(a.scene.read_text());u=generate(s,Path(s['source']['raw_file']).read_bytes(),not a.mapped_only)
    (a.output or a.scene).write_text(json.dumps(s,separators=(',',':')))
    print(json.dumps({'poles':len(u['poles']),'spans':len(u['spans']),'inferred_poles':sum(p['position_source'].startswith('inferred') for p in u['poles'])}))
