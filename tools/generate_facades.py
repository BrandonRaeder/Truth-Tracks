"""Infer compact facade openings without changing mapped footprints/heights.

Tagged materials/colours win. Missing properties remain labelled inference;
this is a reusable initial palette, not a surveyed regional reconstruction.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shapely
from shapely.geometry import Polygon,Point,LineString
from shapely.ops import nearest_points

MATERIALS={'brick':'brick','bricks':'brick','plaster':'plaster','stucco':'plaster','concrete':'concrete','wood':'timber','timber':'timber','metal':'metal','steel':'metal','glass':'glass'}
COLOURS={'white':'#eeeeea','grey':'#808080','gray':'#808080','red':'#993f32','brown':'#73533a','beige':'#d6c8a9','yellow':'#d5c074','blue':'#55758a','green':'#6c7960','black':'#252729'}

def colour(value):
    value=COLOURS.get(str(value).lower(),str(value).lower())
    if not re.fullmatch(r'#[0-9a-f]{6}',value):return None
    def linear(v):return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
    return [linear(int(value[i:i+2],16)/255) for i in (1,3,5)]

def detail(building,roads):
    tags=building.get('tags',{});kind=tags.get('building','yes');polygon=Polygon([p[:2] for p in building['footprint']])
    seed=int(hashlib.sha256((building['id']+'/facade_v1').encode()).hexdigest()[:16],16);rng=random.Random(seed)
    residential=building.get('facade_style',{}).get('type')=='residential'
    use='canopy' if kind in {'roof','carport'} else 'garage' if kind in {'garage','garages','shed'} else 'industrial' if kind in {'industrial','warehouse'} else 'parking' if kind=='parking' else 'residential' if residential else 'commercial'
    tagged=tags.get('building:material','').lower();material=MATERIALS.get(tagged)
    if not material:material=rng.choice(['plaster','timber','brick'] if use=='residential' else ['metal','concrete'] if use=='industrial' else ['brick','plaster','concrete'])
    source='osm_building_material' if tagged in MATERIALS else 'unsupported_tag_fallback' if tagged else 'inferred_from_use'
    tint=colour(tags.get('building:colour'))
    tint_source='osm_building_colour' if tint else 'inferred'
    if tint is None:tint=[1,1,1] if material in {'brick','metal','timber'} else rng.choice([[.85,.80,.68],[.62,.68,.72],[.8,.8,.76],[.45,.48,.42]])
    roof=building.get('roof_detail',{});eaves=roof.get('eaves_height_m',building['height_m'])
    # Keep height evidence intact when levels conflict; only the inferred layout changes.
    raw_levels=tags.get('building:levels','');levels=float(raw_levels) if re.fullmatch(r'\d+(?:\.\d+)?',str(raw_levels)) else 0
    mapped_levels=bool(levels and levels.is_integer() and 1<=levels<=100 and eaves/levels>=2.2)
    floors=int(levels) if mapped_levels else max(1,round(eaves/(3.1 if residential else 3.5)))
    floors_source='osm_building_levels' if mapped_levels else 'inferred_from_eaves; mapped levels absent or inconsistent'
    height_prior=building.get('height_inference',{})
    if not mapped_levels and building.get('height_source')=='inferred_building_diversity_v1' and height_prior.get('generator')=='building_height_prior_v1':
        count=height_prior.get('prior_storeys');storey=height_prior.get('prior_storey_height_m')
        if type(count) is not int or not 1<=count<=100 or not isinstance(storey,(float,int)) or not math.isfinite(storey) or storey<=0 or abs(count*storey-building['height_m'])>1e-5:
            raise ValueError('Invalid inferred building storey rhythm')
        floors=count;floors_source='building_height_prior_v1; explicitly unmeasured storey count'
    floors=min(floors,100);floor_height=eaves/floors
    ring=roof.get('wall_ring',[[*p[:2],building['height_m']] for p in building['footprint']])
    edges=[];front_candidates=[]
    for i,a in enumerate(ring):
        b=ring[(i+1)%len(ring)];dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if length<1e-5:raise ValueError('Degenerate facade edge')
        normal=(dy/length,-dx/length);mid=Point((a[0]+b[0])/2,(a[1]+b[1])/2)
        if roads is not None:
            road=roads.geometries[roads.nearest(mid)];near=nearest_points(mid,road)[1]
            facing=(near.x-mid.x)*normal[0]+(near.y-mid.y)*normal[1]>=0
            score=mid.distance(road)+(0 if facing else 10000)
        else:score=math.hypot(mid.x,mid.y)
        if length>=2.0:front_candidates.append((score,-length,i))
        edges.append({'length_m':length,'top_a_m':a[2],'top_b_m':b[2],'openings':[]})
    front=min(front_candidates)[2] if front_candidates else -1
    for i,edge in enumerate(edges):
        length=edge['length_m'];margin=.45;usable=length-2*margin
        if use=='canopy' or usable<1.1:continue
        bay=2.7 if use=='residential' else 4.2 if use in {'industrial','parking'} else 3.1
        count=max(1,math.floor(usable/bay));spacing=usable/count
        if spacing<1.1:continue
        for floor in range(floors):
            if use in {'industrial','garage'} and floor>0:continue
            for j in range(count):
                entry=i==front and floor==0 and j==count//2
                if use=='garage' and not entry:continue
                if use=='industrial' and not entry and j%3:continue
                opening_kind='garage_door' if entry and use in {'garage','industrial'} else 'door' if entry else 'parking' if use=='parking' else 'window'
                width=min(spacing-.35,3.1 if opening_kind=='garage_door' else 1.0 if entry else 2.8 if use=='parking' else 1.25 if residential else 1.8)
                bottom=floor*floor_height+(0 if entry else .9 if residential else .8)
                top=min((floor+1)*floor_height-.35,bottom+(2.15 if entry else 1.4 if residential else 1.8))
                if width<.6 or top-bottom<.6 or top>min(edge['top_a_m'],edge['top_b_m'])-.2:continue
                center=margin+(j+.5)*spacing
                edge['openings'].append({'x0':center-width/2,'x1':center+width/2,'z0':bottom,'z1':top,'kind':opening_kind})
    requested=tags.get('roof:material','').lower()
    roof_role={'slate':'slate','metal':'metal','metal_sheet':'metal','steel':'metal','roofing_felt':'membrane','asphalt':'shingle','glass':'glass','grass':'grass'}.get(requested)
    if not roof_role:roof_role='shingle' if roof.get('shape')=='gabled' else 'membrane'
    return {'version':1,'use':use,'material':material,'material_source':source,'requested_material':tagged or None,'tint':tint,'tint_source':tint_source,
            'roof_material':roof_role,'roof_material_source':'osm_roof_material' if requested in {'slate','metal','metal_sheet','steel','roofing_felt','asphalt','glass','grass'} else 'unsupported_tag_fallback' if requested else 'inferred_from_shape',
            'requested_roof_material':requested or None,'floors':floors,'floors_source':floors_source,'requested_levels':raw_levels or None,'floor_height_m':floor_height,'entry_edge':front,'edges':edges,
            'openings_source':'procedural inference; no observed window or door locations','palette_scope':'Initial generic palette; regional architectural evidence and facade imagery are not yet available'}

def enrich(scene):
    road_geometries=[LineString([p[:2] for p in r['points']]) for r in scene['roads'] if len(r['points'])>=2]
    roads=shapely.STRtree(road_geometries) if road_geometries else None
    candidates=[];polygons=[Polygon([p[:2] for p in b['footprint']]) for b in scene['buildings']]
    buildings_tree=shapely.STRtree(polygons)
    for b in scene['buildings']:
        f=detail(b,roads);b['facade_detail']=f;i=f['entry_edge']
        if i<0 or f['use'] in {'canopy','industrial','parking'}:continue
        ring=b['roof_detail']['wall_ring'];a,c=ring[i],ring[(i+1)%len(ring)];length=f['edges'][i]['length_m']
        midpoint=[(a[0]+c[0])/2,(a[1]+c[1])/2];normal=[(c[1]-a[1])/length,-(c[0]-a[0])/length]
        camera=[midpoint[j]+normal[j]*max(7,min(12,length*.6)) for j in range(2)]
        if len(buildings_tree.query(Point(camera).buffer(.5),predicate='intersects')):continue
        sight=LineString([camera,[midpoint[j]+normal[j]*.2 for j in range(2)]])
        if len(buildings_tree.query(sight,predicate='intersects')):continue
        candidates.append((math.hypot(*midpoint),{'building_id':b['id'],'camera_xy_m':camera,'look_xy_m':midpoint,'look_height_m':2.1}))
    if candidates:scene['building_inspection']=min(candidates,key=lambda item:item[0])[1]
    return scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    scene=enrich(json.loads(a.scene.read_text()));target=a.output or a.scene;target.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'buildings':len(scene['buildings']),'openings':sum(len(e['openings']) for b in scene['buildings'] for e in b['facade_detail']['edges']),'inspection':scene.get('building_inspection')}))
