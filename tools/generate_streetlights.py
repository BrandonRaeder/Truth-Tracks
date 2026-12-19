"""Import mapped street-lamp positions with explicitly inferred fixture properties.

OSM locations are evidence, not a complete municipal inventory. Missing lamps
remain missing; this pass does not assume that all urban roads are illuminated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from shapely.geometry import LineString,Point,Polygon,box
from shapely.ops import unary_union,nearest_points
from prepare_scene import local_point,number


def generate(scene,payload):
    if hashlib.sha256(payload).hexdigest()!=scene['source']['raw_sha256']:
        raise ValueError('OSM source hash mismatch')
    if payload.lstrip().startswith(b'<'):
        nodes=[{'id':n.get('id'),'lat':float(n.get('lat')),'lon':float(n.get('lon')),'tags':{t.get('k'):t.get('v') for t in n.findall('tag')}} for n in ET.fromstring(payload).findall('node')]
    else:nodes=[n for n in json.loads(payload)['elements'] if n['type']=='node']
    terrain=scene['terrain'];bounds=box(terrain['west_m']+1,terrain['south_m']+1,terrain['east_m']-1,terrain['north_m']-1)
    buildings=unary_union([Polygon([p[:2] for p in b['footprint']]) for b in scene['buildings']])
    roads=unary_union([LineString([p[:2] for p in r['points']]) for r in scene['roads']])
    fixtures=[];skipped={'outside_terrain':0,'inside_building':0,'unsupported_mount':0};mapped=0
    for node in sorted(nodes,key=lambda n:int(n['id'])):
        tags=node.get('tags',{})
        if tags.get('highway')!='street_lamp':continue
        mapped+=1
        p=local_point(node['lat'],node['lon'],scene['origin']['latitude'],scene['origin']['longitude']);point=Point(p[:2])
        if not bounds.contains(point):skipped['outside_terrain']+=1;continue
        if buildings.covers(point):skipped['inside_building']+=1;continue
        if tags.get('lamp_mount',tags.get('light:mount','pole')) not in ('pole','straight_mast','bent_mast'):
            skipped['unsupported_mount']+=1;continue
        height=number(tags.get('height'),-1.)
        height_m=height if 2<=height<=25 else 8.
        aim=[0.,0.]
        if not roads.is_empty:
            near=nearest_points(point,roads)[1];dx,dy=near.x-point.x,near.y-point.y;length=(dx*dx+dy*dy)**.5
            if .2<length<30:aim=[dx/length,dy/length]
        fixtures.append({'id':'osm_node_'+str(node['id']),'position':p,'height_m':height_m,'height_source':'osm' if 'height' in tags and height_m==height else 'inferred_8m','arm_direction_enu':aim,'lumens':8000,'temperature_k':3000,'photometry_source':'inferred generic downward LED cone; no measured IES','position_source':'OpenStreetMap mapped node','tags':tags})
    if len(fixtures)>2000:raise ValueError('Street-lamp count exceeds current bounded runtime limit (2000)')
    scene['street_lighting']={'fixtures':fixtures,'mapped_nodes':mapped,'skipped':skipped,'source_sha256':scene['source']['raw_sha256'],'policy':'Mapped positions only; fixture height, 8000 lm output, 3000 K color and cone are priors unless noted','limitations':['Incomplete OSM inventory; no lamps inferred on unmapped roads','Generic poles and circular light distribution; municipal assets/IES not yet integrated','No maintenance outages, power schedules or sensor-calibrated light output']}
    return scene['street_lighting']


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    scene=json.loads(args.scene.read_text());result=generate(scene,Path(scene['source']['raw_file']).read_bytes());(args.output or args.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({k:v for k,v in result.items() if k!='fixtures'}));print('Prepared fixtures:',len(result['fixtures']))
