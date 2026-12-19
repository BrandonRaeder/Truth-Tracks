"""Supplement incomplete lamp inventories with explicitly labelled road priors.

Mapped fixtures win. This predicts plausible lamps, not surveyed street furniture
or electrification. Regional nighttime radiance should refine the density prior.
"""
import argparse
import json
import math
from pathlib import Path
from shapely.geometry import LineString,Point,Polygon,box
from shapely.ops import unary_union
from shapely.strtree import STRtree
from generate_streetlights import generate

def supplement(scene):
    lighting=scene['street_lighting'];fixtures=lighting['fixtures']
    buildings=[Polygon([p[:2] for p in b['footprint']]) for b in scene.get('buildings',[])]
    tree=STRtree(buildings);blocked=unary_union(buildings).buffer(.8)
    regions=scene.get('coastal_surface',scene.get('coast',{})).get('water_regions',[])
    water=unary_union([Polygon(r['exterior'],r.get('holes',[])) for r in regions])
    t=scene['terrain'];bounds=box(t['west_m']+2,t['south_m']+2,t['east_m']-2,t['north_m']-2)
    road_specs=[]
    for road in scene['roads']:
        line=LineString([p[:2] for p in road['points']]);road_specs.append((road,line))
    pavement=unary_union([line.buffer(r.get('width_m',7.4)/2+.3) for r,line in road_specs])
    existing=[Point(f['position'][:2]) for f in fixtures];inferred=[]
    for road,line in sorted(road_specs,key=lambda pair:pair[0].get('id','')):
        tags=road.get('tags',{});kind=tags.get('highway')
        if tags.get('lit')=='no' or tags.get('tunnel') not in (None,'no') or tags.get('bridge') not in (None,'no'):continue
        if kind not in {'primary','secondary','tertiary','residential','living_street','unclassified'}:continue
        for i in range(max(0,math.floor((line.length-8)/32))):
            d=16+i*32;p=line.interpolate(d);before=line.interpolate(max(0,d-.5));after=line.interpolate(min(line.length,d+.5))
            dx,dy=after.x-before.x,after.y-before.y;length=math.hypot(dx,dy)
            if length<.01:continue
            area=p.buffer(65);near=[buildings[j] for j in tree.query(area,predicate='intersects')]
            evidence='osm_lit_yes' if tags.get('lit')=='yes' else 'inferred_built_frontage'
            if evidence!='osm_lit_yes' and (len(near)<3 or sum(b.intersection(area).area for b in near)<500):continue
            offset=road.get('width_m',7.4)/2+2.2
            for side in ((1 if i%2==0 else -1),(-1 if i%2==0 else 1)):
                q=Point(p.x-side*dy/length*offset,p.y+side*dx/length*offset)
                if not bounds.contains(q) or blocked.intersects(q) or water.intersects(q) or pavement.intersects(q):continue
                if any(q.distance(old)<24 for old in existing):continue
                toward=[(p.x-q.x)/offset,(p.y-q.y)/offset];norm=math.hypot(*toward) or 1.
                toward=[max(-1.,min(1.,round(c/norm,6))) for c in toward]  # unit and within [-1, 1]: scene validation rejects |c| > 1 from rounding
                inferred.append({'id':f"inferred_{road['id']}_{i}",'position':[q.x,q.y,0],'height_m':8,'height_source':'inferred_8m','arm_direction_enu':toward,'lumens':6500,'temperature_k':3000,'photometry_source':'inferred generic LED, not measured IES','position_source':evidence,'tags':{},'road_id':road['id']})
                existing.append(q);break
    fixtures.extend(inferred)
    if len(fixtures)>2000:raise ValueError('Combined lamp count exceeds bounded runtime limit')
    lighting['inferred_fixtures']=len(inferred)
    lighting['policy']='Mapped positions first; supplement lit=yes or dense built frontage at 32 m spacing, excluding water/buildings/pavement, mapped/inferred neighbours, explicit unlit roads, bridges and tunnels.'
    lighting['limitations']=['Inferred positions and building-density lighting prior are not surveyed assets or validated regional electrification.','Generic poles, LED cones and photometry; no measured IES, maintenance outages or power schedules.','Global nighttime-radiance and light-pollution integration pending.']
    return lighting

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    s=json.loads(a.scene.read_text());generate(s,Path(s['source']['raw_file']).read_bytes());r=supplement(s)
    (a.output or a.scene).write_text(json.dumps(s,separators=(',',':')))
    print(json.dumps({'mapped':len(r['fixtures'])-r['inferred_fixtures'],'inferred':r['inferred_fixtures']}))
