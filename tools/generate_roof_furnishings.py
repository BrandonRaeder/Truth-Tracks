"""Bounded, explicitly inferred rooftop equipment and material appearance.

No city-specific rules or downloaded geometry. Existing building envelopes,
facades, roof triangulation and all motion data remain untouched.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box
from generate_facades import colour


def footprint(item):
    x,y,_=item['position_m'];w,d,_=item['scale']
    return translate(rotate(box(-w/2,-d/2,w/2,d/2),item['yaw_degrees'],origin=(0,0)),x,y)


def detail(building):
    tags=building.get('tags',{});roof=building['roof_detail'];facade=building['facade_detail']
    rng=random.Random(int(hashlib.sha256((building['id']+'/roof_furnishings_v1').encode()).hexdigest()[:16],16))
    polygon=Polygon([p[:2] for p in building['footprint']]);role=facade['roof_material']
    tagged=colour(tags.get('roof:colour'));albedo=tagged
    if albedo is None:
        palettes={'membrane':['#c7c5bc','#aaa99e','#626664','#444947'],
                  'shingle':['#565953','#716255','#454a4d','#777770'],
                  'slate':['#535b61','#65685f'],'metal':['#a9b0ac','#757d7d'],
                  'grass':['#526441'],'glass':['#34434b']}
        albedo=colour(rng.choice(palettes[role]))
    result={'version':1,'albedo_linear':albedo,'color_source':'osm_roof_colour' if tagged else 'inferred_generic_material_palette',
            'requested_colour':tags.get('roof:colour'),
            'appearance_note':'Approximate diffuse reflectance; no radiometric calibration or roof imagery inference.',
            'source':'Procedural inference; equipment and parapets are not surveyed. Equipment extends above the stored roof envelope.',
            'modules':[]}
    # Do not furnish unsupported mapped shapes as if their current flat fallback
    # were evidence of a flat roof. Canopies, parking decks and glass/green roofs
    # also require dedicated designs instead of generic mechanical equipment.
    if roof['shape']!='flat' or tags.get('roof:shape','flat')!='flat' or facade['use'] in {'canopy','parking','garage'} or role in {'glass','grass'}:
        return result
    z=max(p[2] for p in roof['vertices']);modules=result['modules']
    def add(kind,x,y,angle,w,d,h,bottom=z):
        item={'kind':kind,'position_m':[x,y,bottom],'yaw_degrees':angle,'scale':[w,d,h]}
        if polygon.buffer(1e-8).covers(footprint(item)):
            modules.append(item);return item
        return None
    # Inset ring keeps the entire straight coping/parapet section on the roof.
    # Tiny/acute segments that cannot fit are omitted, not pushed over neighbours.
    inner=polygon.buffer(-.20,join_style='mitre')
    rings=[inner] if inner.geom_type=='Polygon' else list(inner.geoms) if inner.geom_type=='MultiPolygon' else []
    for part in rings:
        points=list(part.exterior.coords)
        for a,b in zip(points,points[1:]):
            length=math.dist(a,b)
            if length<.5:continue
            angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]));x,y=(a[0]+b[0])/2,(a[1]+b[1])/2
            # A lower rim on houses; commercial flat roofs have an inferred parapet.
            h=.22 if facade['use']=='residential' else .42
            for trim in (0,.1,.25,.5):
                if length-2*trim<.2:break
                candidate={'position_m':[x,y,z],'yaw_degrees':angle,'scale':[length-2*trim,.30,h]}
                if polygon.buffer(1e-8).covers(footprint(candidate)):
                    add('RoofParapet',x,y,angle,length-2*trim,.22,h)
                    add('RoofCoping',x,y,angle,length-2*trim,.30,.045,z+h)
                    break
    safe=polygon.buffer(-1.5)
    if safe.is_empty:return result
    rectangle=list(polygon.minimum_rotated_rectangle.exterior.coords)
    a,b=max(zip(rectangle,rectangle[1:]),key=lambda pair:math.dist(*pair));angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))
    occupied=[];minx,miny,maxx,maxy=safe.bounds
    count=min(12,max(1,int(polygon.area/700)))
    anchor=safe.representative_point();radians=math.radians(angle);cs,sn=math.cos(radians),math.sin(radians)
    cells=sorted(((x,y) for x in range(-4,5) for y in range(-4,5)),key=lambda p:(p[0]**2+p[1]**2,p))
    for index in range(count):
        residential=facade['use']=='residential'
        size=rng.uniform(.85,1.25)
        w,d,h=(.55,.55,.65) if residential else (2.4*size,4.*size,1.4*size)
        # Keep commercial units in a coherent mechanical zone. Expanding
        # concentric candidate rows allow concave footprints without scattering
        # units uniformly over every free square metre of roof.
        for attempt in range(81):
            if residential:x,y=rng.uniform(minx,maxx),rng.uniform(miny,maxy)
            else:
                # Visit the nearest grid cells first, with deterministic ties.
                u,v=cells[attempt][0]*5.,cells[attempt][1]*6.5
                x,y=anchor.x+cs*u-sn*v,anchor.y+sn*u+cs*v
            item={'kind':'RoofVent' if residential else 'RoofHVAC','position_m':[x,y,z],
                  'yaw_degrees':angle,'scale':[w,d,h]}
            p=footprint(item)
            if safe.covers(p) and all(p.distance(other)>=1 for other in occupied):
                modules.append(item);occupied.append(p);break
    return result


def enrich(scene):
    for building in scene['buildings']:building['roof_furnishings']=detail(building)
    return scene


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    scene=enrich(json.loads(args.scene.read_text()));target=args.output or args.scene
    target.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'buildings':len(scene['buildings']),'modules':sum(len(b['roof_furnishings']['modules']) for b in scene['buildings'])}))
