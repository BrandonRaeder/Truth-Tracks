"""Derive roof surfaces and facade styles from tags and footprint geometry.

Surveyed/tagged dimensions remain distinguished from explicitly inferred detail.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from shapely.geometry import Polygon, LineString
from shapely.ops import split
from geometry import triangulate
from prepare_scene import number


def detail(building):
    polygon=Polygon([p[:2] for p in building['footprint']]);tags=building.get('tags',{})
    rng=random.Random(int(hashlib.sha256(building['id'].encode()).hexdigest()[:16],16))
    rectangle=list(polygon.minimum_rotated_rectangle.exterior.coords)[:-1]
    edges=[(rectangle[(i+1)%4][0]-p[0],rectangle[(i+1)%4][1]-p[1]) for i,p in enumerate(rectangle)]
    long=max(edges,key=lambda p:math.hypot(*p));length=math.hypot(*long);axis=(long[0]/length,long[1]/length);normal=(-axis[1],axis[0]);center=polygon.minimum_rotated_rectangle.centroid
    half_width=min(math.hypot(*p) for p in edges)/2
    compactness=polygon.area/polygon.minimum_rotated_rectangle.area
    residential=tags.get('building') in {'house','detached','semidetached_house','terrace','residential'} or (tags.get('building')=='yes' and polygon.area<220 and building['height_m']<11)
    requested=tags.get('roof:shape')
    gable=requested=='gabled' or (not requested and residential and compactness>.86 and half_width>2)
    rise=min(building['height_m']*.32,half_width*math.tan(math.radians(number(tags.get('roof:angle'),rng.uniform(22,36))))) if gable else 0
    if gable:rise=max(.6,min(number(tags.get('roof:height'),rise),building['height_m']*.45))
    # Explicit total height includes the roof. Floor-count/default estimates
    # describe wall storeys, so add the inferred roof rather than shrinking them.
    eaves=building['height_m']-rise if building.get('height_source')=='osm_height' else building['height_m']
    def height(x,y):return eaves+rise*max(0,1-abs((x-center.x)*normal[0]+(y-center.y)*normal[1])/half_width)
    ridge=LineString([(center.x-axis[0]*length*2,center.y-axis[1]*length*2),(center.x+axis[0]*length*2,center.y+axis[1]*length*2)])
    pieces=list(split(polygon,ridge).geoms) if gable else [polygon]
    vertices=[];indices=[]
    for piece in pieces:
        points=[[x,y,height(x,y) if gable else building['height_m']] for x,y in list(piece.exterior.coords)[:-1]]
        # Ear clipping normalizes to CCW; keep vertex indexing consistent with it.
        area=sum(points[i][0]*points[(i+1)%len(points)][1]-points[(i+1)%len(points)][0]*points[i][1] for i in range(len(points)))
        if area<0:points.reverse()
        offset=len(vertices);indices.extend(offset+i for i in triangulate(points));vertices.extend(points)
    wall=[]
    ring=building['footprint']
    for i,a in enumerate(ring):
        b=ring[(i+1)%len(ring)];wall.append([a[0],a[1],height(a[0],a[1]) if gable else building['height_m']])
        if gable:
            da=(a[0]-center.x)*normal[0]+(a[1]-center.y)*normal[1];db=(b[0]-center.x)*normal[0]+(b[1]-center.y)*normal[1]
            if da*db<-1e-8:
                t=da/(da-db);x=a[0]+(b[0]-a[0])*t;y=a[1]+(b[1]-a[1])*t;wall.append([x,y,height(x,y)])
    palettes=[[.48,.43,.34],[.34,.38,.36],[.53,.52,.46],[.32,.18,.12],[.20,.23,.25],[.43,.36,.26]]
    building['roof_detail']={'shape':'gabled' if gable else 'flat','source':'osm_roof_shape' if requested in {'gabled','flat'} else 'inferred','eaves_height_m':eaves,'vertices':vertices,'triangles':indices,'wall_ring':wall}
    building['facade_style']={'type':'residential' if residential else 'commercial','base_color':rng.choice(palettes),'roof_color':rng.choice([[.09,.10,.11],[.16,.13,.11],[.19,.20,.18]]),'floor_height_m':3.1,'bay_width_m':rng.uniform(2.4,3.8),'source':'procedural inference; not observed facade appearance'}
    return building


def enrich(scene,building_diversity=False,building_seed=42):
    if not building_diversity:
        for building in scene['buildings']:detail(building)
        return scene
    from building_height_priors import Prior
    from building_roof_forms import detail as diverse_roof
    if type(building_seed) is not int or not -(2**31)<=building_seed<2**31:raise ValueError('Building seed must be signed32-bit')
    if scene.get('building_diversity_generation'):raise ValueError('Use a fresh source scene rather than applying building diversity twice')
    prior=Prior(scene,building_seed);before=[{k:b[k] for k in ('id','height_m','height_source','footprint','tags') if k in b} for b in scene['buildings']]
    scene['buildings']=[diverse_roof(prior.apply(b)) for b in scene['buildings']]
    files=('generate_building_details.py','building_roof_forms.py','building_height_priors.py')
    scene['building_diversity_generation']={'version':1,'seed':building_seed,'mapped_core_support_sha256':prior.corpus_sha256,
        'original_core_inputs_sha256':hashlib.sha256(json.dumps(before,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'generator_sources':{name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in files},
        'scope':'Optional original geometry: mapped total heights/levels, tags and footprints retained. Untagged inferred wall heights are bounded deterministic type/landuse/neighbour priors, not surveys. Convex hips, pyramids and skillions use piecewise-planar roofs; unsupported/courtyard forms remain explicit legacy fallbacks. Existing wall assets/colors remain unchanged.'}
    return scene


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--building-diversity',action='store_true');parser.add_argument('--building-seed',type=int,default=42);args=parser.parse_args()
    scene=json.loads(args.scene.read_text())
    scene=enrich(scene,args.building_diversity,args.building_seed)
    args.scene.write_text(json.dumps(scene,indent=2))
    print(json.dumps({'buildings':len(scene['buildings']),'gabled':sum(b['roof_detail']['shape']=='gabled' for b in scene['buildings'])}))
