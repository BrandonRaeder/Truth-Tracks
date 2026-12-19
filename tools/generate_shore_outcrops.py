"""Inferred small bedrock patches beside mapped lakes, with buried scan rims.

This supplements the existing large outcrops without changing DEMs or water.
It requires exposed-rock evidence and checks both native/runtime terrain.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
from PIL import Image
from pyproj import Transformer
import shapely
from shapely.ops import nearest_points
from grade_roads import render_terrain
from prepare_scene import local_point
from prepare_surface_mask import ground_exclusions
from generate_outcrops import support_geometry,fit_surface,rotation
from generate_rocks import tint_from_imagery
from rock_clusters import projected_footprint
from rendered_terrain_height import RenderedHeight

ROOT=Path(__file__).resolve().parents[1]

def generate(scene,mask,catalog,data,maximum=512,spacing=4,seed=711):
    if not 1<=maximum<=512 or not math.isfinite(spacing) or not 2<=spacing<=12:raise ValueError('Invalid shore outcrop budget or spacing')
    regions=[shapely.Polygon(r['exterior'],r['holes']) for b in scene.get('inland_water',{}).get('bodies',[]) for r in b['regions']]
    water=shapely.union_all(regions);zone=water.buffer(12).difference(water.buffer(.5))
    t=scene['terrain'];bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m']);zone=zone.intersection(bounds)
    result={'version':1,'asset_provenance':catalog,'instances':[],'source_geometry_unchanged':True,
        'placement':{'grid_m':spacing,'seed':seed,'maximum_instances':maximum,'shore_distance_m':12,'water_clearance_m':.5,
            'model':'Location-anchored small exposed-rock patches beside mapped standing water; exact rim embedding against native LOD0 and runtime terrain'},
        'limitations':['Inferred surface relief, not mapped boulders or surveyed local geology','One scaled CC0 rock-face scan; regional lithology and erosion are not established',
            'No terrain displacement, lakebed, collision or rock dynamics','Native boundary proof requires Landscape LOD0']}
    if zone.is_empty:return result
    shapely.prepare(zone);blocked=shapely.union_all(ground_exclusions(scene));shapely.prepare(blocked)
    surface=render_terrain(scene);surface['heights_m']=np.asarray(surface['heights_m']);terrains=[RenderedHeight(surface,n) for n in (False,True)]
    vertices,faces,boundary,areas=support_geometry(data)
    rock_layer=scene.get('rocks',{});obstacles=[]
    for item in rock_layer.get('instances',[]):
        dims=rock_layer['variants'][item['variant']]['dimensions_m'] if rock_layer.get('version')==2 else rock_layer['source_dimensions_m']
        obstacles.append(projected_footprint(item,dims))
    outcrops=scene.get('outcrops',{})
    for item in outcrops.get('instances',[]):
        source=outcrops['variants'][item['variant']] if outcrops.get('version')==2 else outcrops.get('asset_provenance',catalog)
        obstacles.append(projected_footprint(item,source['dimensions_m']))
    obstacles=shapely.STRtree(obstacles);placed=[]
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];utm=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+utm
    forward=Transformer.from_crs(4326,epsg,always_xy=True);reverse=Transformer.from_crs(epsg,4326,always_xy=True);ce,cn=forward.transform(lon,lat)
    radius=scene['radius_m']*1.4;candidates=[]
    for gx in range(math.floor((ce-radius)/spacing),math.ceil((ce+radius)/spacing)):
        for gy in range(math.floor((cn-radius)/spacing),math.ceil((cn+radius)/spacing)):
            key=f'shore:{epsg}:{gx}:{gy}:{seed}';digest=hashlib.sha256(key.encode()).digest();rng=random.Random(int.from_bytes(digest[:8],'big'))
            if rng.random()>.72:continue
            longitude,latitude=reverse.transform((gx+.5+rng.uniform(-.35,.35))*spacing,(gy+.5+rng.uniform(-.35,.35))*spacing)
            e,n,_=local_point(latitude,longitude,lat,lon)
            if not zone.covers(shapely.Point(e,n)):continue
            candidates.append((digest,key,np.array([e,n]),rng.uniform(.2,.5),rng.uniform(0,360)))
    height,width=mask.shape[:2]
    def classify(points):
        x=np.floor((points[:,0]-t['west_m'])/(t['east_m']-t['west_m'])*width).astype(int)
        y=np.floor((t['north_m']-points[:,1])/(t['north_m']-t['south_m'])*height).astype(int)
        return mask[y,x]
    offsets=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[.707,.707],[-.707,.707],[.707,-.707],[-.707,-.707]])
    rejected={key:0 for key in ('bounds_or_exclusion','evidence','slope','overlap','relief')};considered=0
    for _,key,xy,scale,yaw in sorted(candidates,key=lambda row:row[0]):
        if len(result['instances'])>=maximum:break
        considered+=1;radius=float(np.linalg.norm(np.max(abs(vertices),axis=0)))*scale
        circle=shapely.Point(xy).buffer(radius+.2)
        if not bounds.covers(circle) or blocked.intersects(circle):rejected['bounds_or_exclusion']+=1;continue
        evidence=classify(xy[None,:])
        if evidence[0,0]<180 or evidence[0,1]>20:rejected['evidence']+=1;continue
        points=xy+offsets*radius;z=terrains[0].height(points);a,b,_=np.linalg.lstsq(np.column_stack((points-xy,np.ones(len(points)))),z,rcond=None)[0]
        normal=np.array([-a,-b,1.]);normal/=np.linalg.norm(normal)
        if normal[2]<math.cos(math.radians(55)):rejected['slope']+=1;continue
        transformed=(vertices*scale)@rotation(normal,yaw).T;transformed[:,:2]+=xy;footprint=shapely.MultiPoint(transformed[:,:2]).convex_hull
        if len(obstacles.query(footprint.buffer(.1),predicate='intersects')) or any(p.distance(footprint)<.2 for p in placed):rejected['overlap']+=1;continue
        evidence=classify(transformed[:,:2])
        if evidence[:,0].min()<180 or evidence[:,1].max()>20:rejected['evidence']+=1;continue
        item,_=fit_surface(vertices,faces,boundary,areas,normal,yaw,scale,xy,terrains)
        if item['exposed_area_fraction']<.12 or not .05<=item['maximum_exposed_relief_m']<=.9:rejected['relief']+=1;continue
        item.update(id=key,footprint_radius_m=radius,shore_distance_m=float(water.distance(shapely.Point(xy))))
        result['instances'].append(item);placed.append(footprint)
    result['placement'].update(candidates=len(candidates),considered=considered,rejected=rejected,budget_reached=len(result['instances'])>=maximum)
    # Select an inspectable supported patch without a location-specific camera.
    for item in sorted(result['instances'],key=lambda x:x['shore_distance_m']):
        xy=np.asarray(item['position_enu_m'][:2])
        shore=np.array(nearest_points(water.boundary,shapely.Point(xy))[0].coords[0]);away=xy-shore;away/=max(np.linalg.norm(away),1e-9)
        camera=xy+away*3
        if bounds.contains(shapely.Point(camera)) and not blocked.covers(shapely.Point(camera)):
            z=max(float(h.height(camera[None,:])[0]) for h in terrains)+1.7
            result['inspection']={'camera_enu_m':[*camera,z],'look_at_enu_m':item['inspection_target_enu_m']};break
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    scene=json.loads(args.scene.read_text());spec=scene.get('ground_materials',{}).get('natural_surfaces')
    if spec:
        path=ROOT/spec['mask_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
        catalog=json.loads((ROOT/'data/assets/prepared/rock_face_01/catalog.json').read_text());path_support=ROOT/catalog['support_geometry']['file']
        assert hashlib.sha256(path_support.read_bytes()).hexdigest()==catalog['support_geometry']['sha256']
        layer=generate(scene,np.asarray(Image.open(path)),catalog,json.loads(path_support.read_text(encoding='utf-8-sig')))
        layer['mask_sha256']=spec['sha256'];tint_from_imagery(scene,layer);scene['shore_outcrops']=layer
    else:scene.pop('shore_outcrops',None)
    (args.output or args.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({k:v for k,v in scene.get('shore_outcrops',{}).items() if k not in ('instances','asset_provenance')},indent=2))
    print('shore outcrops',len(scene.get('shore_outcrops',{}).get('instances',[])))
