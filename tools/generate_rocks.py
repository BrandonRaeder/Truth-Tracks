"""Deterministic boulders and stone clusters on supported exposed-rock ground.

Uses a location-anchored primary grid and optional legacy sparse mode.
Keeps full rock footprints clear of exclusions.
Source DEM is unchanged. These are scene details, not surveyed boulders.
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
from prepare_scene import local_point
from prepare_surface_mask import ground_exclusions
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]

def tint_from_imagery(scene,layer,root=ROOT,only_missing=False):
    t=scene['terrain'];path=root/t['imagery_file'];digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=t['imagery_source']['sha256']:raise ValueError('Rock appearance imagery hash mismatch')
    with Image.open(path) as image:rgb=np.asarray(image.convert('RGB'))
    h,w=rgb.shape[:2];extent=t.get('imagery_extent_m') or t
    for instance in layer['instances']:
        if only_missing and 'tint_linear_rgb' in instance:continue
        e,n=instance['position_enu_m'][:2];r=instance['footprint_radius_m']
        x,y=np.meshgrid(np.linspace(e-r,e+r,5),np.linspace(n-r,n+r,5))
        ix=np.floor((x-extent['west_m'])/(extent['east_m']-extent['west_m'])*w).astype(int)
        iy=np.floor((extent['north_m']-y)/(extent['north_m']-extent['south_m'])*h).astype(int)
        if np.any(ix<0) or np.any(ix>=w) or np.any(iy<0) or np.any(iy>=h):raise ValueError('Rock footprint outside appearance imagery')
        colour=np.median(rgb[iy,ix,:3],axis=(0,1))/255.
        linear=np.where(colour<=.04045,colour/12.92,((colour+.055)/1.055)**2.4)
        instance['tint_linear_rgb']=np.clip(linear,.015,.85).tolist()
    layer['appearance']={'source_sha256':digest,'model':'Mean-normalized scan colour mapped to median local imagery with a headroom-preserving power curve in linear RGB',
                         'limitations':'Photographic illumination is not calibrated albedo or a measured geological composition; local colour prior only'}

def generate(scene,mask,dimensions,seed=73,spacing=8):
    t=scene['terrain'];surface=render_terrain(scene);height,width=mask.shape[:2]
    # Reuse the dense grid across small footprint probes, rather than copying
    # millions of source heights for every candidate.
    surface['heights_m']=np.asarray(surface['heights_m'])
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    blocked=shapely.union_all(ground_exclusions(scene))
    shapely.prepare(blocked)
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    project=Transformer.from_crs(4326,epsg,always_xy=True);unproject=Transformer.from_crs(epsg,4326,always_xy=True)
    center=project.transform(lon,lat);radius=scene['radius_m']*1.4;instances=[]
    offsets=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[.707,.707],[-.707,.707],[.707,-.707],[-.707,-.707]])
    for gx in range(math.floor((center[0]-radius)/spacing),math.ceil((center[0]+radius)/spacing)):
        for gy in range(math.floor((center[1]-radius)/spacing),math.ceil((center[1]+radius)/spacing)):
            key=f'{epsg}:{gx}:{gy}:{seed}';rng=random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big'))
            if rng.random()>.22:continue
            longitude,latitude=unproject.transform((gx+.5+rng.uniform(-.22,.22))*spacing,(gy+.5+rng.uniform(-.22,.22))*spacing)
            e,n,_=local_point(latitude,longitude,lat,lon);scale=rng.uniform(.35,1.05)
            footprint_radius=math.hypot(dimensions[0],dimensions[1])*.5*scale
            footprint=shapely.Point(e,n).buffer(footprint_radius+.5)
            if not bounds.covers(footprint) or blocked.intersects(footprint):continue
            points=np.array([e,n])+offsets*footprint_radius
            ix=np.floor((points[:,0]-t['west_m'])/(t['east_m']-t['west_m'])*width).astype(int)
            iy=np.floor((t['north_m']-points[:,1])/(t['north_m']-t['south_m'])*height).astype(int)
            samples=mask[iy,ix]
            # The bare-ground rock prior ramps from 25 to 45 degrees. Requiring
            # 70 percent confidence while rejecting slopes above 35 degrees
            # would exclude that entire inferred class; accept supported lower
            # weights as well as explicit bare-rock polygons.
            if np.min(samples[:,0])<64 or np.max(samples[:,1])>20:continue
            z=terrain_heights(surface,points);matrix=np.column_stack((points[:,0]-e,points[:,1]-n,np.ones(len(points))))
            a,b,c=np.linalg.lstsq(matrix,z,rcond=None)[0];normal=np.array([-a,-b,1.]);normal/=np.linalg.norm(normal)
            relief=float(np.max(abs(matrix@np.array([a,b,c])-z)))
            if normal[2]<math.cos(math.radians(35)) or relief>.15*dimensions[2]*scale:continue
            # Embed the low quarter of the scan in its fitted terrain plane.
            position=np.array([e,n,c])-normal*(.25*dimensions[2]*scale)
            instances.append({'id':key,'position_enu_m':position.tolist(),'normal_enu':normal.tolist(),'scale':scale,
                              'yaw_deg':rng.uniform(0,360),'footprint_radius_m':footprint_radius,'terrain_fit_max_error_m':relief})
    if len(instances)>10000:raise ValueError('Rock instance budget exceeded')
    result={'version':1,'mesh':'/Game/Nature/Rocks/SM_Boulder01','source_dimensions_m':dimensions,'instances':instances,
            'placement':'UTM cell anchored sparse rock appearance prior; 8m candidate grid, 22 percent acceptance before terrain/exclusion filters',
            'seed':seed,'spacing_m':spacing,'source_geometry_unchanged':True,
            'limitations':['Inferred rock locations, not a surveyed boulder inventory','One reusable CC0 scan, not regional lithology diversity',
                           'No collision or dynamic rock physics; fitted 25 percent embedding, not a contact mechanics model']}
    for instance in sorted(instances,key=lambda v:sum(x*x for x in v['position_enu_m'][:2])):
        p=np.array(instance['position_enu_m']);camera=p[:2]+np.array([-4.,-4.])
        if bounds.contains(shapely.Point(camera)) and not blocked.covers(shapely.Point(camera)):
            z=float(terrain_heights(surface,camera[None,:])[0])+1.7
            result['inspection']={'camera_enu_m':[*camera,z],'look_at_enu_m':[p[0],p[1],p[2]+dimensions[2]*instance['scale']*.55]};break
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);p.add_argument('--sparse',action='store_true',help='Legacy single-scan placement without small-stone clusters');a=p.parse_args();scene=json.loads(a.scene.read_text())
    spec=scene.get('ground_materials',{}).get('natural_surfaces')
    if spec:
        path=ROOT/spec['mask_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
        catalog=json.loads((ROOT/'data/assets/rock_catalog.json').read_text());mask=np.asarray(Image.open(path))
        layer=generate(scene,mask,catalog['dimensions_m']);layer['mask_sha256']=spec['sha256'];layer['asset_provenance']=catalog
        tint_from_imagery(scene,layer)
        if not a.sparse:
            from rock_clusters import add_clusters
            variants=[catalog]+[json.loads((ROOT/'data/assets/prepared'/name/'catalog.json').read_text()) for name in ('rock_07','rock_09')]
            layer=add_clusters(scene,layer,mask,variants)
        if not a.sparse:tint_from_imagery(scene,layer,only_missing=True)
        scene['rocks']=layer
    else:scene.pop('rocks',None)
    (a.output or a.scene).write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({k:v for k,v in scene.get('rocks',{}).items() if k not in ('instances','asset_provenance')},indent=2));print('instances',len(scene.get('rocks',{}).get('instances',[])))
