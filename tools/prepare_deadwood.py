"""Reusable fallen-log appearance priors on mapped woodland, never surveyed logs."""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import shapely
from prepare_scene import local_point
from prepare_surface_mask import ground_exclusions
from prepare_understory import sample
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight

ROOT=Path(__file__).resolve().parents[1]


def terrain_digest(terrain):
    header=struct.pack('<6d',*[float(terrain[k]) for k in ('width','height','west_m','east_m','south_m','north_m')])
    return hashlib.sha256(header+np.asarray(terrain['heights_m'],dtype='<f8').tobytes()).hexdigest()


def rotation(a,b,yaw):
    normal=np.array([-a,b,1.]);normal/=np.linalg.norm(normal)
    v=np.cross([0,0,1],normal);x,y,z=v;skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    return (np.eye(3)+skew+skew@skew/(1+normal[2]))@Rotation.from_euler('z',yaw,degrees=True).as_matrix()


def fit_height(vertices,source_x,terrain,height):
    """Bound vertex penetration and require distributed longitudinal support."""
    ground=terrain.height(vertices[:,:2]);embed=min(.06,height*.1)
    up=float(np.max(ground-vertices[:,2])-embed);gaps=vertices[:,2]+up-ground
    contacts=source_x[gaps<=.06]
    if len(contacts)<2 or np.ptp(contacts)<np.ptp(source_x)*.3:return None
    return up,[float(gaps.min()),float(gaps.max())],float(np.ptp(contacts)/np.ptp(source_x))


def prepare(original,limit=1200,spacing=20):
    if not isinstance(limit,int) or not 1<=limit<=2000 or not 16<=spacing<=40:raise ValueError('Invalid deadwood budget or spacing')
    scene=copy.deepcopy(original);ground=scene.get('ground_materials');cover=scene.get('landcover_raster')
    if not ground or not cover:return scene
    def pixels(file,sha):
        path=ROOT/file;assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        return np.asarray(Image.open(path))
    base=pixels(ground['mask_file'],ground['mask_sha256']);classes=pixels(cover['file'],cover['source']['sha256'])
    natural=ground.get('natural_surfaces');mask=pixels(natural['mask_file'],natural['sha256']) if natural else np.zeros_like(base)
    path=ROOT/'data/assets/deadwood_catalog.json';catalog=json.loads(path.read_bytes());assert len(catalog)==2
    meshes=[]
    for asset in catalog:
        p=ROOT/asset['positions_file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==asset['positions_sha256']
        vertices=np.unique(np.fromfile(p,dtype='<f4').reshape(-1,3),axis=0).astype(float)*.01
        assert np.argmax(np.ptp(vertices,axis=0))==0 and np.isfinite(vertices).all();meshes.append(vertices)
    surface=render_terrain(scene);surface['heights_m']=np.asarray(surface['heights_m']);terrains=[RenderedHeight(surface,native) for native in (False,True)]
    terrain=scene['terrain'];bounds=shapely.box(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'])
    blocked=shapely.union_all(ground_exclusions(scene));shapely.prepare(blocked)
    trees=scene.get('vegetation',{}).get('instances',[]);tree_points=np.array([t['position'][:2] for t in trees]).reshape(-1,2)
    tree_index=cKDTree(tree_points) if len(trees) else None
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    project=Transformer.from_crs(4326,epsg,always_xy=True);geo=Transformer.from_crs(epsg,4326,always_xy=True);cx,cy=project.transform(lon,lat)
    radius=min(1000,max(abs(terrain[k]) for k in ('west_m','east_m','south_m','north_m')))
    candidates=[];rejections=Counter()
    for gx in range(math.floor((cx-radius)/spacing),math.ceil((cx+radius)/spacing)):
        for gy in range(math.floor((cy-radius)/spacing),math.ceil((cy+radius)/spacing)):
            identity=hashlib.sha256(f'deadwood:{epsg}:{gx}:{gy}:941'.encode()).hexdigest();rng=random.Random(int(identity[:16],16))
            if rng.random()>.4:continue
            longitude,latitude=geo.transform((gx+.5+rng.uniform(-.2,.2))*spacing,(gy+.5+rng.uniform(-.2,.2))*spacing)
            e,n,_=local_point(latitude,longitude,lat,lon)
            candidates.append((identity,e,n,rng.randrange(2),rng.uniform(.85,1.8),rng.uniform(0,360)))
    items=[]
    for identity,e,n,variant,scale,yaw in sorted(candidates):
        if len(items)>=limit:rejections['instance_budget']+=1;continue
        if not bounds.contains(shapely.Point(e,n)):continue
        if sample(classes,cover,np.array([[e,n]]))[0]!=10:continue
        source=meshes[variant];d=np.ptp(source,axis=0)*scale
        xy=np.array([[e-3,n],[e+3,n],[e,n-3],[e,n+3],[e,n]])
        heights=terrains[0].height(xy);a=(heights[1]-heights[0])/6;b=(heights[3]-heights[2])/6
        if np.hypot(a,b)>math.tan(math.radians(25)):rejections['slope']+=1;continue
        matrix=rotation(a,b,yaw);rotated=(source*scale)@matrix.T;rotated[:,1]*=-1;rotated[:,:2]+=[e,n]
        footprint=shapely.MultiPoint(rotated[::max(1,len(rotated)//300),:2]).convex_hull.buffer(.12)
        # Full transformed AABB supplements the hull sample so no geometry can
        # extend into an exclusion just because the sampled hull missed a tip.
        lo=rotated[:,:2].min(axis=0);hi=rotated[:,:2].max(axis=0);envelope=shapely.box(*(lo-.12),*(hi+.12))
        if not bounds.covers(envelope) or blocked.intersects(envelope):rejections['mapped_exclusion']+=1;continue
        xx,yy=np.meshgrid(np.linspace(*[lo[0],hi[0]],16),np.linspace(*[lo[1],hi[1]],8));probes=np.column_stack((xx.ravel(),yy.ravel()))
        bs=sample(base,ground['extent_m'],probes);ns=sample(mask,ground['extent_m'],probes)
        if (sample(classes,cover,probes)!=10).any() or (bs[:,1]<230).any() or (ns[:,:2].astype(int).sum(axis=1)>25).any():rejections['nonwoodland_or_unsupported']+=1;continue
        nearby=tree_index.query_ball_point([e,n],float(np.linalg.norm(d[:2]))+2) if tree_index else []
        if any(envelope.distance(shapely.Point(tree_points[i]))<min(1.,.35+trees[i]['height_m']*.02) for i in nearby):rejections['standing_trunk']+=1;continue
        fits=[fit_height(rotated,source[:,0],t,d[2]) for t in terrains]
        if any(f is None for f in fits):rejections['insufficient_support']+=1;continue
        item={'id':'deadwood_'+identity[:16],'variant':variant,'position_enu_m':[e,n,fits[0][0]],'native_up_m':fits[1][0],
              'quaternion_ue':Rotation.from_matrix(matrix).as_quat().tolist(),'scale':scale,'footprint_enu_m':list(map(list,envelope.exterior.coords)),
              'vertex_gap_range_m':{'runtime':fits[0][1],'native':fits[1][1]},'contact_span_fraction':[f[2] for f in fits]}
        items.append(item)
    layer={'schema_version':1,'instances':items,'asset_catalog_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'terrain_sha256':terrain_digest(surface),
        'ground_sha256':ground['mask_sha256'],'natural_sha256':natural['sha256'] if natural else None,'source_landcover_sha256':cover['source']['sha256'],
        'spacing_m':spacing,'candidate_probability':.4,'maximum_instances':limit,'rejections':dict(rejections),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Two shared CC0 log scans; inferred locations within mapped woodland. Separate support fits for native and runtime terrain, source elevations unchanged.',
        'limitations':['Not a deadwood inventory, mortality model or regional species reconstruction. No new collision or dynamic log physics.',
            'Vertex penetration and distributed longitudinal contact are checked; triangle-interior contact, moss growth and decomposition are not simulated.']}
    if items:
        for item in sorted(items,key=lambda i:sum(v*v for v in i['position_enu_m'][:2])):
            e,n,z=item['position_enu_m'];found=False
            for angle in np.arange(8)*math.pi/4:
                camera=np.array([e+5*math.cos(angle),n+5*math.sin(angle)])
                if not bounds.contains(shapely.Point(camera)) or blocked.covers(shapely.Point(camera)):continue
                if tree_index and tree_index.query(camera)[0]<1.5:continue
                layer['inspection']={'camera_enu_m':[*camera,float(terrains[0].height(camera[None,:])[0])+1.7],
                    'look_at_enu_m':[e,n,z+catalog[item['variant']]['dimensions_m'][2]*item['scale']*.4]};found=True;break
            if found:break
    scene['deadwood']=layer;return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    result=prepare(json.loads(a.scene.read_bytes()));(a.output or a.scene).write_text(json.dumps(result,separators=(',',':')))
    print(json.dumps({'instances':len(result.get('deadwood',{}).get('instances',[])),'rejections':result.get('deadwood',{}).get('rejections')}))
