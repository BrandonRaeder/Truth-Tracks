"""Bounded, explicitly inferred wet-bank support for independent lake levels.

Float RGBA stores level (m), shoreline distance (m), support, body index+1.
Level/ownership must be sampled at texel centres; never blend lake levels.
The shader evaluates actual surface height, including raised rock geometry.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import shapely
from shapely.ops import nearest_points
from grade_roads import render_terrain
from prepare_surface_mask import ground_exclusions
from rendered_terrain_height import RenderedHeight

ROOT=Path(__file__).resolve().parents[1]
MAGIC=b'TTWET001'

def water_digest(bodies):
    """Portable little-endian geometry signature, also checked by the loader."""
    h=hashlib.sha256()
    def count(n):h.update(struct.pack('<I',n))
    count(len(bodies))
    for b in bodies:
        identity=b['id'].encode('utf-8');count(len(identity));h.update(identity)
        h.update(struct.pack('<d',b['water_level_local_m']));count(len(b['regions']))
        for r in b['regions']:
            rings=[r['exterior'],*r['holes']];count(len(rings))
            for ring in rings:
                count(len(ring))
                for point in ring:h.update(struct.pack('<dd',*point[:2]))
    return h.hexdigest()

def encode(field,version=1):
    h,w,c=field.shape
    if c!=4 or not (1<=w<=1024 and 1<=h<=1024) or not np.isfinite(field).all():raise ValueError('Invalid wetness field')
    if version not in (1,2):raise ValueError('Invalid wetness version')
    return (MAGIC if version==1 else b'TTWET002')+struct.pack('<II',w,h)+zlib.compress(np.asarray(field,dtype='<f4').tobytes(),9)

def decode(payload):
    if payload[:8] not in (MAGIC,b'TTWET002') or len(payload)<16:raise ValueError('Invalid wetness header')
    w,h=struct.unpack('<II',payload[8:16])
    if not (1<=w<=1024 and 1<=h<=1024):raise ValueError('Invalid wetness dimensions')
    size=w*h*16;d=zlib.decompressobj();raw=d.decompress(payload[16:],size+1)
    if len(raw)!=size or d.unconsumed_tail or d.unused_data or not d.eof:raise ValueError('Invalid compressed wetness payload')
    field=np.frombuffer(raw,dtype='<f4').reshape(h,w,4)
    if not np.isfinite(field).all():raise ValueError('Nonfinite wetness field')
    return field

def generate(scene,surface,natural=None,spacing=1.,maximum=1024):
    if not math.isfinite(spacing) or spacing<=0 or not 16<=maximum<=1024:raise ValueError('Invalid field spacing or budget')
    bodies=scene.get('inland_water',{}).get('bodies',[]);t=scene['terrain'];g=scene['ground_materials'];extent=g['extent_m']
    if any(abs(extent[k]-t[k])>1e-7 for k in ('west_m','east_m','south_m','north_m')):raise ValueError('Ground/terrain extent mismatch')
    w=min(maximum,max(2,math.ceil((t['east_m']-t['west_m'])/spacing)))
    h=min(maximum,max(2,math.ceil((t['north_m']-t['south_m'])/spacing)))
    dx=(t['east_m']-t['west_m'])/w;dy=(t['north_m']-t['south_m'])/h
    x=t['west_m']+(np.arange(w)+.5)*dx;y=t['north_m']-(np.arange(h)+.5)*dy
    xx,yy=np.meshgrid(x,y);xy=np.column_stack((xx.ravel(),yy.ravel()));points=shapely.points(xy)
    mh,mw=surface.shape[:2];ix=np.minimum(mw-1,((np.arange(w)+.5)/w*mw).astype(int));iy=np.minimum(mh-1,((np.arange(h)+.5)/h*mh).astype(int))
    cover=surface[iy[:,None],ix[None,:],3]/255.
    snow=np.zeros((h,w));rock=np.zeros((h,w))
    if natural is not None:
        if natural.shape!=surface.shape:raise ValueError('Natural/surface mask dimensions mismatch')
        rock=natural[iy[:,None],ix[None,:],0]/255.;snow=natural[iy[:,None],ix[None,:],1]/255.
    known=np.maximum(cover,rock)>=.5
    # The source masks deliberately exclude water plus a 0.5 m margin. Extend
    # nearby natural support by at most 2 m to avoid an artificial dry fringe.
    near_known=distance_transform_edt(~known,sampling=(dy,dx))<=2 if known.any() else known
    eligible=(near_known & (snow<=20/255)).ravel()
    obstacle_scene={**scene,'coast':{},'inland_water':{},'landcover':[]}
    blocked=shapely.union_all(ground_exclusions(obstacle_scene))
    free=np.ones(h*w,bool)
    if not blocked.is_empty:free &= ~shapely.intersects(points,blocked.buffer(math.hypot(dx,dy)/2))
    eligible &= free
    field=np.zeros((h*w,4),np.float32);field[:,1]=8.;best=np.full(h*w,np.inf)
    terrain=render_terrain(scene);samplers=[RenderedHeight(terrain,native) for native in (False,True)]
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    for index,body in enumerate(bodies):
        water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])
        shore=water.boundary.difference(bounds.boundary.buffer(.001))
        inside=shapely.contains_xy(water,xy[:,0],xy[:,1])
        submerged_domain=inside & free & (snow.ravel()<=20/255)
        region=shore.buffer(8);candidate=np.flatnonzero((eligible & shapely.intersects(points,region)) | submerged_domain)
        if not len(candidate):continue
        d=np.zeros(len(candidate));outside=~inside[candidate]
        if outside.any():d[outside]=shapely.distance(points[candidate[outside]],shore)
        level=body['water_level_local_m']
        z=np.stack([s.height(xy[candidate]) for s in samplers])
        # Exclude neighbouring terrain far above/below this lake; this is a
        # local bank appearance model, never a flood propagation model.
        bank=eligible[candidate] & (z.max(axis=0)<=level+.75)&(z.min(axis=0)>=level-1.)
        bed=submerged_domain[candidate] & (z.max(axis=0)<=level+.02)
        supported=bank|bed
        score=np.where(inside[candidate],-1e6+np.abs(z.mean(axis=0)-level),d+4*np.abs(z.mean(axis=0)-level))
        selected=supported & (score<best[candidate]);ids=candidate[selected]
        field[ids]=np.column_stack((np.full(len(ids),level),d[selected],np.ones(len(ids)),np.full(len(ids),index+1)))
        best[ids]=score[selected]
    field=field.reshape(h,w,4)
    meta={'version':1,'width':w,'height':h,'extent_m':extent,'spacing_m':[dx,dy],
        'source_water_sha256':water_digest(bodies),'source_mask_sha256':g['mask_sha256'],
        'source_rendered_dem_sha256':hashlib.sha256(np.asarray(terrain['heights_m'],dtype='<f8').tobytes()).hexdigest(),
        'channels':['water_level_local_m','outside_shore_distance_m_zero_inside_water','support','body_index_plus_one'],
        'body_ids':[b['id'] for b in bodies],'supported_texels':int((field[:,:,3]>0).sum()),
        'body_texels':[int((field[:,:,3]==i+1).sum()) for i in range(len(bodies))],
        'model':{'shore_radius_m':8.,'known_natural_extension_m':2.,'maximum_ground_above_water_m':.75,'maximum_ground_below_water_m':1.,
                 'submerged_ground':'Mapped water interiors at or below level+2cm remain supported at any depth; no artificial dry cutoff on underwater banks',
                 'level_sampling':'Nearest texel centre; never interpolate independent lake levels','distance_sampling':'Bilinear; support and body ownership remain point sampled'},
        'limitations':['Inferred wet-bank potential, not measured moisture, capillary transport, flooding or evaporation',
            'No new bathymetry, altered terrain or lake levels; source classification and DEM accuracy still apply',
            'Mapped interiors retain their own level; outside ownership uses planar distance plus vertical proximity, without hydrological connectivity',
            'Natural coverage is extended at most 2 m across the source mask shoreline margin; man-made surfaces and snow remain excluded']}
    if g.get('natural_surfaces'):meta['source_natural_mask_sha256']=g['natural_surfaces']['sha256']
    water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for b in bodies for r in b['regions']])
    candidates=np.flatnonzero((field.reshape(-1,4)[:,3]>0)&(field.reshape(-1,4)[:,1]<=2)&~shapely.intersects(points,water))
    for i in sorted(candidates,key=lambda i:float(np.linalg.norm(xy[i]))):
        p=xy[i];z=max(float(s.height(p[None,:])[0]) for s in samplers);level=float(field.reshape(-1,4)[i,0])
        if not -.02<=z-level<=.25:continue
        nearest=np.asarray(nearest_points(water.boundary,shapely.Point(p))[0].coords[0]);direction=p-nearest;length=np.linalg.norm(direction)
        if length<.01:continue
        camera=p+direction/length*3;point=shapely.Point(camera)
        if not bounds.contains(point) or water.covers(point) or blocked.covers(point):continue
        meta['inspection']={'camera_enu_m':[*camera,max(float(s.height(camera[None,:])[0]) for s in samplers)+1.7],
            'look_at_enu_m':[*p,z+.02],'body_index':int(field.reshape(-1,4)[i,3])-1};break
    return field,meta

def prepare(scene,root=ROOT):
    if not scene.get('inland_water',{}).get('bodies') or not scene.get('ground_materials'):
        scene.pop('lake_wetness',None);return scene
    g=scene['ground_materials']
    def mask(path,checksum):
        p=root/path
        if hashlib.sha256(p.read_bytes()).hexdigest()!=checksum:raise ValueError('Wetness source mask checksum mismatch')
        return np.asarray(Image.open(p).convert('RGBA'))
    surface=mask(g['mask_file'],g['mask_sha256']);natural=g.get('natural_surfaces')
    field,meta=generate(scene,surface,mask(natural['mask_file'],natural['sha256']) if natural else None)
    payload=encode(field);digest=hashlib.sha256(payload).hexdigest();path=Path('data/rasters')/f'lake_wetness_{digest[:20]}.ttwet'
    (root/path).parent.mkdir(parents=True,exist_ok=True);(root/path).write_bytes(payload)
    meta.update(file=path.as_posix(),sha256=digest,compressed_bytes=len(payload),decoded_bytes=field.nbytes)
    scene['lake_wetness']=meta;return scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--enable-material',action='store_true');a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_text()))
    if a.enable_material and scene.get('lake_wetness'):
        scene['lake_wetness']['enable_material']=True;scene['terrain']['material']='/Game/Materials/M_WetGround'
    a.output.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps(scene.get('lake_wetness',{'status':'no mapped standing water or ground evidence'}),indent=2))
