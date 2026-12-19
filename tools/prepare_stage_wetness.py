"""Dated model-stage wet-ground potential, without changing measured terrain.

Independent mapped lake ownership remains intact. Source head varies spatially;
the field never represents it as a constant lake or measured soil moisture.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import shapely
from eden_stage import ROOT,Sampler,compatible
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight
from prepare_surface_mask import ground_exclusions
from prepare_lake_wetness import generate as lake_field,encode


def generate(scene,surface,natural=None,sampler=None,spacing=1.,maximum=1024):
    if not compatible(scene) or not scene.get('wetland_hydrology'):raise ValueError('Compatible dated stage required')
    field,meta=lake_field(scene,surface,natural,spacing,maximum)
    sampler=sampler or Sampler(scene['wetland_hydrology'],scene['origin'])
    h,w=field.shape[:2];t=scene['terrain'];dx,dy=meta['spacing_m']
    xx,yy=np.meshgrid(t['west_m']+(np.arange(w)+.5)*dx,t['north_m']-(np.arange(h)+.5)*dy)
    xy=np.column_stack((xx.ravel(),yy.ravel()));points=shapely.points(xy)
    mh,mw=surface.shape[:2];ix=np.minimum(mw-1,((np.arange(w)+.5)/w*mw).astype(int));iy=np.minimum(mh-1,((np.arange(h)+.5)/h*mh).astype(int))
    cover=surface[iy[:,None],ix[None,:],3]/255.;rock=np.zeros((h,w));snow=np.zeros((h,w))
    if natural is not None:
        rock=natural[iy[:,None],ix[None,:],0]/255.;snow=natural[iy[:,None],ix[None,:],1]/255.
    known=np.maximum(cover,rock)>=.5
    near=distance_transform_edt(~known,sampling=(dy,dx))<=2 if known.any() else known
    blocked=shapely.union_all(ground_exclusions({**scene,'coast':{},'inland_water':{},'landcover':[]}))
    free=np.ones(h*w,bool)
    if not blocked.is_empty:free &= ~shapely.intersects(points,blocked.buffer(math.hypot(dx,dy)/2))
    support=(near & (snow<=20/255)).ravel() & free
    level=sampler.sample(xy)-scene['origin']['altitude_m'];finite=np.isfinite(level)
    terrain=render_terrain(scene);height=np.stack([RenderedHeight(terrain,native).height(xy) for native in (False,True)])
    # A bank-distance prior, not a hydrologic connectivity/routing calculation.
    # Invalid source cells are excluded, including from the distance seeds.
    wet=finite & free & (height.max(axis=0)<=level)
    distance=distance_transform_edt(~wet.reshape(h,w),sampling=(dy,dx)).ravel() if wet.any() else np.full(h*w,np.inf)
    selected=finite & support & (height.max(axis=0)<=level+.75) & ((wet)|(distance<=8)) & (field.reshape(-1,4)[:,3]==0)
    owner=len(meta['body_ids'])+1;flat=field.reshape(-1,4)
    flat[selected]=np.column_stack((level[selected],np.minimum(distance[selected],8),np.ones(selected.sum()),np.full(selected.sum(),owner)))
    meta.update(version=2,stage_body_index_plus_one=owner,source_stage_sha256=scene['wetland_hydrology']['sha256'],
                surface_day=scene['wetland_hydrology']['surface_day'],vertical_datum=scene['wetland_hydrology']['vertical_datum'])
    meta['body_ids'].append('dated_model_stage');meta['body_texels'].append(int(selected.sum()))
    meta['supported_texels']=int((flat[:,3]>0).sum())
    meta['stage_level_range_local_m']=[float(level[finite].min()),float(level[finite].max())] if finite.any() else [0.,0.]
    meta['model']['level_sampling']='Nearest field centre; spatially varying source head uses bilinear native-grid interpolation; mapped lakes retain constant independent levels'
    meta['model']['stage_bank_distance']='Distance to potential inundation at field centres, conservative over both display terrain modes; not routed connectivity'
    meta['limitations'] += ['Dated daily stage and older terrain are asynchronous evidence; wet-ground appearance is an unmeasured moisture/capillary prior.',
                            'Field support is limited to classified natural ground, excluding roads, buildings, snow and source gaps. No soil/terrain/water-level edits.']
    return field,meta


def prepare(scene):
    if not scene.get('wetland_hydrology') or not compatible(scene) or not scene.get('ground_materials'):
        if scene.get('lake_wetness',{}).get('version')==2:scene.pop('lake_wetness')
        return scene
    g=scene['ground_materials']
    def mask(path,sha):
        payload=(ROOT/path).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=sha:raise ValueError('Stage wetness source mask mismatch')
        return np.asarray(Image.open(ROOT/path).convert('RGBA'))
    natural=g.get('natural_surfaces');field,meta=generate(scene,mask(g['mask_file'],g['mask_sha256']),mask(natural['mask_file'],natural['sha256']) if natural else None)
    meta['generator_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload=encode(field,2);sha=hashlib.sha256(payload).hexdigest();path=Path('data/rasters')/('stage_wetness_'+sha[:20]+'.ttwet')
    (ROOT/path).write_bytes(payload);meta.update(file=path.as_posix(),sha256=sha,compressed_bytes=len(payload),decoded_bytes=field.nbytes,enable_material=True)
    scene['lake_wetness']=meta;scene['terrain']['material']='/Game/Materials/M_WetGround';return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_bytes()));temporary=a.output.with_suffix('.stagewet.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')))
    from prepare_location import replace_with_retry
    replace_with_retry(temporary,a.output);print(json.dumps(scene.get('lake_wetness',{'status':'no compatible dated stage'}),indent=2))
