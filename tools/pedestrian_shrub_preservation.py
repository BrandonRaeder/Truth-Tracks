"""Original MIT. Preserve validated core shrubs through mapped-footway masks.

Footway selection already excludes their full catalog/scale wind footprint plus
15 cm. Never reroll shrub candidates, remove rows, or infer a new source model.
Bind a changed global natural-mask file only after identical local eligibility
and actual final-ribbon clearance are demonstrated and recorded.
"""
import copy,hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from shapely.geometry import Point
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())

def need(ok,message):
    if not ok:raise ValueError(message)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def receipt(file,expected=None):
    p=Path(file);p=p if p.is_absolute() else ROOT/p;p=p.resolve();need(p.is_relative_to(ROOT) and p.is_file() and 0<p.stat().st_size<=32*1024**2,'Missing/oversized shrub preservation input')
    data=p.read_bytes();sha=hashlib.sha256(data).hexdigest();need(expected is None or sha==expected,'Shrub preservation input SHA differs')
    return dict(file=p.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(data))

def natural(scene):
    g=scene.get('ground_materials',{});spec=g.get('natural_surfaces')
    if spec is None:return None,None,None
    r=receipt(spec['mask_file'],spec['sha256']);im=np.asarray(Image.open(ROOT/r['file']).convert('RGBA'))
    need(im.shape[:2]==(spec['height'],spec['width']) and im.shape[0]*im.shape[1]<=4*1024**2,'Shrub natural-mask dimensions differ')
    extent=g['extent_m'];need(all(isinstance(extent[k],(int,float)) and math.isfinite(extent[k]) for k in ('west_m','east_m','south_m','north_m')) and extent['east_m']>extent['west_m'] and extent['north_m']>extent['south_m'],'Shrub natural-mask extent')
    return im,extent,r

def sample(image,extent,points):
    if image is None:return np.zeros((len(points),2),dtype='uint8')
    h,w=image.shape[:2];x=np.floor((points[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*w).astype(int);y=np.floor((extent['north_m']-points[:,1])/(extent['north_m']-extent['south_m'])*h).astype(int)
    need(np.all((x>=0)&(x<w)&(y>=0)&(y<h)),'Existing shrub probe outside natural mask')
    return image[y,x,:2].copy()

def preserve(original,scene,footprint,source_scene):
    layer=original.get('shrubs')
    if layer is None:
        need('shrubs' not in scene,'Footway preparation invented a shrub layer');return None
    need(layer.get('schema_version')==1 and scene.get('shrubs')==layer,'Unsupported or already-mutated shrub layer')
    catalog_ref=receipt('data/assets/shrub_catalog.json',layer['asset_catalog_sha256']);catalog=json.loads((ROOT/catalog_ref['file']).read_bytes());need(len(catalog)==8,'Unexpected shrub palette')
    need(layer['landcover_source']==original['landcover_raster']['source']==scene['landcover_raster']['source'] and layer['source_osm_sha256']==original['source']['raw_sha256']==scene['source']['raw_sha256'],'Existing shrub geographic source binding differs')
    need(layer.get('climate_source')==original.get('ecology')==scene.get('ecology'),'Existing shrub climate source binding differs')
    cover_ref=receipt(original['landcover_raster']['file'],layer['landcover_source']['sha256'])
    old,oe,old_ref=natural(original);new,ne,new_ref=natural(scene)
    need(layer.get('source_natural_mask_sha256')==(old_ref['sha256'] if old_ref else None),'Existing shrub natural-mask binding differs')
    rows=layer['instances'];need(isinstance(rows,list) and len(rows)<=30000 and len({r['id'] for r in rows})==len(rows),'Invalid existing shrub IDs/count')
    offsets=np.vstack([[0.,0.],np.column_stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)])]);before=[];after=[];clearances=[]
    for row in rows:
        variant=row['variant'];scale=row['scale'];radius=row['footprint_radius_m'];position=row['position_enu_m']
        need(type(variant) is int and 0<=variant<8 and isinstance(scale,(int,float)) and math.isfinite(scale) and .1<=scale<=3 and len(position)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) and abs(v)<=50000 for v in position),'Unsupported existing shrub geometry')
        need(isinstance(radius,(int,float)) and math.isfinite(radius) and 0<radius<=5 and abs(radius-(catalog[variant]['footprint_radius_m']*scale+.05))<1e-6 and abs(row['height_m']-catalog[variant]['height_m']*scale)<1e-6,'Existing shrub catalog footprint/height differs')
        # Radius already includes the source model's maximum 5 cm shader sway.
        # The source exclusion uses a polygonal radius+15 cm; retain at least
        # 5 cm beyond the true circular wind footprint after ribbon clipping.
        clearance=float(footprint.distance(Point(position[:2]))-radius);need(math.isfinite(clearance) and clearance>=.05,'Final footway enters preserved shrub wind footprint/margin');clearances.append(clearance)
        probes=np.asarray(position[:2])+offsets*radius;old_values=sample(old,oe,probes);new_values=sample(new,ne,probes)
        need(np.array_equal(old_values,new_values) and np.all(old_values.astype(int).sum(axis=1)<=25),'Natural rock/snow eligibility changed at an existing shrub footprint')
        before.extend(old_values.tolist());after.extend(new_values.tolist())
    updated=copy.deepcopy(layer)
    if new_ref:updated['source_natural_mask_sha256']=new_ref['sha256']
    elif 'source_natural_mask_sha256' in updated:updated['source_natural_mask_sha256']=None
    need({k:v for k,v in updated.items() if k!='source_natural_mask_sha256'}=={k:v for k,v in layer.items() if k!='source_natural_mask_sha256'},'Shrub preservation changed model or instances')
    scene['shrubs']=updated
    proof=dict(schema_version=1,model='footway_core_shrub_preservation_v1',source_scene=source_scene,source_layer_canonical_sha256=digest(layer),preserved_layer_canonical_sha256=digest(updated),instances_canonical_sha256=digest(rows),instances=len(rows),removed_instances=0,new_instances=0,all_rows_unchanged=True,asset_catalog=catalog_ref,landcover=cover_ref,old_natural_mask=old_ref,new_natural_mask=new_ref,natural_rg_probe_count=len(before),old_probe_values_sha256=digest(before),new_probe_values_sha256=digest(after),natural_rg_values_equal=True,natural_eligibility_threshold_sum_bytes=25,minimum_final_ribbon_clearance_beyond_wind_footprint_m=min(clearances) if clearances else None,required_clearance_m=.05,wind_footprint_includes_m=.05,producer=receipt(__file__),placement_model_reference=receipt(ROOT/'tools/generate_shrubs.py'),scope='Preserved every original core shrub row, source/asset identity and local natural-mask eligibility; actual final ribbon stays outside each full wind footprint. Only the global natural-mask SHA binding may change with explicit old/new receipts. No new shrub generation, species/density claim or GPU contact proof.')
    scene['pedestrian_shrub_preservation']=proof;return proof
