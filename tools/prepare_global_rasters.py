"""Attach a bounded, openly attributed global baseline to an OSM scene."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from download_cache import DownloadCache
from global_rasters import DATUM,download_global,validate_bbox
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]

def prepare(path,cache_gib=2,year=None):
    scene=json.loads(Path(path).read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude'];radius=scene['radius_m']*1.25
    dy=radius/111000;dx=dy/math.cos(math.radians(lat));bbox=[lon-dx,lat-dy,lon+dx,lat+dy];validate_bbox(bbox)
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    dem,dem_meta=download_global('dem',bbox,2049,cache,year)
    values=np.asarray(Image.open(dem),dtype=float);h,w=values.shape
    # Bilinear centre of an even/odd source crop, not the nearest grid cell.
    origin=float(np.mean(values[(h-1)//2:h//2+1,(w-1)//2:w//2+1]))
    # Preserve the required source crop before later catalog/cache activity can
    # evict the disposable DEM blob under a small user-selected cache budget.
    folder=ROOT/'data/rasters';folder.mkdir(parents=True,exist_ok=True)
    elevation=folder/('global_'+dem_meta['sha256'][:16]+'.tif');elevation.write_bytes(dem.read_bytes())
    image,image_meta=download_global('imagery',bbox,4096,cache,year)
    texture=folder/('global_'+image_meta['sha256'][:16]+'.png');texture.write_bytes(image.read_bytes())
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    sx=(ne[0]-sw[0])/w;sy=(ne[1]-sw[1])/h
    scene['terrain']={'width':w,'height':h,'west_m':sw[0]+sx/2,'east_m':ne[0]-sx/2,'south_m':sw[1]+sy/2,'north_m':ne[1]-sy/2,
        'heights_m':np.round(values-origin,4).ravel().tolist(),'origin_source_elevation_m':origin,'vertical_datum':DATUM,
        'material':f'/Game/Terrain/M_{scene["name"]}.M_{scene["name"]}',
        'dem_source':dem_meta,'dem_file':elevation.relative_to(ROOT).as_posix(),'imagery_source':image_meta,'imagery_file':texture.relative_to(ROOT).as_posix(),
        'imagery_extent_m':{'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]},'imagery_resolution_m':image_meta['output_spacing_m'],
        'sample_spacing_m':[sx,sy],'native_dem_spacing_m':30,'resolution_status':'Global baseline: 30 m DSM / 10 m Sentinel-2. Not highest available regional resolution; local open provider discovery pending.'}
    scene['origin'].update(altitude_m=origin,vertical_datum=DATUM)
    scene['raster_profile']={'id':'global_baseline','imagery_year':image_meta['acquisition_year'],'regional_source_discovery_complete':False}
    scene['limitations']=[v for v in scene.get('limitations',[]) if v!='flat terrain']+[
        '30 m surface elevation includes vegetation/buildings; it is not a local bare-earth terrain survey.',
        'Global 10 m imagery is a bounded baseline, not sufficient to reconstruct first-person detail or replace finer regional open imagery.']
    target=Path(path);temporary=target.with_suffix('.global.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')),encoding='utf-8');temporary.replace(target)
    return {'scene':scene['name'],'terrain_samples':[w,h],'imagery_pixels':[image_meta['response']['width'],image_meta['response']['height']],
            'source_ids':[s['id'] for s in dem_meta['sources']+image_meta['sources']],'saved_raster_bytes':dem_meta['bytes']+image_meta['bytes']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--year',type=int);a=p.parse_args()
    if not math.isfinite(a.cache_gib) or a.cache_gib<=0:p.error('Cache budget must be positive')
    print(json.dumps(prepare(a.scene,a.cache_gib,a.year),indent=2))
