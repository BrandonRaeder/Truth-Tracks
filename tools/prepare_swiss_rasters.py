"""Upgrade eligible global scenes to a consistent Swiss core/context profile."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from download_cache import DownloadCache
from prepare_scene import local_point
from swiss_rasters import DATUM, CoverageUnavailable, coverage, plausible, download_swiss

ROOT=Path(__file__).resolve().parents[1]

def bbox_for(lat,lon,radius):
    dy=radius/111000;dx=dy/math.cos(math.radians(lat))
    return [lon-dx,lat-dy,lon+dx,lat+dy]

def prepare(path,cache_gib=2,context_radius=0,feature_radius=0):
    path=Path(path);scene=json.loads(path.read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    bbox=bbox_for(lat,lon,scene['radius_m']*1.25)
    if not plausible(bbox):return {'status':'outside_swiss_discovery_bounds'}
    # One datum/profile for every displayed elevation. Border footprints without
    # complete coverage retain the global baseline, with the reason recorded.
    radius=max(scene['radius_m']*1.25+260,context_radius,feature_radius+260)
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        for kind in ('dem','imagery'):coverage(kind,bbox_for(lat,lon,radius),cache)
    except CoverageUnavailable as error:
        scene.setdefault('regional_source_checks',[]).append({'provider':'swisstopo','status':'incomplete_footprint','reason':str(error)})
        path.write_text(json.dumps(scene,separators=(',',':')));cache.close()
        return {'status':'retained_global_baseline','reason':str(error)}
    folder=ROOT/'data/rasters';folder.mkdir(parents=True,exist_ok=True)
    dem,dem_meta=download_swiss('dem',bbox,2049,cache)
    elevation=folder/('swiss_'+dem_meta['sha256'][:16]+'.tif');elevation.write_bytes(dem.read_bytes())
    values=np.asarray(Image.open(elevation),dtype=float);h,w=values.shape
    origin=float(np.mean(values[(h-1)//2:h//2+1,(w-1)//2:w//2+1]))
    image,image_meta=download_swiss('imagery',bbox,8192,cache)
    texture=folder/('swiss_'+image_meta['sha256'][:16]+'.png');texture.write_bytes(image.read_bytes());cache.close()
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    sx=(ne[0]-sw[0])/w;sy=(ne[1]-sw[1])/h
    scene['terrain']={'width':w,'height':h,'west_m':sw[0]+sx/2,'east_m':ne[0]-sx/2,'south_m':sw[1]+sy/2,'north_m':ne[1]-sy/2,
        'heights_m':np.round(values-origin,4).ravel().tolist(),'origin_source_elevation_m':origin,'vertical_datum':DATUM,
        'material':f'/Game/Terrain/M_{scene["name"]}.M_{scene["name"]}',
        'dem_source':dem_meta,'dem_file':elevation.relative_to(ROOT).as_posix(),'imagery_source':image_meta,'imagery_file':texture.relative_to(ROOT).as_posix(),
        'imagery_extent_m':{'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]},'imagery_resolution_m':image_meta['output_spacing_m'],
        'sample_spacing_m':[sx,sy],'native_dem_spacing_m':dem_meta['native_resolution_m'],
        'resolution_status':'Swiss regional COG windows; delivered grid and output cap recorded separately from acquisition detail/accuracy.'}
    scene['origin'].update(altitude_m=origin,vertical_datum=DATUM)
    years=Counter()
    for source in image_meta['sources']:years[int(source['catalog_datetime'][:4])]+=source['contributed_pixels']
    preferred_year=max(years,key=lambda year:(years[year],year))
    scene['raster_profile']={'id':'swiss_open','vertical_datum':DATUM,'regional_source_discovery_complete':False,
                             'coverage_checked_radius_m':radius,'attribution':'©swisstopo','imagery_preferred_product_year':preferred_year,
                             'imagery_date_policy':'Surrounding imagery prefers the dominant core product year at equal delivered spacing; exact acquisition dates remain unverified.'}
    scene['limitations']=[v for v in scene.get('limitations',[]) if not v.startswith(('30 m surface elevation','Global 10 m imagery'))]+[
        'Swiss heights preserve LN02; no implicit transformation to ellipsoidal height or EGM2008.',
        'Swiss grid spacing may exceed acquisition detail; snow and vegetation dates may differ from imagery.']
    temporary=path.with_suffix('.swiss.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));temporary.replace(path)
    return {'status':'swiss_open','grid':[w,h],'imagery':[image_meta['response']['width'],image_meta['response']['height']],
            'origin_ln02_m':origin,'dem_spacing_m':[sx,sy],'imagery_spacing_m':image_meta['output_spacing_m']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2)
    p.add_argument('--context-radius',type=float,default=0);p.add_argument('--feature-radius',type=float,default=0);a=p.parse_args()
    print(json.dumps(prepare(a.scene,a.cache_gib,a.context_radius,a.feature_radius),indent=2))
