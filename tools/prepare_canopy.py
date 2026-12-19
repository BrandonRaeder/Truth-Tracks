"""Bounded native-grid windows from Meta/WRI CHMv2, not source imagery.

Heights are model estimates, not individual-tree lidar measurements. The COG
validity mask excludes cloud-flagged input. A valid zero is evidence of low cover.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window,from_bounds
from download_cache import DownloadCache
from global_rasters import validate_bbox

ROOT=Path(__file__).resolve().parents[1]
HOST='https://dataforgood-fb-data.s3.amazonaws.com/'
PREFIX='forests/v2/global/dinov3_global_chm_v2_ml3/'
MAX_PIXELS=64*1024**2


def tiles(bbox):
    validate_bbox(bbox)
    def xy(lon,lat):return ((lon+180)/360*1024,(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*1024)
    x0,y0=xy(bbox[0],bbox[3]);x1,y1=xy(bbox[2],bbox[1]);result=[]
    for x in range(max(0,int(x0)),min(1023,int(x1))+1):
        for y in range(max(0,int(y0)),min(1023,int(y1))+1):
            result.append(''.join(str(((x>>i)&1)+2*((y>>i)&1)) for i in range(9,-1,-1)))
    if len(result)>16:raise ValueError('Canopy request exceeds sixteen source tiles')
    return result


def discover(tile,cache):
    key=PREFIX+'chm/'+tile+'.tif'
    url=HOST+'?'+urllib.parse.urlencode({'list-type':2,'prefix':key,'max-keys':2})
    path,meta=cache.fetch(url,max_bytes=65536);root=ET.fromstring(path.read_bytes());ns={'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
    if root.findtext('s:IsTruncated',namespaces=ns)!='false':raise ValueError('Canopy source listing truncated')
    for item in root.findall('s:Contents',ns):
        if item.findtext('s:Key',namespaces=ns)==key:
            return {'tile':tile,'url':HOST+key,'etag':item.findtext('s:ETag',namespaces=ns),
                    'source_bytes':int(item.findtext('s:Size',namespaces=ns)),'listing_sha256':meta['sha256']}
    return None


def read_window(source,bbox,remaining):
    if source.crs.to_epsg()!=3857 or source.count!=1 or source.dtypes[0]!='uint8' or source.scales!=(1.,) or source.offsets!=(0.,):
        raise ValueError('Unexpected canopy source encoding')
    bounds=transform_bounds(4326,source.crs,*bbox);window=from_bounds(*bounds,source.transform)
    left=max(0,math.floor(window.col_off));top=max(0,math.floor(window.row_off))
    right=min(source.width,math.ceil(window.col_off+window.width));bottom=min(source.height,math.ceil(window.row_off+window.height))
    if right<=left or bottom<=top:raise ValueError('Disjoint canopy source window')
    window=Window(left,top,right-left,bottom-top)
    factor=1;limit=min(16*1024**2,remaining)
    if limit<1:raise ValueError('Canopy output pixel budget exhausted')
    while math.ceil(window.width/factor)*math.ceil(window.height/factor)>limit:factor*=2
    if factor>1 and factor not in source.overviews(1):raise ValueError('Required canopy overview unavailable')
    shape=(math.ceil(window.height/factor),math.ceil(window.width/factor));pixels=shape[0]*shape[1]
    heights=source.read(1,window=window,out_shape=shape,resampling=Resampling.nearest)
    valid=source.read_masks(1,window=window,out_shape=shape,resampling=Resampling.nearest)>0
    block_h,block_w=source.block_shapes[0]
    blocks=(math.ceil(right/block_w)-left//block_w)*(math.ceil(bottom/block_h)-top//block_h)
    transform=source.window_transform(window)*Affine.scale(window.width/shape[1],window.height/shape[0])
    return heights,valid,transform,pixels,blocks*block_h*block_w*2,factor


def prepare(path,cache_gib=2,radius_m=None):
    path=Path(path);scene=json.loads(path.read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    radius=max(scene['radius_m']*1.3,radius_m or 0)+20
    if not math.isfinite(radius) or not 1<=radius<=6600:raise ValueError('Canopy radius outside scene limits')
    dy=radius/110000;dx=dy/math.cos(math.radians(lat));bbox=[lon-dx,lat-dy,lon+dx,lat+dy]
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3));products=[];missing=[];used=0
    try:
        for tile in tiles(bbox):
            item=discover(tile,cache)
            if item is None:missing.append(tile);continue
            key='truthtracks://canopy-v2-crop2/'+hashlib.sha256(json.dumps([item,bbox],sort_keys=True).encode()).hexdigest()
            cached=cache.get(key)
            if cached:payload=cached[0].read_bytes();meta=cached[1];used+=meta['pixels']
            else:
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60'):
                    with rasterio.open(item['url']) as source:height,valid,transform,pixels,blocks,factor=read_window(source,bbox,MAX_PIXELS-used)
                used+=pixels
                out=io.BytesIO();np.savez_compressed(out,height_m=height,valid=valid);payload=out.getvalue()
                meta={**item,'transform':list(transform)[:6],'shape':list(height.shape),'pixels':pixels,
                      'estimated_uncompressed_block_bytes':blocks,'valid_pixels':int(valid.sum()),
                      'overview_factor':factor,'resampling':'nearest with provider overview when capped; zero height remains valid',
                      'pixel_spacing_mercator_m':[transform.a,-transform.e],
                      'approximate_ground_spacing_m':[transform.a*math.cos(math.radians(lat)),-transform.e*math.cos(math.radians(lat))]}
                _,meta=cache.put(key,payload,meta)
            if used>MAX_PIXELS:raise ValueError('Cached native canopy windows exceed pixel budget')
            target=ROOT/'data/ecology'/('canopy_'+meta['sha256'][:20]+'.npz');target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
            products.append({**meta,'file':target.relative_to(ROOT).as_posix()})
    finally:cache.close()
    scene['canopy_evidence']={'schema_version':1,'status':'ready' if products else 'unavailable','provider':'Meta/WRI CHMv2 (2026)',
        'license':'CC BY 4.0','license_url':'https://creativecommons.org/licenses/by/4.0/',
        'source':'https://registry.opendata.aws/dataforgood-fb-forestsv2/',
        'attribution':'Meta and World Resources Institute (WRI), 2026, Canopy Height Maps v2. Source imagery for CHM © Vantor. Modified: bounded crops; accessed '+dt.date.today().isoformat()+'.',
        'bbox':bbox,'tiles':products,'unavailable_tiles':missing,'resampling':'native where within budget; explicit nearest/overview sampling for larger windows',
        'height_units':'metres above ground; predicted canopy top height',
        'validity':'Provider GDAL mask excludes cloud-flagged pixels; valid zero height retained.',
        'observation_dates':'Per-pixel observation dates not yet ingested; 2026 is product release, not image acquisition.',
        'limitations':['Model errors and temporal mismatch remain; not surveyed individual trees.','Cloud/missing-source positions retain an explicitly counted climate prior.',
                        'Species, crown geometry and seasonal state are not provided.']}
    temporary=path.with_suffix('.canopy.tmp');temporary.write_text(json.dumps(scene,indent=2));temporary.replace(path)
    print(json.dumps({'scene':scene['name'],'canopy_status':scene['canopy_evidence']['status'],'tiles':len(products),'pixels':used,'saved_bytes':sum(t['bytes'] for t in products)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--radius',type=float)
    a=p.parse_args();prepare(a.scene,a.cache_gib,a.radius)
