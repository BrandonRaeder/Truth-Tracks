"""Scene-local native categorical windows from CGLS forest type, epoch 2019.

HTTP range reads retain only the requested crop; no global file is downloaded.
This constrains leaf type, not individual species, age or current forest cover.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from download_cache import DownloadCache
from global_rasters import validate_bbox

ROOT=Path(__file__).resolve().parents[1]
URL='https://zenodo.org/api/records/3939050/files/PROBAV_LC100_global_v3.0.1_2019-nrt_Forest-Type-layer_EPSG-4326.tif/content'
SOURCE={'provider':'Copernicus Global Land Service LC100 collection 3',
        'url':URL,'doi':'10.5281/zenodo.3939050','epoch':2019,'license':'CC BY 4.0',
        'attribution':'Copernicus Global Land Service, Buchhorn et al., 2020; forest-type layer, cropped.',
        'catalog_checksum':'md5:17aed9604a2df8f0247f0ff0e297c1c4',
        'checksum_scope':'Provider checksum of full raster; local crop has its own verified SHA-256.',
        'classification_resolution':'100 m product, native geographic grid',
        'legend':{'0':'unknown','1':'evergreen needleleaf','2':'evergreen broadleaf','3':'deciduous needleleaf','4':'deciduous broadleaf','5':'mixed','255':'missing'}}


def crop(source_path,bbox):
    validate_bbox(bbox)
    with rasterio.open(source_path) as source:
        if source.crs.to_epsg()!=4326 or source.count!=1 or source.dtypes[0]!='uint8':raise ValueError('Unexpected forest-type grid')
        if source.transform.b or source.transform.d or source.transform.a<=0 or source.transform.e>=0:raise ValueError('Unsupported categorical transform')
        window=from_bounds(*bbox,source.transform)
        col=math.floor(window.col_off);row=math.floor(window.row_off)
        window=Window(col,row,math.ceil(window.col_off+window.width)-col,math.ceil(window.row_off+window.height)-row)
        if not 0<window.width*window.height<=262144:raise ValueError('Forest-type crop exceeds scene budget')
        values=source.read(1,window=window,boundless=True,fill_value=255)
        if not np.isin(values,[0,1,2,3,4,5,255]).all():raise ValueError('Unknown forest-type class')
        return {'bounds_lon_lat':list(rasterio.windows.bounds(window,source.transform)),
                'width':values.shape[1],'height':values.shape[0],'classes':values.tolist(),
                'resampling':'none; native categorical cells','nodata':255}


def prepare(path,cache_gib=2,radius_m=None):
    scene=json.loads(path.read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    radius=max(scene['radius_m']*1.3,radius_m or 0)+200
    if not math.isfinite(radius) or not 1<=radius<=9000:raise ValueError('Forest-type radius must be 1–9000 m')
    dy=radius/110000;dx=dy/math.cos(math.radians(lat));bbox=[lon-dx,lat-dy,lon+dx,lat+dy]
    validate_bbox(bbox)
    request={'version':1,'source':URL,'bbox':bbox}
    key='truthtracks://forest-type/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        hit=cache.get(key)
        if hit:payload=hit[0].read_bytes()
        else:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='30',GDAL_HTTP_MAX_RETRY='1',CPL_VSIL_CURL_CACHE_SIZE=8*1024**2,GDAL_CACHEMAX=32*1024**2):
                grid=crop(URL,bbox)
            payload=json.dumps({'schema_version':1,'source':SOURCE,'grid':grid},sort_keys=True,separators=(',',':')).encode()
            cache.put(key,payload,SOURCE)
    finally:cache.close()
    sha=hashlib.sha256(payload).hexdigest();target=ROOT/'data/ecology'/('forest_type_'+sha[:20]+'.json')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
    scene['forest_type']={'schema_version':1,'file':target.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),
        'source':SOURCE,'limitations':'2019 coarse functional leaf types, not current species or individual trees. Mixed, unknown and missing cells retain climate priors. Forest placement still uses finer WorldCover and canopy evidence.'}
    temporary=path.with_suffix('.forest_type.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));temporary.replace(path)
    print(json.dumps({'scene':scene['name'],'forest_type_crop_bytes':len(payload),'classes':np.unique(json.loads(payload)['grid']['classes']).tolist()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--radius',type=float)
    a=p.parse_args();prepare(a.scene,a.cache_gib,a.radius)
