"""Bounded native CHELSA precipitation normals; not real-time soil moisture."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window,from_bounds
from bounded_cog import BoundedCOG
from download_cache import DownloadCache
from global_rasters import validate_bbox
ROOT=Path(__file__).resolve().parents[1]


def crop(source,bbox,spec):
    validate_bbox(bbox)
    if source.crs.to_epsg()!=4326 or source.count!=1 or source.dtypes[0]!='uint16':raise ValueError('Unexpected precipitation grid')
    if source.transform.b or source.transform.d or not math.isclose(source.transform.a,1/120,abs_tol=1e-10) or not math.isclose(source.transform.e,-1/120,abs_tol=1e-10):
        raise ValueError('Unexpected precipitation transform')
    tags=source.tags()
    if tags.get('variable')!=spec['code'] or tags.get('datetime')!='1981-2010' or tags.get('version')!='2.1' or tags.get('variable_unit')!=spec['source_units']:
        raise ValueError('Review changed precipitation variable, period, version or units')
    if not math.isclose(source.scales[0],spec['scale']) or source.offsets[0]!=spec['offset'] or source.nodata!=spec['nodata']:
        raise ValueError('Review changed precipitation encoding')
    win=from_bounds(*bbox,source.transform);col=math.floor(win.col_off)-1;row=math.floor(win.row_off)-1
    win=Window(col,row,math.ceil(win.col_off+win.width)-col+1,math.ceil(win.row_off+win.height)-row+1)
    if not 0<win.width*win.height<=262144:raise ValueError('Precipitation crop exceeds scene budget')
    raw=source.read(1,window=win,boundless=True,fill_value=spec['nodata']);valid=raw!=spec['nodata']
    values=raw.astype(float)*source.scales[0]+source.offsets[0]
    if not np.isfinite(values[valid]).all() or (values[valid]<0).any():raise ValueError('Invalid precipitation samples')
    return {'bounds_lon_lat':list(rasterio.windows.bounds(win,source.transform)),'width':raw.shape[1],'height':raw.shape[0],
        'values':[[float(v) if good else None for v,good in zip(vrow,grow)] for vrow,grow in zip(values,valid)],
        'valid_cells':int(valid.sum()),'applied_scale':source.scales[0],'applied_offset':source.offsets[0],
        'resampling':'none; native 30 arc-second cells, one-cell interpolation margin'}


def prepare(path,cache_gib=2,radius_m=None):
    scene=json.loads(path.read_bytes());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    radius=max(scene['radius_m']*1.3,radius_m or 0)+200
    if not math.isfinite(radius) or not 1<=radius<=9000:raise ValueError('Precipitation radius must be 1–9000 m')
    dy=radius/110000;dx=dy/math.cos(math.radians(lat));bbox=[lon-dx,lat-dy,lon+dx,lat+dy];validate_bbox(bbox)
    catalog=json.loads((ROOT/'data/providers/chelsa_precipitation.json').read_bytes());cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    request={'schema_version':1,'catalog':catalog,'bbox':bbox};key='truthtracks://precipitation/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    try:
        hit=cache.get(key)
        if hit:payload=hit[0].read_bytes();network=0
        else:
            fields={};transfers={};network=0
            for name,spec in catalog['variables'].items():
                remote=BoundedCOG(spec['url'],spec['bytes'],spec['etag'],cache,max_bytes=8*1024**2)
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_CACHEMAX=16*1024**2):
                    with rasterio.open(spec['url'],opener=remote.open) as source:fields[name]=crop(source,bbox,spec)
                transfers[name]={'network_bytes':remote.transferred,'requested_block_bytes':remote.requested_bytes,'block_count':len(remote.served_blocks)};network+=remote.transferred
            content={'schema_version':1,'source':catalog,'fields':fields,'acquisition':transfers,
                'integrity':'Pinned source ETags and exact HTTP byte ranges; local crop SHA256. Whole-raster checksum not computed.',
                'scope':'1981–2010 modelled climate normals; liquid-water-equivalent kg/m2 equals mm. Not current rainfall, water-table elevation or measured soil moisture.'}
            payload=json.dumps(content,sort_keys=True,separators=(',',':')).encode();cache.put(key,payload)
    finally:cache.close()
    sha=hashlib.sha256(payload).hexdigest();target=ROOT/'data/ecology'/('precipitation_'+sha[:20]+'.json');target.write_bytes(payload)
    scene['precipitation']={'schema_version':1,'file':target.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),
        'provider':catalog['provider'],'period':catalog['period'],'license':catalog['license'],'doi':catalog['doi'],
        'limitations':'Kilometre-scale modelled climate normals, not current rainfall or soil moisture. Native missing cells retained; sampling never extrapolates across missing coastline data.'}
    temp=path.with_suffix('.precip.tmp');temp.write_text(json.dumps(scene,separators=(',',':')));temp.replace(path)
    print(json.dumps({'scene':scene['name'],'crop_bytes':len(payload),'network_bytes_this_call':network,'file':target.as_posix()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--radius',type=float)
    a=p.parse_args();prepare(a.scene,a.cache_gib,a.radius)
