"""Fetch a bounded, categorical ESA WorldCover crop through COG range reads."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_bounds
from rasterio.enums import Resampling
from PIL import Image
from download_cache import DownloadCache, fetch_bytes
from prepare_rasters import ROOT
from prepare_scene import local_point


def main():
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--cache-gib',type=float,default=2);args=parser.parse_args()
    scene=json.loads(args.scene.read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    radius=scene['radius_m']*1.25;dy=radius/111000;dx=dy/math.cos(math.radians(lat))
    bbox=[lon-dx,lat-dy,lon+dx,lat+dy]
    cache=DownloadCache(ROOT/'data/cache/http',int(args.cache_gib*1024**3))
    query='https://planetarycomputer.microsoft.com/api/stac/v1/search?'+urllib.parse.urlencode({'collections':'esa-worldcover','bbox':','.join(map(str,bbox)),'datetime':'2021-01-01/2022-01-01','limit':20})
    # The STAC API now rejects date-only ranges (400 'Invalid RFC3339 datetime'): a response cached for the original
    # query is used as before (same catalog, same scene); otherwise the same 2021 range is asked as RFC3339 timestamps.
    hit=cache.get(query)
    if hit is None:query=query.replace(urllib.parse.quote('2021-01-01/2022-01-01',safe=''),urllib.parse.quote('2021-01-01T00:00:00Z/2022-01-01T00:00:00Z',safe=''))
    path,query_metadata=hit if hit is not None else cache.fetch(query);data=json.loads(path.read_bytes())
    items=sorted(data.get('features',[]),key=lambda i:i['id'])
    if not items:parser.error('WorldCover coverage unavailable')
    if any(x.get('rel')=='next' for x in data.get('links',[])):parser.error('WorldCover catalog truncated')
    if any(not i['assets']['map']['href'].startswith('https://ai4edataeuwest.blob.core.windows.net/esa-worldcover/') for i in items):
        parser.error('Unexpected WorldCover host; review before access')
    sw=local_point(bbox[1],bbox[0],lat,lon);ne=local_point(bbox[3],bbox[2],lat,lon)
    width=math.ceil((ne[0]-sw[0])/10);height=math.ceil((ne[1]-sw[1])/10)
    key='truthtracks://worldcover-mosaic/'+hashlib.sha256(json.dumps([[i['id'] for i in items],bbox,width,height]).encode()).hexdigest()
    hit=cache.get(key)
    if hit:payload=hit[0].read_bytes();metadata=hit[1]
    else:
        classes=np.zeros((height,width),dtype=np.uint8);sources=[]
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_RETRY_DELAY='1'):
                for item in items:
                    if np.all(classes):break
                    url=item['assets']['map']['href']
                    sign='https://planetarycomputer.microsoft.com/api/sas/v1/sign?'+urllib.parse.urlencode({'href':url})
                    signed=json.loads(fetch_bytes(sign,max_bytes=1024*1024)[0])['href']
                    with rasterio.open(signed) as source, WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*bbox,width,height),width=width,height=height,resampling=Resampling.nearest,src_nodata=0,nodata=0) as view:
                        tile=view.read(1);use=(classes==0)&(tile!=0);classes[use]=tile[use]
                        if use.any():sources.append({'item_id':item['id'],'source_url':url,'contributed_pixels':int(use.sum())})
                if not np.all(classes):raise ValueError('Land-cover mosaic has missing pixels')
        except Exception as error:
            raise RuntimeError('WorldCover COG read failed: '+type(error).__name__) from None
        output=io.BytesIO();Image.fromarray(classes).save(output,format='PNG');payload=output.getvalue()
        metadata={'provider':'ESA WorldCover 2021 v200 via Planetary Computer','sources':sources,'catalog_sha256':query_metadata['sha256'],'license':'CC-BY-4.0','license_url':'https://esa-worldcover.org/en/data-access','attribution':'© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium','nominal_resolution_m':10,'resampling':'nearest','bbox':bbox}
        _,metadata=cache.put(key,payload,metadata)
    output=ROOT/'data/rasters'/('worldcover_'+metadata['sha256'][:16]+'.png');output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(payload)
    scene['landcover_raster']={'file':output.relative_to(ROOT).as_posix(),'width':width,'height':height,'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1],'source':metadata}
    args.scene.write_text(json.dumps(scene,indent=2))
    values,counts=np.unique(np.asarray(Image.open(output)),return_counts=True)
    print(json.dumps({'file':str(output),'class_counts':dict(zip(map(int,values),map(int,counts)))}))


if __name__=='__main__':main()
