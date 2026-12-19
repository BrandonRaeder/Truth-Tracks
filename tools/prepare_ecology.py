"""Scene-local climate evidence from the corrected Beck et al. 2023 v2 record.

Only selected ZIP members are transferred. Climate constrains inferred functional
types; it does not survey species, tree heights, seasonal state or urban planting.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from download_cache import DownloadCache
from global_rasters import validate_bbox

ROOT=Path(__file__).resolve().parents[1]
RECORD='https://api.figshare.com/v2/articles/21789074/versions/2'
ARCHIVE='https://ndownloader.figshare.com/files/61012822'
MEMBER='1991_2020/koppen_geiger_0p00833333.tif'
MAX_TRANSFER=16*1024**2


class RangeArchive(io.RawIOBase):
    """Fail closed if a server ignores Range or changes the pinned archive."""
    def __init__(self,url,size,etag,cache,opener=urllib.request.urlopen):
        self.url=url;self.size=size;self.etag=etag;self.cache=cache;self.opener=opener
        self.pos=0;self.transferred=0;self.requested=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        if whence not in (0,1,2):raise ValueError('Invalid seek origin')
        position=offset+(0 if whence==0 else self.pos if whence==1 else self.size)
        if not 0<=position<=self.size:raise ValueError('Archive seek outside source')
        self.pos=position;return position
    def read(self,size=-1):
        count=self.size-self.pos if size<0 else min(size,self.size-self.pos)
        if not count:return b''
        if count<0 or self.requested+count>MAX_TRANSFER:raise ValueError('Climate range-read budget exceeded')
        start=self.pos;end=start+count-1;self.requested+=count
        key=f'truthtracks://climate-range/{self.etag}/{start}-{end}'
        cached=self.cache.get(key)
        if cached:payload=cached[0].read_bytes()
        else:
            request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}',
                'If-Match':'"'+self.etag+'"','User-Agent':'TruthTracks/0.1 bounded geospatial acquisition'})
            with self.opener(request,timeout=60) as response:
                if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                    raise ValueError('Climate source did not honor the exact byte range')
                if response.headers.get('ETag','').strip('"')!=self.etag:raise ValueError('Climate archive ETag changed')
                payload=response.read(count+1)
            if len(payload)!=count:raise ValueError('Truncated climate range')
            self.transferred+=count
            self.cache.put(key,payload,{'source_url':self.url,'source_etag':self.etag,'range':[start,end]})
        if len(payload)!=count:raise ValueError('Invalid cached climate range')
        self.pos+=count;return payload


def acquire(cache):
    record,record_meta=cache.fetch(RECORD,max_bytes=1024**2);metadata=json.loads(record.read_bytes())
    if metadata['version']!=2 or metadata['license']['name']!='CC BY 4.0':raise ValueError('Review changed climate version/license')
    archive=next(f for f in metadata['files'] if f['id']==61012822 and f['name']=='koppen_geiger_tif.zip')
    if archive['download_url']!=ARCHIVE or not 0<archive['size']<160*1024**2:raise ValueError('Unexpected climate archive')
    md5=archive['computed_md5'];key=f'truthtracks://climate-member/{md5}/{MEMBER}'
    cached=cache.get(key)
    if cached:return cached
    reader=RangeArchive(ARCHIVE,archive['size'],md5,cache)
    with zipfile.ZipFile(reader) as source:
        info=source.getinfo(MEMBER)
        if info.file_size>32*1024**2 or info.compress_size>12*1024**2:raise ValueError('Climate member exceeds budget')
        raster=source.read(info) # zipfile validates the member CRC.
        legend_info=source.getinfo('legend.txt')
        if legend_info.file_size>16384:raise ValueError('Unexpected climate legend size')
        legend=source.read(legend_info).decode('utf-8-sig')
    return cache.put(key,raster,{'provider':'Beck et al. (2023), corrected January 2026 v2',
        'doi':metadata['doi'],'record_url':RECORD,'record_sha256':record_meta['sha256'],
        'source_url':ARCHIVE,'archive_etag':md5,'member':MEMBER,'member_crc32':info.CRC,
        'legend':legend,'legend_sha256':hashlib.sha256(legend.encode()).hexdigest(),
        'license':'CC BY 4.0','license_url':metadata['license']['url'],'period':'1991-2020',
        'archive_bytes':archive['size'],'initial_member_network_bytes':reader.transferred,
        'integrity':'Pinned archive ETag, exact HTTP ranges, ZIP member CRC and local SHA256; entire archive not downloaded/hashed.',
        'confidence':'No confidence raster supplied in this selected archive; class uncertainty remains unquantified.'})


def crop(source_path,bbox):
    validate_bbox(bbox)
    with rasterio.open(source_path) as source:
        if source.crs.to_epsg()!=4326 or source.count!=1:raise ValueError('Unexpected climate grid CRS/bands')
        if abs(source.transform.a-1/120)>1e-8 or abs(source.transform.e+1/120)>1e-8:raise ValueError('Unexpected climate grid spacing')
        window=from_bounds(*bbox,source.transform)
        col=math.floor(window.col_off);row=math.floor(window.row_off)
        window=Window(col,row,math.ceil(window.col_off+window.width)-col,math.ceil(window.row_off+window.height)-row)
        if window.width*window.height>65536:raise ValueError('Climate crop exceeds scene budget')
        values=source.read(1,window=window,boundless=True,fill_value=0)
        if not np.isin(values,np.arange(31)).all():raise ValueError('Unknown climate class code')
        return {'bounds_lon_lat':list(rasterio.windows.bounds(window,source.transform)),
                'width':values.shape[1],'height':values.shape[0],'classes':values.tolist(),
                'pixel_spacing_degrees':1/120,'resampling':'none; native categorical cells','nodata':0}


def prepare(scene_path,cache_gib=2,radius_m=None):
    path=Path(scene_path);scene=json.loads(path.read_text());lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    radius=max(scene['radius_m']*1.3,radius_m or 0)+2000 # Coastal climate-mask lookup halo.
    if not math.isfinite(radius) or not 1<=radius<=9000:raise ValueError('Ecology footprint with halo must be 1–9000 m')
    dy=radius/110000;dx=dy/math.cos(math.radians(lat))
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        source,metadata=acquire(cache);grid=crop(source,[lon-dx,lat-dy,lon+dx,lat+dy])
    finally:cache.close()
    content={'schema_version':1,'source':metadata,'grid':grid}
    payload=json.dumps(content,sort_keys=True,separators=(',',':')).encode();sha=hashlib.sha256(payload).hexdigest()
    target=ROOT/'data/ecology'/(sha[:20]+'.json');target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
    scene['ecology']={'schema_version':1,'file':target.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),
        'source_doi':metadata['doi'],'climate_period':'1991-2020','classification_resolution':'30 arc-seconds, approximately 1 km',
        'limitations':'Climate is a broad constraint, not a measured species/height/season inventory. No confidence raster. Urban plantings may differ.'}
    temporary=path.with_suffix('.ecology.tmp');temporary.write_text(json.dumps(scene,indent=2));temporary.replace(path)
    print(json.dumps({'scene':scene['name'],'climate_codes':np.unique(grid['classes']).tolist(),'crop_bytes':len(payload),'source_doi':metadata['doi']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--cache-gib',type=float,default=2);p.add_argument('--radius',type=float)
    a=p.parse_args();prepare(a.scene,a.cache_gib,a.radius)
