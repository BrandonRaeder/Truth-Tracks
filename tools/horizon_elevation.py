"""Bounded distant elevation evidence, independent of near-field scene detail.

This stage does not publish scene geometry. Copernicus elevations remain in
their EGM2008 vertical datum until a renderer explicitly aligns the display.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
from urllib.request import Request,urlopen
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from bounded_cog import BoundedCOG
from download_cache import DownloadCache
from global_rasters import DATUM,DEM_LICENSE,DEM_NOTICE,DEM_LIABILITY

ROOT=Path(__file__).resolve().parents[1]
INDEX_LIMIT=4*1024**2
TRANSFER_LIMIT=96*1024**2
TILE_LIMIT=32

def grid(latitude,longitude,radius,spacing):
    if not all(math.isfinite(x) for x in (latitude,longitude,radius,spacing)):
        raise ValueError('Nonfinite horizon request')
    if not -80<=latitude<=80 or not -180<=longitude<=180 or not 20000<=radius<=150000 or not 200<=spacing<=1000:
        raise ValueError('Horizon supports latitude +/-80, radius 20-150 km and spacing 200-1000 m')
    dy=radius/110000;dx=dy/math.cos(math.radians(latitude))
    bbox=[longitude-dx,latitude-dy,longitude+dx,latitude+dy]
    if bbox[0]<-180 or bbox[2]>180 or bbox[1]<-85 or bbox[3]>85:
        raise ValueError('Wrapped or polar horizon requests require a separate coordinate model')
    size=math.ceil(2*radius/spacing)
    if size>1200:raise ValueError('Horizon raster exceeds 1200-square budget')
    cells=[(lat,lon) for lat in range(math.floor(bbox[1]),math.ceil(bbox[3])) for lon in range(math.floor(bbox[0]),math.ceil(bbox[2]))]
    if len(cells)>TILE_LIMIT:raise ValueError('Horizon exceeds geographic tile budget')
    return bbox,size,cells

def parse_index(data,resolution):
    code='10' if resolution==30 else '30'
    pattern=re.compile(r'Copernicus_DSM_COG_'+code+r'_([NS])(\d{2})_00_([EW])(\d{3})_00_DEM')
    result={}
    for line in data.decode('ascii').splitlines():
        match=pattern.fullmatch(line.strip())
        if not match:raise ValueError('Unexpected Copernicus index entry')
        ns,lat,ew,lon=match.groups();lat=int(lat)*(1 if ns=='N' else -1);lon=int(lon)*(1 if ew=='E' else -1)
        if not -90<=lat<90 or not -180<=lon<180 or (lat,lon) in result:raise ValueError('Invalid or duplicate elevation tile')
        result[lat,lon]=line.strip()
    if len(result)<10000:raise ValueError('Incomplete global elevation index')
    return result

def choose(cells,public30,global90):
    sources=[];ocean=[]
    for cell in cells:
        if cell in public30:sources.append((cell,30,public30[cell]))
        elif cell in global90:sources.append((cell,90,global90[cell]))
        else:ocean.append(cell)
    return sources,ocean

def identity(url):
    with urlopen(Request(url,method='HEAD',headers={'User-Agent':'TruthTracks/0.1 bounded horizon'}),timeout=30) as response:
        size=int(response.headers['Content-Length']);etag=response.headers.get('ETag')
    if not 0<size<256*1024**2 or not etag:raise ValueError('Invalid elevation source identity')
    return size,etag

def fill_documented_ocean(values,source_index,bbox,ocean):
    h,w=values.shape
    xs=bbox[0]+(np.arange(w)+.5)*(bbox[2]-bbox[0])/w
    ys=bbox[3]-(np.arange(h)+.5)*(bbox[3]-bbox[1])/h
    marked=np.zeros(values.shape,dtype=bool)
    for lat,lon in ocean:
        marked|=(np.floor(ys)[:,None]==lat)&(np.floor(xs)[None,:]==lon)
    fill=marked&~np.isfinite(values);values[fill]=0;source_index[fill]=0
    if not np.isfinite(values).all():raise ValueError('Missing elevation inside a documented land tile; no zero-height fallback')
    return int(fill.sum())

def acquire(scene_path,radius=100000,spacing=250,cache_gib=2):
    scene=json.loads(Path(scene_path).read_bytes());origin=scene['origin']
    bbox,size,cells=grid(origin['latitude'],origin['longitude'],radius,spacing)
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        indexes={};index_refs=[]
        for resolution in (30,90):
            url=f'https://copernicus-dem-{resolution}m.s3.amazonaws.com/tileList.txt'
            path,meta=cache.fetch(url,max_bytes=INDEX_LIMIT);indexes[resolution]=parse_index(path.read_bytes(),resolution)
            index_refs.append({'resolution_m':resolution,'url':url,'sha256':meta['sha256'],'bytes':path.stat().st_size})
        request={'version':1,'bbox':bbox,'size':size,'indexes':index_refs}
        key='truthtracks://horizon-elevation/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
        hit=cache.get(key)
        if hit:
            binary,record=hit
            result=dict(record);result.pop('request',None);result.pop('bytes',None);result.pop('sha256',None)
        else:
            selected,ocean=choose(cells,indexes[30],indexes[90])
            values=np.full((size,size),np.nan,dtype=np.float32);source_index=np.full((size,size),65535,dtype=np.uint16)
            sources=[];requested=0;transferred=0
            for index,(cell,resolution,name) in enumerate(selected,1):
                url=f'https://copernicus-dem-{resolution}m.s3.amazonaws.com/{name}/{name}.tif'
                length,etag=identity(url);budget=min(16*1024**2,TRANSFER_LIMIT-requested)
                reader=BoundedCOG(url,length,etag,cache,max_bytes=budget)
                with rasterio.open(url,opener=reader.open) as source:
                    if source.crs.to_epsg()!=4326 or source.count!=1 or source.dtypes[0]!='float32':raise ValueError('Unexpected Copernicus source layout')
                    with WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*bbox,size,size),width=size,height=size,
                        resampling=Resampling.bilinear,dtype='float32',nodata=float('nan')) as view:
                        tile=view.read(1,masked=True).filled(np.nan)
                    info={'crs':str(source.crs),'shape':[source.height,source.width],'transform':list(source.transform)[:6],'overviews':source.overviews(1)}
                valid=np.isfinite(tile)&(tile>-500)&(tile<9000)
                if np.any(np.isfinite(tile)&~valid):raise ValueError('Invalid horizon elevation value')
                use=valid&~np.isfinite(values);values[use]=tile[use];source_index[use]=index
                requested+=reader.requested_bytes;transferred+=reader.transferred
                sources.append({'index':index,'tile':name,'cell_south_west':list(cell),'nominal_resolution_m':resolution,
                    'url':url,'etag':etag,'source_bytes':length,'requested_range_bytes':reader.requested_bytes,'transferred_bytes':reader.transferred,
                    'contributed_pixels':int(use.sum()),'grid':info})
                print(f'Horizon tile {index}/{len(selected)}; unique range bytes {requested}',flush=True)
            filled=fill_documented_ocean(values,source_index,bbox,ocean)
            result={'schema_version':1,'status':'elevation_evidence_only','display_only':True,'bounds_lon_lat':bbox,'width':size,'height':size,
                'latitude':origin['latitude'],'longitude':origin['longitude'],'radius_m':radius,'target_spacing_m':spacing,
                'vertical_datum':DATUM,'sources':sources,'indexes':index_refs,'ocean_only_cells':[list(cell) for cell in ocean],
                'ocean_filled_pixels':filled,'requested_range_bytes':requested,'transferred_range_bytes':transferred,
                'transfer_limit_bytes':TRANSFER_LIMIT,'license_url':DEM_LICENSE,'attribution':DEM_NOTICE,'liability':DEM_LIABILITY,
                'documentation':'https://copernicus-dem-30m.s3.amazonaws.com/readme.html',
                'limitations':['Distant display evidence only; no near-field terrain replacement or target truth.','Output samples are a bounded overview, not native 30/90 m resolution.',
                    'GLO-30 public tiles preferred; GLO-90 fallback where GLO-30 is absent. Only absence from both complete tile indexes permits a zero-height ocean tile.',
                    'DSM includes vegetation/buildings; source dates are not current conditions.','Sea/lake shore geometry and imagery are not prepared by this stage.',
                    'Vertical alignment to the existing context and renderer integration are pending; EGM2008 values are retained unchanged.']}
            buffer=io.BytesIO();np.savez_compressed(buffer,elevation_egm2008_m=values,source_index=source_index)
            binary,_=cache.put(key,buffer.getvalue(),result)
        folder=ROOT/'data/horizon';folder.mkdir(exist_ok=True)
        payload=binary.read_bytes();digest=hashlib.sha256(payload).hexdigest()
        target=folder/(digest[:20]+'.npz');target.write_bytes(payload)
        result['artifact']={'file':target.relative_to(ROOT).as_posix(),'sha256':digest,'bytes':len(payload)}
        metadata=folder/(digest[:20]+'.json');metadata.write_text(json.dumps(result,indent=2))
        return metadata,result
    finally:cache.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--radius',type=float,default=100000);parser.add_argument('--spacing',type=float,default=250);parser.add_argument('--cache-gib',type=float,default=2);args=parser.parse_args()
    path,result=acquire(args.scene,args.radius,args.spacing,args.cache_gib)
    print(json.dumps({'metadata':str(path),'artifact':result['artifact'],'source_tiles':len(result['sources']),'range_bytes':result['requested_range_bytes'],'status':result['status']},indent=2))
