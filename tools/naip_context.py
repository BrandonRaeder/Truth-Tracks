"""Bounded NAIP display windows using the core's resolution/date selection rule."""
import datetime as dt
import hashlib
import io
import json
import math
import urllib.parse
import urllib.request
from contextlib import ExitStack
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling,ColorInterp
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

STAC='https://planetarycomputer.microsoft.com/api/stac/v1'


def has_uncovered_pixels(item_bounds,bbox,covered):
    """Conservative bounding window; skip fully covered older overlapping tiles."""
    height,width=covered.shape
    left=max(0,math.floor((item_bounds[0]-bbox[0])/(bbox[2]-bbox[0])*width)-1)
    right=min(width,math.ceil((item_bounds[2]-bbox[0])/(bbox[2]-bbox[0])*width)+1)
    top=max(0,math.floor((bbox[3]-item_bounds[3])/(bbox[3]-bbox[1])*height)-1)
    bottom=min(height,math.ceil((bbox[3]-item_bounds[1])/(bbox[3]-bbox[1])*height)+1)
    return left<right and top<bottom and not covered[top:bottom,left:right].all()

def ordered_items(items,bbox):
    selected={}
    for item in items:
        bounds=item['bbox'];gsd=item['properties'].get('gsd',0)
        if not isinstance(gsd,(int,float)) or not math.isfinite(gsd) or gsd<=0:continue
        if not (bounds[0]<bbox[2] and bounds[1]<bbox[3] and bounds[2]>bbox[0] and bounds[3]>bbox[1]):continue
        url=item['assets']['image']['href']
        if not url.startswith('https://naipeuwest.blob.core.windows.net/naip/') or urllib.parse.urlsplit(url).query:
            raise ValueError('Unexpected NAIP source URL')
        date=item['properties']['datetime'];dt.datetime.fromisoformat(date.replace('Z','+00:00'))
        if item['id'] in selected and selected[item['id']]!=item:raise ValueError('Conflicting catalog item')
        selected[item['id']]=item
    result=sorted(selected.values(),key=lambda i:i['id'])
    result.sort(key=lambda i:dt.datetime.fromisoformat(i['properties']['datetime'].replace('Z','+00:00')).timestamp(),reverse=True)
    result.sort(key=lambda i:i['properties']['gsd'])
    if not result:raise ValueError('No documented NAIP coverage')
    return result

def discover(bbox,cache):
    if len(bbox)!=4 or not all(math.isfinite(v) for v in bbox) or not -180<=bbox[0]<bbox[2]<=180 or not -85<=bbox[1]<bbox[3]<=85:
        raise ValueError('Invalid unwrapped bounds')
    path,_=cache.fetch(STAC+'/collections/naip',max_bytes=1024**2)
    collection=json.loads(path.read_bytes());links=[x for x in collection.get('links',[]) if x.get('rel')=='license']
    from naip_licence_v1 import public_domain
    if not public_domain(links,collection.get('license'))[0]:
        raise ValueError('NAIP public-domain source evidence is missing')
    url=STAC+'/search?'+urllib.parse.urlencode({'collections':'naip','bbox':','.join(map(str,bbox)),'limit':100})
    seen=set();items=[];pages=[]
    while url:
        if url in seen or len(seen)>=32 or not url.startswith(STAC+'/search?'):raise ValueError('Invalid or excessive catalog pagination')
        seen.add(url);path,meta=cache.fetch(url,max_bytes=8*1024**2);data=json.loads(path.read_bytes())
        if data.get('type')!='FeatureCollection':raise ValueError('Invalid STAC response')
        items.extend(data['features']);pages.append({'url':url,'sha256':meta['sha256']})
        if len(items)>3200:raise ValueError('NAIP catalog exceeds bounded window budget')
        following=[x for x in data.get('links',[]) if x.get('rel')=='next']
        if len(following)>1 or (following and following[0].get('method','GET')!='GET'):raise ValueError('Unsupported catalog pagination')
        url=following[0]['href'] if following else None
    return ordered_items(items,bbox),{'catalog_pages':pages,'license':'Public domain','license_url':'https://www.fsa.usda.gov/help/policies-and-links/',
        'license_evidence':links,'catalog_license_label':collection.get('license'),'attribution':'U. S. Department of Agriculture, Farm Service Agency'}

def download(bbox,size,cache):
    if not isinstance(size,int) or not 2<=size<=4096:raise ValueError('Context texture size must be 2..4096')
    candidates,license_info=discover(bbox,cache)
    request={'version':2,'items':[i['id'] for i in candidates],'bbox':bbox,'size':[size,size],'resampling':'native COG overview no coarser than output spacing, then bilinear','bands':[1,2,3]}
    key='truthtracks://naip-context/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    hit=cache.get(key)
    if hit:return hit
    pixels=np.zeros((3,size,size),dtype=np.uint8);covered=np.zeros((size,size),dtype=bool);sources=[]
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_TIMEOUT='60',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2):
            for item in candidates:
                if covered.all():break
                if not has_uncovered_pixels(item['bbox'],bbox,covered):continue
                print('NAIP context reading '+item['id']+'; coverage %.2f%%'%(covered.mean()*100),flush=True)
                url=item['assets']['image']['href']
                sign='https://planetarycomputer.microsoft.com/api/sas/v1/sign?'+urllib.parse.urlencode({'href':url})
                with urllib.request.urlopen(sign,timeout=30) as response:signed=json.load(response)['href']
                parsed=urllib.parse.urlsplit(signed)
                if parsed.scheme!='https' or parsed.netloc!='naipeuwest.blob.core.windows.net' or parsed.path!=urllib.parse.urlsplit(url).path:
                    raise ValueError('Unexpected signed source host')
                with ExitStack() as stack:
                    source=stack.enter_context(rasterio.open(signed))
                    if not source.crs or source.count<3 or source.dtypes[:3]!=('uint8','uint8','uint8') or source.colorinterp[:3]!=(ColorInterp.red,ColorInterp.green,ColorInterp.blue):
                        raise ValueError('Documented georeferenced uint8 RGB bands required')
                    native={'crs':str(source.crs),'pixel_size':list(source.res),'width':source.width,'height':source.height}
                    # A WarpedVRT may otherwise read full native-resolution
                    # blocks for a small horizon image. Select an existing COG
                    # overview explicitly, preserving the native source record.
                    metres=min((bbox[2]-bbox[0])*111320*math.cos(math.radians((bbox[1]+bbox[3])/2)),(bbox[3]-bbox[1])*110574)/size
                    factors=source.overviews(1);eligible=[(index,factor) for index,factor in enumerate(factors) if factor*max(source.res)<=metres]
                    overview_factor=1
                    if eligible:
                        level,overview_factor=eligible[-1]
                        source=stack.enter_context(rasterio.open(signed,overview_level=level))
                    with WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*bbox,size,size),width=size,height=size,resampling=Resampling.bilinear,add_alpha=True) as view:
                        crop=view.read([1,2,3],masked=True)
                        valid=(view.read(view.count)>0)&~np.any(np.ma.getmaskarray(crop),axis=0)
                        use=valid&~covered
                        if use.any():
                            pixels[:,use]=np.asarray(crop)[:,use];covered|=use
                            sources.append({'item_id':item['id'],'source_url':url,'acquisition_datetime':item['properties']['datetime'],
                                'native_gsd_m':item['properties']['gsd'],'source_raster':native,'display_overview_factor':overview_factor,'contributed_pixels':int(use.sum())})
            if not covered.all():raise ValueError('Incomplete NAIP window coverage')
    except Exception as error:
        raise RuntimeError('NAIP context window failed ('+type(error).__name__+'); no product published') from None
    buffer=io.BytesIO();Image.fromarray(np.moveaxis(pixels,0,2)).save(buffer,format='PNG');payload=buffer.getvalue()
    if len(payload)>48*1024**2:raise ValueError('Context image exceeds the runtime byte budget')
    metadata={'provider':'USDA NAIP via Microsoft Planetary Computer','sources':sources,**license_info,
        'crop':request,'selection':'Finest documented GSD, then newest acquisition per valid pixel; bounded display sampling, not native-resolution streaming',
        'response':{'width':size,'height':size,'extent':dict(zip(('xmin','ymin','xmax','ymax'),bbox))},
        'fetched_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'format':'PNG','source_range_reads':True}
    return cache.put(key,payload,metadata)
