"""Bounded swisstopo COG mosaics, retaining LN02 and actual source provenance.

Delivered pixel spacing is not acquisition resolution or vertical accuracy.
Only Swiss rasters share the Swiss profile; no implicit global-datum mixing.
"""
import datetime as dt
from contextlib import ExitStack
import hashlib
import io
import json
import math
from pathlib import Path
import re
import urllib.parse
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling, ColorInterp
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from shapely.geometry import box, shape
from shapely.ops import unary_union
from global_rasters import validate_bbox
from prepare_scene import local_point

API='https://data.geo.admin.ch/api/stac/v1'
COLLECTIONS={'dem':'ch.swisstopo.swissalti3d','imagery':'ch.swisstopo.swissimage-dop10'}
DATUM='Swiss LN02 height (EPSG:5728)'
LICENSE='https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices'

class CoverageUnavailable(ValueError):pass

def plausible(bbox):
    validate_bbox(bbox)
    return box(*bbox).intersects(box(5.9,45.7,10.6,47.9))

def discover(kind,bbox,cache):
    validate_bbox(bbox);collection=COLLECTIONS[kind]
    prefix=API+'/collections/'+collection+'/items'
    url=prefix+'?'+urllib.parse.urlencode({'bbox':','.join(map(str,bbox)),'limit':100})
    visited=set();items={};pages=[]
    for _ in range(80):
        if url in visited or not url.startswith(prefix+'?'):raise ValueError('Unexpected Swiss STAC pagination')
        visited.add(url);path,meta=cache.fetch(url,max_bytes=8*1024**2);page=json.loads(path.read_bytes())
        if 'features' not in page:raise ValueError('Swiss STAC did not return a feature collection')
        pages.append({'url':url,'sha256':meta['sha256']})
        for item in page['features']:
            if item.get('collection')!=collection:raise ValueError('Unexpected Swiss collection')
            items[item['id']]=item
        links=[x for x in page.get('links',[]) if x.get('rel')=='next']
        if not links:return list(items.values()),pages
        if len(links)!=1 or links[0].get('method','GET')!='GET':raise ValueError('Unsupported Swiss pagination')
        url=links[0]['href']
    raise ValueError('Swiss catalog exceeds bounded 8000-item request budget')

def candidates(kind,items,preferred_year=None):
    collection=COLLECTIONS[kind];result=[]
    for item in items:
        date=item.get('properties',{}).get('datetime')
        try:dt.datetime.fromisoformat(date.replace('Z','+00:00'))
        except (AttributeError,ValueError):raise ValueError('Swiss item has no valid catalog date')
        for name,asset in item.get('assets',{}).items():
            if not name.endswith('.tif'):continue
            resolution=asset.get('gsd')
            if not isinstance(resolution,(int,float)) or isinstance(resolution,bool) or not math.isfinite(resolution) or resolution<=0:
                raise ValueError('Swiss COG has no finite positive grid spacing')
            if asset.get('proj:epsg')!=2056:continue
            # Select the finest available delivered grid; coarse representations
            # do not win merely because their catalog year is newer.
            if kind=='dem' and not name.endswith('_2056_5728.tif'):continue
            href=asset['href'];prefix='https://data.geo.admin.ch/'+collection+'/'+item['id']+'/'
            if href!=prefix+name or not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or '..' in name:
                raise ValueError('Unexpected Swiss asset URL')
            if 'cloud-optimized' not in asset.get('type',''):raise ValueError('Swiss asset is not a documented COG')
            result.append({'item':item,'asset':asset,'date':date,'resolution':float(resolution)})
    result.sort(key=lambda x:(x['date'],x['item']['id']),reverse=True)
    if kind=='imagery' and preferred_year is not None:
        result.sort(key=lambda x:int(x['date'][:4])!=preferred_year)
    result.sort(key=lambda x:x['resolution'])
    return result

def coverage(kind,bbox,cache,preferred_year=None):
    items,pages=discover(kind,bbox,cache);selected=candidates(kind,items,preferred_year)
    if not selected:raise CoverageUnavailable('No eligible Swiss '+kind+' coverage')
    footprint=unary_union([shape(x['item']['geometry']) for x in selected])
    if not footprint.buffer(1e-8).covers(box(*bbox)):
        raise CoverageUnavailable('Requested footprint extends beyond cataloged Swiss '+kind+' coverage')
    return selected,pages

def dimensions(bbox,cap,spacing):
    if not 2<=cap<=8192:raise ValueError('Swiss raster cap must be 2..8192')
    lat=(bbox[1]+bbox[3])/2;lon=(bbox[0]+bbox[2])/2
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    w=min(cap,max(2,math.ceil((ne[0]-sw[0])/spacing)));h=min(cap,max(2,math.ceil((ne[1]-sw[1])/spacing)))
    return w,h,[(ne[0]-sw[0])/w,(ne[1]-sw[1])/h]

def download_swiss(kind,bbox,cap,cache,preferred_year=None):
    validate_bbox(bbox)
    request={'version':1,'kind':kind,'bbox':bbox,'cap':cap}
    if preferred_year is not None:
        if kind!='imagery' or not isinstance(preferred_year,int) or not 1900<=preferred_year<=2200:raise ValueError('Invalid preferred imagery product year')
        request['preferred_product_year']=preferred_year
    key='truthtracks://swiss-raster/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    hit=cache.get(key)
    if hit:return hit
    sources,pages=coverage(kind,bbox,cache,preferred_year)
    spacing=sources[0]['resolution'];w,h,output_spacing=dimensions(bbox,cap,spacing)
    bands=[1] if kind=='dem' else [1,2,3]
    pixels=np.full((len(bands),h,w),np.nan,dtype=np.float32);covered=np.zeros((h,w),bool)
    records=[];attempts=[];bounds=box(*bbox)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60',GDAL_HTTP_MAX_RETRY='2',
                      CPL_VSIL_CURL_CACHE_SIZE=32*1024**2,GDAL_CACHEMAX=128*1024**2):
        for candidate in sources:
            if covered.all():break
            item=candidate['item'];asset=candidate['asset']
            # Avoid opening old tiles whose entire geographic footprint is already
            # covered; use conservative destination-cell bounds for this check.
            extent=shape(item['geometry']).intersection(bounds).bounds
            if len(extent)!=4:continue
            x0=max(0,int(math.floor((extent[0]-bbox[0])/(bbox[2]-bbox[0])*w))-2)
            x1=min(w,int(math.ceil((extent[2]-bbox[0])/(bbox[2]-bbox[0])*w))+2)
            y0=max(0,int(math.floor((bbox[3]-extent[3])/(bbox[3]-bbox[1])*h))-2)
            y1=min(h,int(math.ceil((bbox[3]-extent[1])/(bbox[3]-bbox[1])*h))+2)
            if covered[y0:y1,x0:x1].all():continue
            print(json.dumps({'stage':'Swiss COG window','kind':kind,'item':item['id'],'output_window':[x1-x0,y1-y0],
                              'output_coverage_before':round(float(covered.mean()),5)}),flush=True)
            with rasterio.open(asset['href']) as source:
                if source.crs.to_epsg()!=2056 or not np.allclose(source.res,[candidate['resolution']]*2,rtol=0,atol=1e-8):
                    raise ValueError('Swiss COG grid disagrees with its catalog')
                if kind=='imagery' and (source.dtypes[:3]!=('uint8',)*3 or source.colorinterp[:3]!=(ColorInterp.red,ColorInterp.green,ColorInterp.blue)):
                    raise ValueError('Swiss imagery requires documented byte RGB bands')
                if kind=='dem' and (source.count!=1 or source.dtypes[0]!='float32'):raise ValueError('Swiss elevation must be float32 height data')
                info={'crs':str(source.crs),'pixel_size':list(source.res),'dimensions':[source.width,source.height],
                      'overviews':source.overviews(1),'nodata':source.nodata}
                factors=source.overviews(1)
                eligible=[(i,factor) for i,factor in enumerate(factors) if factor*candidate['resolution']<=min(output_spacing)*.99]
                # Read only the intersecting output window. GDAL uses COG ranges
                # and available overviews; never download whole-country archives.
                with ExitStack() as opened:
                    sampled=source;selected_level=None
                    for level,_ in sorted(eligible,key=lambda pair:pair[1],reverse=True):
                        reduced=opened.enter_context(rasterio.open(asset['href'],overview_level=level))
                        # GDAL overview factors are rounded for non-divisible
                        # image sizes. Verify the actual opened grid spacing.
                        if max(reduced.res)<=min(output_spacing)*.99:
                            sampled=reduced;selected_level=level;break
                    info['read_overview_level']=selected_level
                    info['read_overview_factor']=max(sampled.res)/candidate['resolution']
                    info['read_pixel_spacing_m']=max(sampled.res)
                    with WarpedVRT(sampled,crs='EPSG:4326',transform=from_bounds(*bbox,w,h),width=w,height=h,
                                   resampling=Resampling.bilinear,dtype='float32',nodata=float('nan')) as view:
                        tile=view.read(bands,window=rasterio.windows.Window(x0,y0,x1-x0,y1-y0),masked=True).filled(np.nan)
            valid=np.isfinite(tile).all(axis=0)
            valid &= (tile[0]>-500)&(tile[0]<9000) if kind=='dem' else (tile>=0).all(axis=0)&(tile<=255).all(axis=0)
            use=valid&~covered[y0:y1,x0:x1];pixels[:,y0:y1,x0:x1][:,use]=tile[:,use];covered[y0:y1,x0:x1]|=use
            count=int(use.sum());attempts.append({'id':item['id'],'contributed_pixels':count})
            if count:records.append({'id':item['id'],'url':asset['href'],'catalog_datetime':candidate['date'],
                                     'catalog_date_semantics':'Product year, not a verified exact local acquisition timestamp',
                                     'catalog_file_checksum':asset.get('file:checksum'),'raster':info,'contributed_pixels':count})
    if not covered.all():raise CoverageUnavailable(f'Swiss {kind} has {int((~covered).sum())} unsupported output pixels; no synthetic fill')
    payload=io.BytesIO()
    if kind=='dem':Image.fromarray(pixels[0]).save(payload,format='TIFF')
    else:Image.fromarray(np.moveaxis(np.rint(pixels).astype(np.uint8),0,2)).save(payload,format='PNG')
    meta={'provider':'swisstopo swissALTI3D' if kind=='dem' else 'swisstopo SWISSIMAGE',
          'source_profile':'swiss_open','sources':records,'catalog_pages':pages,'candidate_count':len(sources),'attempts':attempts,
          'response':{'extent':dict(zip(('xmin','ymin','xmax','ymax'),bbox)),'width':w,'height':h},
          'native_resolution_m':spacing,'output_spacing_m':output_spacing,'runtime_resolution_capped':max(output_spacing)>spacing*1.01,
          'license':'swisstopo OGD terms; attribution required','license_url':LICENSE,'attribution':'©swisstopo. Cropped and reprojected.',
          'fetched_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'regional_source_discovery_complete':False,
          'selection_policy':'Finest delivered grid first, then newest catalog product year; valid newer pixels win overlaps.',
          'limitations':['Delivered grid spacing is not acquisition resolution or accuracy; catalog year is not an exact survey timestamp.',
                         'Source mosaics may combine survey years. Photographic illumination is not calibrated albedo.']}
    if preferred_year is not None:
        meta['preferred_product_year']=preferred_year
        meta['selection_policy']='Finest delivered grid first; prefer the core imagery product year at equal resolution, otherwise newest available. No lower-resolution substitution to match dates.'
    if kind=='dem':meta.update(vertical_datum=DATUM,elevation_type='Bare-earth terrain model, including glacier surface; LN02 values preserved',
        accuracy_note='Provider documents oversampled 0.5 m cells where source density is lower; high-altitude stereo correlation can have 1–3 m accuracy.')
    else:meta['acquisition_resolution_note']='Provider documents 10 cm acquisitions in plains/main alpine valleys and 25 cm in the Alps; delivered 10 cm pixels may be oversampled.'
    return cache.put(key,payload.getvalue(),meta)
