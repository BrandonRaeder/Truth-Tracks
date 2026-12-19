"""Bounded global baseline rasters; regional source discovery is not exhaustive.

Copernicus DSM heights are EGM2008, not bare-earth or NAVD88. Sentinel-2 TCI
is display imagery, not calibrated surface albedo. No US raster downgrade.
"""
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import urllib.parse
from contextlib import nullcontext
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_dilation,distance_transform_edt
from prepare_scene import local_point

API='https://earth-search.aws.element84.com/v1'
DEM_LICENSE='https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf'
DEM_NOTICE='produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved'
DEM_LIABILITY='The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30'
DATUM='EGM2008 orthometric height (EPSG:3855)'

def conus(latitude,longitude):return 24<=latitude<=50 and -125<=longitude<=-66

def validate_bbox(bbox):
    if len(bbox)!=4 or not all(math.isfinite(v) for v in bbox):raise ValueError('Invalid geographic bounds')
    west,south,east,north=bbox
    if not -180<=west<east<=180 or not -85<=south<north<=85:raise ValueError('Require an unwrapped geographic rectangle within ±85 degrees latitude')
    if east-west>5 or north-south>1:raise ValueError('Global raster request exceeds bounded scene footprint')

def public_asset(href,kind):
    if kind=='dem' and href.startswith('s3://copernicus-dem-30m/'):
        href='https://copernicus-dem-30m.s3.amazonaws.com/'+href[len('s3://copernicus-dem-30m/'):]
    prefix='https://copernicus-dem-30m.s3.amazonaws.com/' if kind=='dem' else 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/'
    if not href.startswith(prefix) or not href.endswith('.tif') or '..' in href:raise ValueError('Unexpected global raster asset URL')
    return href

def search(collection,bbox,cache,year=None):
    validate_bbox(bbox)
    params={'collections':collection,'bbox':','.join(map(str,bbox)),'limit':100}
    if year is not None:
        if not 2019<=year<=dt.datetime.now(dt.timezone.utc).year:raise ValueError('Unsupported Sentinel-2 acquisition year')
        params['datetime']=f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z'
    url=API+'/search?'+urllib.parse.urlencode(params);items={};pages=[];visited=set()
    for _ in range(8):
        if url in visited or not url.startswith(API+'/search?'):raise ValueError('Unexpected/cyclic STAC pagination')
        visited.add(url);path,metadata=cache.fetch(url,max_bytes=16*1024**2);page=json.loads(path.read_bytes())
        if 'features' not in page:raise ValueError('STAC search returned no feature collection')
        pages.append({'url':url,'sha256':metadata['sha256']})
        for item in page['features']:
            if item.get('collection')!=collection:raise ValueError('Unexpected collection in STAC search')
            items[item['id']]=item
        links=[link for link in page.get('links',[]) if link.get('rel')=='next']
        if not links:return list(items.values()),pages
        if len(links)!=1 or links[0].get('method','GET')!='GET':raise ValueError('Unsupported STAC next-page request')
        url=links[0]['href']
    raise ValueError('Global catalog exceeds eight-page budget; narrow acquisition period or footprint')

def clear_pixels(classes,pixel_spacing_m,allow_ambiguous=False):
    # SCL 4 vegetation, 5 nonvegetated, 6 water, 11 snow/ice. Retain snow for
    # glaciers; reject cloud, cirrus, shadow, saturated, unclassified and nodata.
    clear=np.isin(classes,[2,4,5,6,7,11] if allow_ambiguous else [4,5,6,11])
    # Dilate known cloud/shadow/nodata hazards, not neighbouring ambiguous
    # urban pixels. Otherwise a clear pixel beside class 2/7 can be excluded
    # forever while also being ineligible for the explicitly ambiguous tier.
    hazard=~np.isin(classes,[2,4,5,6,7,11])
    radius=max(1,math.ceil(20/pixel_spacing_m))
    return clear&~binary_dilation(hazard,iterations=radius,border_value=0)

def asset_resolution(asset):
    if 'gsd' in asset:return float(asset['gsd'])
    # Older Earth Search items omit gsd on TCI, but describe its affine grid.
    affine=asset.get('proj:transform',[])
    if len(affine)>=6 and affine[1]==0 and affine[3]==0 and abs(affine[0])==abs(affine[4]):return abs(float(affine[0]))
    raise ValueError('No documented source pixel spacing')

def grid_dimensions(bbox,cap,spacing):
    validate_bbox(bbox)
    if not 2<=cap<=4096:raise ValueError('Raster dimension cap must be 2–4096')
    lat=(bbox[1]+bbox[3])/2;lon=(bbox[0]+bbox[2])/2
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    width=min(cap,max(2,math.ceil((ne[0]-sw[0])/spacing)))
    height=min(cap,max(2,math.ceil((ne[1]-sw[1])/spacing)))
    return width,height,[(ne[0]-sw[0])/width,(ne[1]-sw[1])/height]

# Concurrent read-ahead for read_asset (performance only: the same warp, the same values). Callers that know which
# windows they will read next (Sentinel-2 date scoring / mosaics) call prefetch_asset(); read_asset() then returns the
# finished result instead of reading serially. Budgeted reads (range_budget) are never prefetched.
_PREFETCH={}
_PREFETCH_POOL=None
GDAL_OPTIONS=dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60',GDAL_HTTP_MAX_RETRY='2',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2)

def _prefetch_key(asset,kind,bbox,width,height,bands,nearest):
    return (asset['href'],kind,tuple(bbox),width,height,tuple(bands),bool(nearest))

def prefetch_asset(asset,kind,bbox,width,height,bands,nearest=False):
    global _PREFETCH_POOL
    key=_prefetch_key(asset,kind,bbox,width,height,bands,nearest)
    if key in _PREFETCH:return
    if _PREFETCH_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _PREFETCH_POOL=ThreadPoolExecutor(int(os.environ.get('TT_READ_THREADS','16')))
    def work():
        with rasterio.Env(**GDAL_OPTIONS):   # rasterio environments are per thread
            return _read_asset(asset,kind,bbox,width,height,bands,nearest)
    _PREFETCH[key]=_PREFETCH_POOL.submit(work)

def read_asset(asset,kind,bbox,width,height,bands,nearest=False,range_budget=None):
    if range_budget is None:
        hit=_PREFETCH.get(_prefetch_key(asset,kind,bbox,width,height,bands,nearest))
        if hit is not None:
            pixels,info,url=hit.result()
            return pixels.copy(),dict(info),url
    return _read_asset(asset,kind,bbox,width,height,bands,nearest,range_budget)

def _read_asset(asset,kind,bbox,width,height,bands,nearest=False,range_budget=None):
    url=public_asset(asset['href'],kind)
    with (range_budget.open(url) if range_budget is not None else rasterio.open(url)) as source:
        if kind=='imagery' and (not source.crs.is_projected or not np.allclose(source.res,[20,20] if nearest else [10,10],rtol=0,atol=1e-6)):
            raise ValueError('Unexpected Sentinel-2 source grid')
        info={'crs':str(source.crs),'pixel_size':list(source.res),'dimensions':[source.width,source.height]}
        overview=None
        if range_budget is not None and kind=='imagery' and not nearest:
            lat=(bbox[1]+bbox[3])/2;lon=(bbox[0]+bbox[2])/2
            sw=local_point(bbox[1],bbox[0],lat,lon,digits=None);ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
            ratio=min((ne[0]-sw[0])/width,(ne[1]-sw[1])/height)/max(source.res)
            eligible=[(index,factor) for index,factor in enumerate(source.overviews(bands[0])) if factor<=ratio]
            if eligible:
                overview,factor=eligible[-1];info['sampled_overview_factor']=factor
        with (range_budget.open(url,overview_level=overview) if overview is not None else nullcontext(source)) as sampled:
            with WarpedVRT(sampled,crs='EPSG:4326',transform=from_bounds(*bbox,width,height),width=width,height=height,
                           resampling=Resampling.nearest if nearest else Resampling.bilinear,dtype='float32',nodata=float('nan')) as view:
                pixels=view.read(bands,masked=True).filled(np.nan)
    return pixels,info,url

def appearance_fill_plan(required,available,spacing,maximum_distance):
    """Strictly local appearance inference for tiny gaps in distant imagery."""
    holes=required&~available
    if not holes.any() or not available.any() or holes.sum()/required.sum()>.001:return None
    distance,nearest=distance_transform_edt(~available,sampling=(spacing[1],spacing[0]),return_indices=True)
    if np.max(distance[holes])>maximum_distance:return None
    return holes,nearest,distance

def download_global(kind,bbox,size,cache,year=None,required_mask=None,range_budget=None,refinement_range_bytes=None,appearance_fill_distance_m=None):
    if kind not in ('dem','imagery'):raise ValueError('Unknown global raster kind')
    year=year or dt.datetime.now(dt.timezone.utc).year-1
    collection='cop-dem-glo-30' if kind=='dem' else 'sentinel-2-l2a'
    width,height,spacing=grid_dimensions(bbox,size,30 if kind=='dem' else 10)
    request={'version':7 if kind=='imagery' else 5,'kind':kind,'bbox':bbox,'size':[width,height],'year':year if kind=='imagery' else None}
    if range_budget is not None:request['range_protocol']='etag_64k_v1'
    if refinement_range_bytes is not None:
        if required_mask is None or range_budget is None or not 2*1024**2<=refinement_range_bytes<=32*1024**2:raise ValueError('Masked refinement allowance requires a bounded imagery request')
        request['clear_refinement_range_bytes']=refinement_range_bytes
    if appearance_fill_distance_m is not None:
        if required_mask is None or refinement_range_bytes is None or not 0<appearance_fill_distance_m<=250:raise ValueError('Local appearance fill is restricted to masked, bounded distant imagery')
        request['appearance_fill_distance_m']=appearance_fill_distance_m
    if required_mask is not None:
        required_mask=np.asarray(required_mask)
        if kind!='imagery' or required_mask.dtype!=bool or required_mask.shape!=(height,width) or not required_mask.any():
            raise ValueError('Imagery required mask must be a nonempty boolean output-grid field')
        request['required_mask_sha256']=hashlib.sha256(required_mask.tobytes()).hexdigest()
    key='truthtracks://global-raster/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    hit=cache.get(key)
    if hit:
        for field in ('quality_mask','scene_classification'):
            quality=hit[1].get(field)
            if quality:
                path=Path(__file__).resolve().parents[1]/quality['file']
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=quality['sha256']:
                    raise ValueError('Cached imagery classification/quality mask is missing or changed; invalidate this crop before rebuilding')
        return hit
    items,pages=search(collection,bbox,cache,year if kind=='imagery' else None)
    if not items:raise ValueError(f'No {collection} source coverage for requested footprint')
    if kind=='imagery':
        # Whole-tile cloud cover ranks attempts only. Actual acceptance uses the
        # local SCL mask and requires full coverage, including multi-tile edges.
        items.sort(key=lambda item:item['properties']['datetime'],reverse=True)
        items.sort(key=lambda item:float(item['properties'].get('eo:cloud_cover',100)))
    else:items.sort(key=lambda item:item['id'])
    pixels=np.full((1 if kind=='dem' else 3,height,width),np.nan,dtype=np.float32)
    covered=np.zeros((height,width),bool);sources=[];attempts=[]
    if required_mask is not None:
        covered=~required_mask.copy();pixels[:,covered]=0
    uncertain=np.full_like(pixels,np.nan);uncertain_source=np.full((height,width),-1,dtype=np.int16);source_records=[]
    classification=np.zeros((height,width),dtype=np.uint8);uncertain_classification=np.zeros_like(classification)
    searched_years=[year] if kind=='imagery' else []
    range_start=range_budget.used if range_budget is not None else 0
    refinement_stopped=False
    def load_asset(*args,**kwargs):
        if range_budget is not None:kwargs['range_budget']=range_budget
        return read_asset(*args,**kwargs)
    def candidates():
        nonlocal refinement_stopped
        seen=set();index=0;current=items
        for offset in range(3 if kind=='imagery' else 1):
            if offset:
                if year-offset<2019 or covered.all() or index>=256:return
                # Older observations fill actual coverage gaps only. Never
                # synthesize a colour to satisfy the geographic crop boundary.
                if (covered|(uncertain_source>=0)).all():return
                current,more_pages=search(collection,bbox,cache,year-offset);pages.extend(more_pages);searched_years.append(year-offset)
                current.sort(key=lambda item:item['properties']['datetime'],reverse=True)
                current.sort(key=lambda item:float(item['properties'].get('eo:cloud_cover',100)))
                items.extend(current)
            for item in current[:128]:
                if covered.all() or index>=256:return
                if refinement_range_bytes is not None and range_budget.used-range_start>=refinement_range_bytes:
                    available=covered|(uncertain_source>=0)
                    can_fill=appearance_fill_distance_m is not None and appearance_fill_plan(required_mask,available&required_mask,spacing,appearance_fill_distance_m) is not None
                    if available.all() or can_fill:refinement_stopped=True;return
                if item['id'] in seen:continue
                seen.add(item['id']);yield index,item;index+=1
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60',GDAL_HTTP_MAX_RETRY='2',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2):
        for source_index,item in candidates():
            if covered.all():break
            assets=item['assets']
            if kind=='imagery':
                if asset_resolution(assets['visual'])!=10 or asset_resolution(assets['scl'])!=20:raise ValueError('Unexpected Sentinel-2 source resolution')
                scl,_,scl_url=load_asset(assets['scl'],'imagery',bbox,width,height,[1],nearest=True)
                clear=clear_pixels(scl[0],min(spacing))
                ambiguous=clear_pixels(scl[0],min(spacing),allow_ambiguous=True)&np.isin(scl[0],[2,7])
                if not ((clear|(ambiguous&(uncertain_source<0)))&~covered).any():
                    attempts.append({'id':item['id'],'accepted_pixels':0,'reason':'No additional locally clear SCL pixels'});continue
                tile,native,url=load_asset(assets['visual'],'imagery',bbox,width,height,[1,2,3])
                valid=clear&np.isfinite(tile).all(axis=0)&(tile>=0).all(axis=0)&(tile<=255).all(axis=0)
                fallback=ambiguous&~covered&(uncertain_source<0)&np.isfinite(tile).all(axis=0)
                uncertain[:,fallback]=tile[:,fallback];uncertain_source[fallback]=source_index
                uncertain_classification[fallback]=scl[0,fallback].astype(np.uint8)
            else:
                tile,native,url=load_asset(assets['data'],'dem',bbox,width,height,[1])
                valid=np.isfinite(tile[0])&(tile[0]>-500)&(tile[0]<9000)
            use=valid&~covered;pixels[:,use]=tile[:,use];covered|=use
            if kind=='imagery':classification[use]=scl[0,use].astype(np.uint8)
            attempts.append({'id':item['id'],'accepted_pixels':int(use.sum())})
            source={'id':item['id'],'url':url,'raster':native,'contributed_pixels':int(use.sum()),'catalog_datetime':item['properties']['datetime']}
            if kind=='imagery':source.update(acquisition_datetime=item['properties']['datetime'],scl_url=scl_url,whole_tile_cloud_percent=item['properties'].get('eo:cloud_cover'))
            else:source['date_note']='Catalog release date, not local survey date; TanDEM-X acquisition generally 2011–2015 with older infill'
            source_records.append((source_index,source))
            if range_budget is not None:
                print(f'Imagery window {source_index}: added={int(use.sum())}, unsupported={int((~covered).sum())}, ambiguous={int(((uncertain_source>=0)&~covered).sum())}, range_bytes={range_budget.used}',flush=True)
    fallback=~covered&(uncertain_source>=0) if kind=='imagery' else np.zeros_like(covered)
    required_count=int(required_mask.sum()) if required_mask is not None else covered.size
    if fallback.sum()/required_count>.2:raise ValueError('More than 20% of imagery requires dark/unclassified SCL pixels; choose a better acquisition period')
    pixels[:,fallback]=uncertain[:,fallback];covered|=fallback
    classification[fallback]=uncertain_classification[fallback]
    inferred=np.zeros_like(covered);maximum_inferred_distance=0
    if appearance_fill_distance_m is not None and not covered.all():
        plan=appearance_fill_plan(required_mask,covered&required_mask,spacing,appearance_fill_distance_m)
        if plan is not None:
            inferred,nearest,distance=plan
            pixels[:,inferred]=pixels[:,nearest[0,inferred],nearest[1,inferred]]
            maximum_inferred_distance=float(distance[inferred].max());covered|=inferred
    for index,source in source_records:
        extra=int(np.sum(fallback&(uncertain_source==index)))
        source['ambiguous_scl_pixels']=extra;source['contributed_pixels']+=extra
        if source['contributed_pixels']:sources.append(source)
    if not covered.all():raise ValueError(f'{kind} has {int((~covered).sum())}/{covered.size} unsupported pixels after {len(attempts)} bounded attempts; no fabricated fill published')
    output=io.BytesIO()
    if kind=='dem':Image.fromarray(pixels[0]).save(output,format='TIFF')
    else:Image.fromarray(np.moveaxis(np.rint(pixels).astype(np.uint8),0,2)).save(output,format='PNG')
    metadata={'provider':'Copernicus GLO-30 via Earth Search/AWS' if kind=='dem' else 'Copernicus Sentinel-2 L2A TCI via Earth Search/AWS',
              'source_profile':'global_baseline','sources':sources,'catalog_pages':pages,'candidate_count':len(items),'attempts':attempts,
              'response':{'extent':dict(zip(('xmin','ymin','xmax','ymax'),bbox)),'width':width,'height':height},
              'native_resolution_m':30 if kind=='dem' else 10,'output_spacing_m':spacing,'acquisition_year':year if kind=='imagery' else None,
              'fetched_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'regional_source_discovery_complete':False,
              'limitations':['Global baseline only; higher-resolution national/local open providers remain to be discovered and ranked.']}
    if kind=='dem':metadata.update(vertical_datum=DATUM,elevation_type='DSM including vegetation and structures; not bare earth',
        license='Copernicus WorldDEM-30 free-use license',license_url=DEM_LICENSE,attribution=DEM_NOTICE,liability_notice=DEM_LIABILITY,
        redistribution_notice='Subsequent users must retain the source, liability and non-endorsement obligations of the linked license.')
    else:
        quality=np.where(fallback,128,255).astype(np.uint8)
        quality[inferred]=64
        if required_mask is not None:quality[~required_mask]=0
        quality_bytes=io.BytesIO();Image.fromarray(quality).save(quality_bytes,format='PNG')
        quality_payload=quality_bytes.getvalue();quality_hash=hashlib.sha256(quality_payload).hexdigest()
        root=Path(__file__).resolve().parents[1];quality_path=root/'data/rasters'/('sentinel_quality_'+quality_hash[:16]+'.png');quality_path.parent.mkdir(parents=True,exist_ok=True);quality_path.write_bytes(quality_payload)
        classes_bytes=io.BytesIO();Image.fromarray(classification).save(classes_bytes,format='PNG');classes_payload=classes_bytes.getvalue();classes_hash=hashlib.sha256(classes_payload).hexdigest()
        classes_path=root/'data/rasters'/('sentinel_classes_'+classes_hash[:16]+'.png');classes_path.write_bytes(classes_payload)
        metadata.update(license='Copernicus Sentinel free, full and open use',license_url='https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice',
                        attribution='Contains modified Copernicus Sentinel data ('+', '.join(map(str,searched_years))+')',searched_acquisition_years=searched_years,selection='Rank annual catalogs by tile cloud percentage, then newest date. Prefer the requested year; if coverage has gaps beyond accepted ambiguous pixels, search up to two earlier years. At most 128 windows per year and 256 total. Retain real dark/unclassified pixels only where no clear observation exists. Reject known cloud/shadow/nodata and >20% ambiguous coverage.',
                        quality_mask={'file':quality_path.relative_to(root).as_posix(),'sha256':quality_hash,'clear_value':255,'dark_or_unclassified_value':128,'ambiguous_pixels':int(fallback.sum()),'pixels':covered.size},
                        scene_classification={'file':classes_path.relative_to(root).as_posix(),'sha256':classes_hash,'width':width,'height':height,'native_resolution_m':20,'snow_ice_value':11,'snow_ice_pixels':int(np.sum(classification==11)),'method':'Nearest SCL labels selected from exactly the same source contribution as each composite RGB pixel, including ambiguous fallback. Output grid does not improve the 20 m SCL source resolution.'},
                        limitations=metadata['limitations']+['TCI is display RGB, not calibrated albedo; shadows, haze and imperfect SCL cloud labels remain possible.','Quality-mask value 128 denotes SCL dark/topographic-shadow or unclassified source pixels, not confirmed cloud-free observations.','Pixels may come from different acquisition dates/seasons. A complete crop is not proof of contemporaneous imagery.'])
        if required_mask is not None:
            metadata.update(required_mask_sha256=request['required_mask_sha256'],required_pixels=required_count,
                excluded_pixels=int((~required_mask).sum()),excluded_rgb=[0,0,0],excluded_quality_value=0,
                coverage_scope='Only the supplied output-grid mask requires source imagery. Excluded black pixels carry no imagery claim and must remain outside visible land geometry.')
        if refinement_range_bytes is not None:
            metadata.update(clear_refinement_range_bytes=refinement_range_bytes,clear_refinement_stopped=refinement_stopped,
                refinement_policy='After the range allowance, stop searching only once every required pixel has a real clear or explicitly ambiguous source observation. The existing 20% ambiguity rejection still applies.')
        if appearance_fill_distance_m is not None:
            metadata.update(inferred_appearance_pixels=int(inferred.sum()),inferred_quality_value=64,maximum_inferred_distance_m=maximum_inferred_distance,
                appearance_inference='At most 0.1% of required distant pixels may copy the nearest observed land RGB within the declared distance. These are appearance priors, not satellite observations; SCL remains unavailable (0).',
                refinement_policy=metadata['refinement_policy']+' Explicitly enabled local appearance inference may cover tiny remaining gaps; quality value 64 identifies them.')
    return cache.put(key,output.getvalue(),metadata)
