"""Geographic discovery and bounded RGB windows from screened regional sources.

DRAPP is selected by its tile index, never a scene name. Native pixel spacing
and output sampling are separate: the current renderer has a bounded texture
size, so larger scenes still need tiled native-resolution streaming.
"""
import datetime as dt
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
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds as window_from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box
from shapely.ops import unary_union
from download_cache import DownloadCache
from prepare_scene import local_point

ROOT = Path(__file__).resolve().parents[1]
INDEX = 'https://gis.drcog.org/server/rest/services/RDC/tiff_2022_index/MapServer/0'
LICENSE_URL = 'https://data.drcog.org/about#terms'
MAX_SOURCE_BYTES = 2 * 1024**3


def source_url(url):
    if not re.fullmatch(r'https://drapparchive\.s3\.amazonaws\.com/2022/[A-Za-z0-9_-]+\.tif', url):
        raise ValueError('Unexpected DRAPP source URL')
    return url


def discover(bbox, cache):
    if len(bbox) != 4 or not all(math.isfinite(x) for x in bbox): raise ValueError('Invalid imagery bounds')
    if not -180 <= bbox[0] < bbox[2] <= 180 or not -85 <= bbox[1] < bbox[3] <= 85: raise ValueError('Unwrapped geographic bounds required')
    params = {'f':'json', 'geometry':','.join(map(str,bbox)), 'geometryType':'esriGeometryEnvelope',
              'inSR':4326, 'spatialRel':'esriSpatialRelIntersects', 'where':'1=1',
              'outFields':'OBJECTID,project,tile,resolution,photo_date,tif_link', 'returnGeometry':'false',
              'resultRecordCount':100}
    url = INDEX+'/query?'+urllib.parse.urlencode(params)
    path, meta = cache.fetch(url, max_bytes=2*1024**2); response = json.loads(path.read_bytes())
    if 'error' in response: raise ValueError('DRAPP index returned an error')
    if response.get('exceededTransferLimit'): raise ValueError('DRAPP index is truncated')
    items = [feature['attributes'] for feature in response.get('features',[])]
    if len(items) > 16: raise ValueError('Regional scene intersects more than sixteen source tiles')
    for item in items: source_url(item['tif_link'])
    return {'provider':'DRCOG DRAPP 2022', 'index_url':url, 'index_sha256':meta['sha256'],
            'items':items, 'license':'CC BY 3.0', 'license_url':LICENSE_URL,
            'license_note':'Catalog declares CC BY 3.0; its attribution hyperlink points to a 4.0 deed. Retain the declared 3.0 terms.',
            'attribution':'Denver Regional Aerial Photography Project (DRAPP) 2022. DRCOG Regional Data Catalog. Modified crop/reprojection.'}


def inspect_grid(source, bbox):
    if not source.crs or not source.crs.is_projected: raise ValueError('Regional imagery requires a documented projected grid')
    factor = source.crs.linear_units_factor[1]
    spacing = [v*factor for v in source.res]
    if not all(.05 <= v <= 1 for v in spacing) or abs(spacing[0]-spacing[1]) > 1e-7:
        raise ValueError('Unexpected DRAPP native pixel spacing')
    if source.count < 3 or source.colorinterp[:3] != (ColorInterp.red,ColorInterp.green,ColorInterp.blue):
        raise ValueError('Documented RGB bands required')
    if source.dtypes[:3] != ('uint8','uint8','uint8'): raise ValueError('Unexpected RGB storage')
    bounds = transform_bounds('EPSG:4326', source.crs, *bbox, densify_pts=21)
    window = window_from_bounds(*bounds, transform=source.transform)
    left = max(0, math.floor(window.col_off)-2); top = max(0, math.floor(window.row_off)-2)
    right = min(source.width, math.ceil(window.col_off+window.width)+2)
    bottom = min(source.height, math.ceil(window.row_off+window.height)+2)
    block_h, block_w = source.block_shapes[0]
    columns = max(0, math.ceil(right/block_w)-math.floor(left/block_w))
    rows = max(0, math.ceil(bottom/block_h)-math.floor(top/block_h))
    # Conservative decompressed block estimate, all source bands. Actual HTTP
    # transfer can differ due to headers, overview selection, cache and retries.
    estimate = columns*rows*block_h*block_w*source.count
    return {'crs':str(source.crs), 'native_pixel_size':list(source.res), 'metres_per_unit':factor,
            'native_gsd_m':spacing[0], 'dimensions':[source.width,source.height],
            'block_shape':list(source.block_shapes[0]), 'band_count':source.count,
            'estimated_source_block_bytes':estimate,
            'geographic_bounds':list(transform_bounds(source.crs,'EPSG:4326',*source.bounds,densify_pts=21))}


def output_grid(bbox, native_gsd, max_size):
    if not 256 <= max_size <= 8192: raise ValueError('Runtime imagery cap must be 256–8192')
    lat=(bbox[1]+bbox[3])/2; lon=(bbox[0]+bbox[2])/2
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None); ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    native=[math.ceil((ne[i]-sw[i])/native_gsd) for i in range(2)]
    factor=max(1,max(native)/max_size)
    size=[max(2,math.ceil(v/factor)) for v in native]
    return size, [(ne[i]-sw[i])/size[i] for i in range(2)], factor>1


def catalog_covers(bounds, bbox):
    # Independently rounded source-tile coordinates can leave sub-millimetre
    # corner slivers after reprojection. This is only the catalog prefilter;
    # warped alpha still has to cover every output pixel without any padding.
    return unary_union([box(*value) for value in bounds]).buffer(1e-9).covers(box(*bbox))


def fill_from_reference(pixels, covered, reference, bbox):
    """Sample actual coarser RGB only in small source gaps; preserve provenance."""
    if reference is None or (~covered).mean() > .001: return None
    meta=reference['metadata']; crop=meta['crop']
    if meta.get('provider')!='USDA NAIP via Microsoft Planetary Computer' or not np.allclose(crop['bbox'],bbox,rtol=0,atol=1e-10):
        raise ValueError('Gap reference must be matching-footprint NAIP imagery')
    path=Path(reference['path']); payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=meta['sha256']: raise ValueError('Gap reference imagery hash mismatch')
    with Image.open(io.BytesIO(payload)) as image: rgb=np.asarray(image.convert('RGB'))
    rh,rw=rgb.shape[:2]
    if crop['size']!=[rw,rh]: raise ValueError('Gap reference grid mismatch')
    y,x=np.nonzero(~covered); height,width=covered.shape
    u=np.clip((x+.5)*rw/width-.5,0,rw-1);v=np.clip((y+.5)*rh/height-.5,0,rh-1)
    ix=np.minimum(u.astype(int),rw-2);iy=np.minimum(v.astype(int),rh-2);fx=(u-ix)[:,None];fy=(v-iy)[:,None]
    values=(rgb[iy,ix]*(1-fx)+rgb[iy,ix+1]*fx)*(1-fy)+(rgb[iy+1,ix]*(1-fx)+rgb[iy+1,ix+1]*fx)*fy
    pixels[y,x]=np.rint(values).astype(np.uint8);covered[y,x]=True
    return {'provider':meta['provider'],'sha256':meta['sha256'],'file':path.relative_to(ROOT).as_posix(),
            'contributed_pixels':len(x),'native_gsd_m':meta['output_spacing_target_m'],
            'source':meta,'reason':'Real lower-resolution observation at regional tile gaps; bilinear resampling, not generated texture.'}


GDAL_OPTIONS = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MAX_RETRY='2', CPL_VSIL_CURL_CACHE_SIZE=32*1024**2)
READ_THREADS = 12


def _read_windows(url, bbox, width, height, rows):
    """[(rgb HxWx3 uint8, valid HxW bool)] for the 256-row output windows starting at `rows`: contiguous groups of
    windows are read by a thread pool, each group through its own dataset (opened, read and closed in one thread)."""
    from concurrent.futures import ThreadPoolExecutor
    n = min(READ_THREADS, max(1, len(rows))); size = -(-len(rows) // n)
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]

    def read_group(group):
        out = []
        with rasterio.Env(**GDAL_OPTIONS), rasterio.open(url) as source, \
                WarpedVRT(source, crs='EPSG:4326', transform=from_bounds(*bbox, width, height), width=width, height=height,
                          resampling=Resampling.bilinear, add_alpha=True) as v:
            for row in group:
                window = Window(0, row, width, min(height, row + 256) - row)
                values = v.read([1, 2, 3], window=window, masked=True)
                valid = (v.read(v.count, window=window) > 0) & ~np.any(np.ma.getmaskarray(values), axis=0)
                out.append((np.moveaxis(np.asarray(values), 0, 2), valid))
        return out
    with _sparse_source(url, bbox), ThreadPoolExecutor(len(groups)) as pool:
        return [x for part in pool.map(read_group, groups) for x in part]


SPARSE_MARGIN_PX = 64  # source pixels beyond the warp's source window (bilinear needs 1; approximate transformer < 1)


def _sparse_source(url, bbox):
    """When raster reads go through tools/range_cache_v1.py (perf shim): fetch only the source columns / rows the warp of
    `bbox` can sample (its projected bounds, densified, + SPARSE_MARGIN_PX) of an uncompressed striped tile. The pixels
    GDAL samples are the same bytes, so the mosaic is identical; unsampled bytes are never downloaded."""
    import contextlib
    if not getattr(rasterio.open, '_tt_range_cache', False) or not str(url).startswith('https://'):
        return contextlib.nullcontext()
    import range_cache_v1
    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(url) as source:
        window = window_from_bounds(*transform_bounds('EPSG:4326', source.crs, *bbox, densify_pts=21), transform=source.transform)
    cols = (math.floor(window.col_off) - SPARSE_MARGIN_PX, math.ceil(window.col_off + window.width) + SPARSE_MARGIN_PX)
    rows = (math.floor(window.row_off) - SPARSE_MARGIN_PX, math.ceil(window.row_off + window.height) + SPARSE_MARGIN_PX)
    return range_cache_v1.sparse_interest(url, cols, rows)


def mosaic(bbox, catalog, cache, max_size=8192, better_than_m=math.inf, fallback=None):
    if catalog.get('license') != 'CC BY 3.0' or catalog.get('license_url') != LICENSE_URL:
        raise ValueError('Screened regional license evidence missing')
    if not catalog['items']: return None
    candidates=[]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='60',GDAL_HTTP_MAX_RETRY='2',CPL_VSIL_CURL_CACHE_SIZE=32*1024**2):
        for item in catalog['items']:
            with rasterio.open(source_url(item['tif_link'])) as source:
                native=inspect_grid(source,bbox)
            if native['native_gsd_m'] < better_than_m: candidates.append((item,native))
        if not candidates: return None
        # Geographic tile bounding boxes are only an early coverage screen;
        # the warped alpha test below is authoritative at every output pixel.
        if not catalog_covers([native['geographic_bounds'] for _,native in candidates],bbox): return None
        estimated=sum(native['estimated_source_block_bytes'] for _,native in candidates)
        if estimated > MAX_SOURCE_BYTES: raise ValueError('Regional source windows exceed the 2 GiB block-read budget; reduce scene radius')
        candidates.sort(key=lambda pair:(pair[1]['native_gsd_m'],pair[0]['tile']))
        gsd=candidates[0][1]['native_gsd_m']; size,spacing,capped=output_grid(bbox,gsd,max_size)
        width,height=size
        request={'version':1,'bbox':bbox,'size':size,'items':[item['tif_link'] for item,_ in candidates],
                 'resampling':'bilinear','bands':[1,2,3]}
        key='truthtracks://drapp-rgb/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
        hit=cache.get(key)
        if hit:
            used=hit[1].get('gap_reference')
            if not used or (fallback and used['sha256']==fallback['metadata']['sha256']):
                quality=hit[1].get('quality_mask')
                if quality and hashlib.sha256((ROOT/quality['file']).read_bytes()).hexdigest()!=quality['sha256']:
                    raise ValueError('Regional quality mask changed')
                return hit
        pixels=np.zeros((height,width,3),dtype=np.uint8); covered=np.zeros((height,width),bool); sources=[]
        for item,native in candidates:
            if covered.all(): break
            count=0
            print(json.dumps({'stage':'regional imagery','tile':item['tile'],'estimated_source_block_bytes':native['estimated_source_block_bytes']}),flush=True)
            # The 256-row windows of one tile are independent warps of the same source: read them concurrently (one
            # dataset handle per thread; GDAL releases the GIL during HTTP range reads and warping). Tiles stay in
            # priority order and each window is composited exactly as before, so the mosaic is byte-identical.
            rows=[r for r in range(0,height,256) if not covered[r:min(height,r+256)].all()]
            for row,(values,valid) in zip(rows,_read_windows(item['tif_link'],bbox,width,height,rows)):
                end=min(height,row+256); old=covered[row:end]
                use=valid&~old
                pixels[row:end][use]=values[use]
                covered[row:end]|=use; count+=int(use.sum())
            if count:
                sources.append({'item_id':item['tile'],'source_url':item['tif_link'],'native_gsd_m':native['native_gsd_m'],
                                'source_raster':native,'contributed_pixels':count,'acquisition_year':2022,
                                'acquisition_date':item.get('photo_date') or None,
                                'date_note':'Index project year; empty per-tile flight date is not replaced with TIFF software timestamp.'})
        regional_coverage=covered.copy();gap_reference=None
        if not covered.all(): gap_reference=fill_from_reference(pixels,covered,fallback,bbox)
        if not covered.all():
            rows,columns=np.nonzero(~covered)
            diagnostics={'bbox':bbox,'size':size,'missing_pixels':len(rows),'sources':sources,
                         'sample_missing_lon_lat':[[bbox[0]+(x+.5)/width*(bbox[2]-bbox[0]),bbox[3]-(y+.5)/height*(bbox[3]-bbox[1])] for y,x in zip(rows[:32],columns[:32])]}
            error=ValueError(f'Regional imagery leaves {len(rows)} unsupported pixels; no fabricated fill or partial scene publication')
            error.coverage_diagnostics=diagnostics;raise error
    buffer=io.BytesIO(); Image.fromarray(pixels).save(buffer,format='PNG'); payload=buffer.getvalue()
    metadata={k:v for k,v in catalog.items() if k!='items'}
    metadata.update(sources=sources,crop=request,native_resolution_m=gsd,output_spacing_m=spacing,
                    runtime_resolution_capped=capped,maximum_dimension=max_size,estimated_source_block_bytes=estimated,
                    fetched_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    selection='Finest header-verified native spacing among screened 2022 regional tiles, before NAIP fallback. Full warped RGB coverage required.',
                    limitations=['This is orthorectified display imagery, not calibrated albedo or current scene geometry.',
                                 'Flight year may differ from the terrain, buildings and vegetation data.',
                                 'Source read estimate excludes HTTP headers/retries; only needed source blocks are requested.',
                                 'Larger scenes are sampled to the explicit runtime texture cap; tiled native-resolution streaming remains pending.',
                                 'The fourth source band is retained at the provider but is not interpreted by this RGB-only adapter.'])
    if gap_reference:
        mask=io.BytesIO();Image.fromarray(np.where(regional_coverage,255,128).astype(np.uint8)).save(mask,format='PNG')
        mask_payload=mask.getvalue();sha=hashlib.sha256(mask_payload).hexdigest()
        path=ROOT/'data/rasters'/('regional_quality_'+sha[:16]+'.png');path.write_bytes(mask_payload)
        metadata.update(gap_reference=gap_reference,quality_mask={'file':path.relative_to(ROOT).as_posix(),'sha256':sha,
                          'regional_value':255,'coarser_reference_value':128,'coarser_pixels':gap_reference['contributed_pixels']})
        metadata['limitations'].append('Quality mask 128 identifies actual coarser NAIP samples at tiny source gaps; these are not native regional pixels.')
    return cache.put(key,payload,metadata)


def prepare(path, catalog, cache_gib=2, max_size=8192):
    scene=json.loads(path.read_text()); terrain=scene['terrain']; extent=terrain['dem_source']['response']['extent']
    bbox=[extent[k] for k in ['xmin','ymin','xmax','ymax']]
    baseline=catalog['providers'].get('planetary_naip',{}).get('items',[])
    best=min((i['properties']['gsd'] for i in baseline if i['properties'].get('gsd',0)>0),default=math.inf)
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        regional=discover(bbox,cache)
        baseline_meta=terrain.get('imagery_source',{})
        fallback={'path':ROOT/terrain['imagery_file'],'metadata':baseline_meta} if baseline_meta.get('provider')=='USDA NAIP via Microsoft Planetary Computer' else None
        result=mosaic(bbox,regional,cache,max_size,best,fallback)
        if result is None: return {'selected':False,'reason':'No complete finer screened regional coverage','catalog':regional}
        file,metadata=result; payload=file.read_bytes()
    except ValueError as error:
        if hasattr(error,'coverage_diagnostics'):
            (ROOT/'reports/regional_coverage_failure.json').write_text(json.dumps(error.coverage_diagnostics,indent=2))
        raise
    finally: cache.close()
    output=ROOT/'data/rasters'/('drapp_'+metadata['sha256'][:16]+'.png'); output.write_bytes(payload)
    evidence=scene.get('vegetation_evidence',{})
    if evidence.get('status')=='ready' and evidence['source']['rgb_sha256']!=metadata['sha256']:
        # Keep the independently acquired matching NAIP red/NIR observation.
        # It must not be relabeled as a spectral band of the new DRAPP image.
        if evidence['source']['rgb_sha256']==terrain['imagery_source']['sha256']:
            evidence['reference_imagery']={'file':terrain['imagery_file'],'sha256':terrain['imagery_source']['sha256'],
                                           'extent_m':evidence['extent_m'],'latitude':scene['origin']['latitude'],
                                           'longitude':scene['origin']['longitude'],
                                           'interpretation':'Independent NAIP vegetation observation; dates and pixel grid differ from the selected regional display imagery.'}
        elif not evidence.get('reference_imagery'):
            raise ValueError('Existing vegetation observation has no retained matching RGB reference')
    lat=scene['origin']['latitude']; lon=scene['origin']['longitude']
    sw=local_point(bbox[1],bbox[0],lat,lon,digits=None); ne=local_point(bbox[3],bbox[2],lat,lon,digits=None)
    terrain.update(imagery_file=output.relative_to(ROOT).as_posix(),imagery_source=metadata,
                   imagery_extent_m=dict(zip(['west_m','south_m','east_m','north_m'],[*sw[:2],*ne[:2]])),
                   imagery_resolution_m=metadata['output_spacing_m'],
                   resolution_status='Screened regional imagery at documented native GSD; output spacing and runtime texture cap recorded separately. Regional discovery is not exhaustive.')
    temporary=path.with_suffix('.regional.tmp'); temporary.write_text(json.dumps(scene,separators=(',',':'))); temporary.replace(path)
    return {'selected':True,'source':'DRCOG DRAPP 2022','native_gsd_m':metadata['native_resolution_m'],
            'output_spacing_m':metadata['output_spacing_m'],'pixels':metadata['crop']['size'],'runtime_resolution_capped':metadata['runtime_resolution_capped'],'saved_bytes':len(payload)}
