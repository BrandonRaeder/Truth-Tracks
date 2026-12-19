"""Download bounded public USGS elevation/imagery tiles for any supported US scene.

No global imagery archive is downloaded. Each scene uses a 129² DEM and a 1024²
image by default. Exact requests, timestamps, attribution and hashes are retained.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request
from PIL import Image
from prepare_scene import local_point
from download_cache import DownloadCache, fetch_bytes

ROOT=Path(__file__).resolve().parents[1]
SERVICES={
    'dem':'https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer',
    'imagery':'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer',
}


def catalog_date(value):
    """USGS survey/publication YYYYMMDD fields; unknown is never 'today'."""
    try:
        return datetime.datetime.strptime(str(value),'%Y%m%d').replace(tzinfo=datetime.timezone.utc).timestamp()
    except (ValueError,TypeError,OverflowError):
        return None


def acquisition_time(item):
    value=item.get('AcquisitionDate')
    if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
        try:
            date=datetime.datetime.fromtimestamp(value/1000,datetime.timezone.utc)
            if 1900<=date.year<=2200:return value/1000
        except (ValueError,OverflowError,OSError):
            pass
    return catalog_date(item.get('EndDate'))


def select_dem_sources(items):
    """Finest catalog grid first; newest documented acquisition wins overlaps.

    LockRaster + MT_FIRST honours list order (live per-source comparison in
    reports/dem_order_probe.json). Unknown survey dates rank after known dates;
    publication date and numeric object ID break ties deterministically.
    Coarser sources never displace finer ones because of their age.
    """
    candidates=[item for item in items if isinstance(item.get('LowPS'),(int,float))
                and not isinstance(item['LowPS'],bool) and math.isfinite(item['LowPS']) and item['LowPS']>0]
    if not candidates:raise ValueError('No documented DEM source resolution')
    spacing=min(item['LowPS'] for item in candidates)
    selected=[item for item in candidates if item['LowPS']==spacing]
    ids=[item.get('OBJECTID') for item in selected]
    if any(not isinstance(i,int) or isinstance(i,bool) or i<0 for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('Finest DEM catalog has invalid or duplicate raster IDs')
    def priority(item):
        acquired=acquisition_time(item);published=catalog_date(item.get('pubdate'))
        return (acquired is not None,acquired if acquired is not None else float('-inf'),
                published if published is not None else float('-inf'),item['OBJECTID'])
    return spacing,sorted(selected,key=priority,reverse=True)

def fetch(url):
    return fetch_bytes(url)[0]


def download(kind,bbox,size,cache,mosaic=None):
    params={'f':'json','bbox':','.join(map(str,bbox)),'bboxSR':4326,'imageSR':4326,'size':f'{size},{size}','format':'tiff' if kind=='dem' else 'jpg','interpolation':'RSP_BilinearInterpolation','adjustAspectRatio':'false'}
    if kind=='dem':
        params.update({'pixelType':'F32','renderingRule':json.dumps({'rasterFunction':'None'})})
        if mosaic:
            params['mosaicRule']=json.dumps(mosaic)
    else:
        params.update({'bandIds':'0,1,2','compressionQuality':90})
    url=SERVICES[kind]+'/exportImage?'+urllib.parse.urlencode(params)
    existing=cache.get(url)
    if existing:
        return existing
    response=json.loads(fetch(url))
    if 'error' in response or 'href' not in response:
        raise RuntimeError(f'{kind}: {response}')
    payload=fetch(response['href'])
    Image.open(io.BytesIO(payload)).verify()
    metadata={'provider':SERVICES[kind],'request':url,'response':response,'fetched_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload),'license':'US government public-domain data; source attribution retained'}
    return cache.put(url,payload,metadata)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scene',type=Path)
    parser.add_argument('--dem-size',type=int,default=129)
    parser.add_argument('--image-size',type=int,default=1024)
    parser.add_argument('--elevation-only',action='store_true')
    parser.add_argument('--cache-gib',type=float,default=2,help='Maximum disposable HTTP cache size, excluding saved scene products')
    parser.add_argument('--catalog',type=Path,help='Source catalog evidence from inspect_sources.py')
    parser.add_argument('--native-dem',action='store_true',help='Lock best-resolution catalog DEMs and sample at their spacing')
    args=parser.parse_args()
    if not 33<=args.dem_size<=2049 or not 256<=args.image_size<=2048:
        parser.error('Tile resolution outside disk-budget bounds')
    scene=json.loads(args.scene.read_text())
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    if not (24<=lat<=50 and -125<=lon<=-66):
        parser.error('This provider supports the contiguous US; global provider selection is not implemented yet')
    radius=scene['radius_m']*1.25
    dy=radius/111000; dx=dy/math.cos(math.radians(lat))
    bbox=[lon-dx,lat-dy,lon+dx,lat+dy]
    selected=[];mosaic=None
    datum='USGS service elevation; source vertical datum must be resolved before absolute geodetic export'
    if args.native_dem:
        if not args.catalog:
            parser.error('--native-dem requires a source catalog')
        catalog=json.loads(args.catalog.read_text())
        if catalog['providers']['dem'].get('exceeded_transfer_limit'):
            parser.error('DEM catalog is truncated; resolve pagination before selecting finest sources')
        if abs(catalog['latitude']-lat)>1e-6 or abs(catalog['longitude']-lon)>1e-6:
            parser.error('Catalog location does not match scene')
        if catalog.get('radius_m',0)<radius:
            parser.error('DEM catalog does not cover the requested terrain extent')
        try:spacing,selected=select_dem_sources(catalog['providers']['dem']['items'])
        except ValueError as error:parser.error(str(error))
        limit=catalog['providers']['dem'].get('max_mosaic_image_count')
        if limit and limit>0 and len(selected)>limit:
            parser.error('Selected DEM sources exceed the service mosaic limit; split the scene')
        mosaic={'mosaicMethod':'esriMosaicLockRaster','lockRasterIds':[x['OBJECTID'] for x in selected],'mosaicOperation':'MT_FIRST'}
        args.dem_size=math.ceil(2*radius/spacing)+1
        if args.dem_size>2049:
            parser.error('Native DEM exceeds tile budget; split into smaller scenes')
        datums={x.get('VerticalDatum') for x in selected}
        if len(datums)==1 and None not in datums:
            datum=next(iter(datums))+'; orthometric heights, not WGS84 ellipsoid heights'
    if not math.isfinite(args.cache_gib) or args.cache_gib<=0:
        parser.error('Cache budget must be positive and finite')
    cache=DownloadCache(ROOT/'data/cache/http',int(args.cache_gib*1024**3))
    dem,dem_meta=download('dem',bbox,args.dem_size,cache,mosaic)
    if selected:
        dem_meta=dict(dem_meta,selected_catalog_items=selected,vertical_datum=datum,
                      source_selection={'policy':'finest_catalog_resolution_then_newest_acquisition_v1',
                          'overlap_order':[x['OBJECTID'] for x in selected],
                          'date_priority':'AcquisitionDate milliseconds since epoch; EndDate YYYYMMDD fallback; unknown dates last. Publication date then numeric OBJECTID break ties.',
                          'mosaic_operation':'MT_FIRST in explicit lockRasterIds order',
                          'limitations':'Catalog nominal spacing is not a measurement of vertical accuracy. All tied finest sources are retained for coverage; no pixel-level source index is returned by this export.'})
    raster=Image.open(dem)
    if raster.mode!='F':
        raise ValueError(f'Expected float elevation, got {raster.mode}; never interpret a hillshade as terrain')
    heights=[float(x) for x in raster.get_flattened_data()]
    valid=[x for x in heights if math.isfinite(x) and -500<x<9000]
    if len(valid)!=len(heights):
        # Explicit nodata treatment (infrastructure v1): 3DEP has no samples over open sea / wide estuaries (straits under
        # long bridges). Voids whose shore is partly low (<= 15 m) are water: filled with a synthetic seabed sloping away
        # from the nearest valid sample, recorded in dem_source.nodata_fill (never presented as measured bathymetry).
        # Voids ringed only by high ground still refuse.
        heights,fill=fill_nodata_seabed(heights,raster.width,raster.height)
        dem_meta=dict(dem_meta,nodata_fill=fill)
        valid=heights
    origin_h=heights[(raster.height//2)*raster.width+raster.width//2]
    previous=scene.get('terrain',{})
    texture=ROOT/previous['imagery_file'] if args.elevation_only and previous.get('imagery_file') else None
    image_meta=previous.get('imagery_source',{}) if args.elevation_only else {}
    if not args.elevation_only:
        image,image_meta=download('imagery',bbox,args.image_size,cache)
        target=ROOT/'data/rasters'; target.mkdir(parents=True,exist_ok=True)
        texture=target/(scene['name']+'_'+image_meta['sha256'][:16]+'_imagery.jpg')
        texture.write_bytes(image.read_bytes())
    extent=dem_meta['response']['extent']
    sw=local_point(extent['ymin'],extent['xmin'],lat,lon)
    ne=local_point(extent['ymax'],extent['xmax'],lat,lon)
    # ImageServer extent is pixel edges; samples correspond to pixel centers.
    step_x=(ne[0]-sw[0])/raster.width; step_y=(ne[1]-sw[1])/raster.height
    scene['terrain']={'width':raster.width,'height':raster.height,'west_m':sw[0]+step_x/2,'east_m':ne[0]-step_x/2,'south_m':sw[1]+step_y/2,'north_m':ne[1]-step_y/2,'heights_m':[round(h-origin_h,3) for h in heights],'origin_source_elevation_m':origin_h,'vertical_datum':'USGS service elevation; source vertical datum must be resolved before absolute geodetic export','material':f"/Game/Terrain/M_{scene['name']}.M_{scene['name']}",'dem_source':dem_meta,'imagery_source':image_meta,'imagery_file':str(texture.relative_to(ROOT)).replace('\\','/') if texture else ''}
    scene['origin']['altitude_m']=origin_h
    scene['terrain']['vertical_datum']=datum
    scene['origin']['vertical_datum']=scene['terrain']['vertical_datum']
    scene['terrain']['resolution_status']='preview resampling; highest-resolution source discovery and tiled streaming pending'
    scene['terrain']['sample_spacing_m']=[step_x,step_y]
    if image_meta and not args.elevation_only:
        ie=image_meta['response']['extent']
        isw=local_point(ie['ymin'],ie['xmin'],lat,lon); ine=local_point(ie['ymax'],ie['xmax'],lat,lon)
        scene['terrain']['imagery_extent_m']={'west_m':isw[0],'east_m':ine[0],'south_m':isw[1],'north_m':ine[1]}
    elif args.elevation_only:
        for key in ('imagery_extent_m','imagery_resolution_m'):
            if key in previous:
                scene['terrain'][key]=previous[key]
    if selected:
        scene['terrain']['resolution_status']='DEM locked to finest available USGS catalog sources with newest documented acquisition first at equal resolution, sampled near native spacing; other regional providers remain under evaluation'
        scene['terrain']['native_dem_spacing_m']=spacing
    scene['limitations']=[x for x in scene['limitations'] if x!='flat terrain' and not x.startswith('terrain resampled from USGS DEM')]
    scene['limitations'].append('terrain resampled from USGS DEM; '+('NAVD88 orthometric source requires a geoid transformation for WGS84 ellipsoid export' if selected and 'NAVD 88' in datum else 'source vertical datum unresolved for absolute heights'))
    args.scene.write_text(json.dumps(scene,indent=2),encoding='utf-8')
    print(json.dumps({'scene':scene['name'],'elevation_range_m':[min(valid),max(valid)],'origin_source_elevation_m':origin_h,'source_artifact_bytes':dem_meta['bytes']+image_meta.get('bytes',0),'texture':str(texture)}))

def fill_nodata_seabed(heights,width,height,max_fraction=.85,slope=.08,max_depth_m=40.):
    """Fill DEM nodata that is open water (void shore q10 <= 15 m): value = min(nearest valid sample, low shore level)
    - min(max_depth, slope * distance to the nearest valid sample)."""
    import numpy as np
    from scipy import ndimage
    z=np.asarray(heights,float).reshape(height,width)
    bad=~(np.isfinite(z)&(z>-500)&(z<9000))
    if bad.mean()>max_fraction:
        raise ValueError(f'DEM has {int(bad.sum())} invalid pixels (> {max_fraction:.0%}); explicit nodata treatment required')
    lab,n=ndimage.label(bad)
    border=set(np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])))-{0}
    edge=ndimage.binary_dilation(bad)&~bad
    shore=z[edge]
    interior=set(range(1,n+1))-border
    interior_cells=int(sum((lab==k).sum() for k in interior)) if interior else 0
    q10=float(np.quantile(shore,.1)) if len(shore) else float('nan')
    # open water: 3DEP leaves water voids (sea, straits, wide estuaries) without samples; accepted when part of the void's
    # shore is low (<= 15 m) - a void ringed only by high ground is not water and still refuses
    if not len(shore) or not q10<=15:
        raise ValueError(f'DEM has {int(bad.sum())} invalid pixels not explained by open water (interior hole cells {interior_cells}, '
                         f'shore q10 {q10:.1f} m); explicit nodata treatment required')
    level=min(q10,2.)
    dist,(iy,ix)=ndimage.distance_transform_edt(bad,return_indices=True)
    near=np.minimum(z[iy,ix],level)
    z=np.where(bad,near-np.clip(slope*dist,1.5,max_depth_m),z)   # >= 1.5 m below the shore: never a visible flat at the waterline
    fill={'policy':'synthetic_seabed_v1','cells':int(bad.sum()),'interior_void_cells':interior_cells,'fraction':round(float(bad.mean()),4),'shore_level_m':round(level,3),
          'slope_per_cell':slope,'max_depth_m':max_depth_m,'measured':False,
          'note':'3DEP returned nodata over open water; filled below the shoreline so water surfaces and structures have a bed. Not bathymetry.'}
    return [float(v) for v in z.ravel()],fill

if __name__=='__main__':main()
