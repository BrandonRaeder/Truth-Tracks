"""Add a provenance-bearing offshore terrain layer from bounded NOAA COG reads.

Keep the land DEM and road grading untouched. Coastline blending is inference;
the raster itself remains available separately with nodata and native units.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
import shapely
from download_cache import DownloadCache
from prepare_scene import local_point

ROOT=Path(__file__).resolve().parents[1]

def grid(scene):
    t=scene['terrain'];lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    mx=local_point(lat,lon+1,lat,lon,digits=None)[0];my=local_point(lat+1,lon,lat,lon,digits=None)[1]
    dx=(t['east_m']-t['west_m'])/(t['width']-1);dy=(t['north_m']-t['south_m'])/(t['height']-1)
    bounds=[lon+(t['west_m']-dx/2)/mx,lat+(t['south_m']-dy/2)/my,lon+(t['east_m']+dx/2)/mx,lat+(t['north_m']+dy/2)/my]
    return from_bounds(*bounds,t['width'],t['height']),bounds

def read_window(scene,catalog,cache_gib=2):
    provider=next(p for p in catalog['providers'] if p['id']=='noaa_coned_puget_9112')
    items=provider['intersecting_items'];assert items,'No screened CoNED coverage'
    transform,bounds=grid(scene);t=scene['terrain'];width,height=t['width'],t['height']
    if max(width,height)>2049:raise ValueError('Bathymetry scene window exceeds vertex budget')
    request={'version':1,'items':items,'bounds':bounds,'width':width,'height':height,'resampling':'bilinear','vertical_datum':'NAVD88; CoNED Geoid12B'}
    key='truthtracks://noaa-bathymetry/'+hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3));hit=cache.get(key)
    if hit:return hit
    combined=np.full((height,width),np.nan,dtype=np.float32);sources=[]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_TIMEOUT='60'):
        for item in items:
            asset=next(a for a in item['assets'].values() if a['type'].startswith('image/tiff'));url=asset['href']
            if not url.startswith(provider['root']+'tiles/'):raise ValueError('Unexpected bathymetry asset URL')
            with rasterio.open(url) as src:
                if src.count!=1 or src.crs.to_epsg()!=6339 or not np.allclose(src.res,(1,1)):raise ValueError('Unexpected source grid or CRS')
                with WarpedVRT(src,crs='EPSG:4326',transform=transform,width=width,height=height,resampling=Resampling.bilinear,nodata=float('nan')) as vrt:
                    z=vrt.read(1,masked=True).filled(np.nan)
                valid=np.isfinite(z)&~np.isfinite(combined);combined[valid]=z[valid]
                sources.append({'id':item['id'],'url':url,'source_crs':str(src.crs),'source_resolution_m':list(src.res),'source_dimensions':[src.width,src.height],
                                'contributed_pixels':int(valid.sum()),'stac_datetime_is_catalog_generation_not_survey':item['properties'].get('datetime')})
    payload=io.BytesIO();np.savez_compressed(payload,navd88_m=combined)
    metadata={'sources':sources,'native_gsd_m':1,'vertical_datum':'NAVD88; Geoid12B','compiled_year':2020,
              'bathymetric_source_year_range':[1887,2015],'local_survey_year':'Unresolved; requires the source-footprint geodatabase',
              'metadata_url':provider['metadata'],'license':'USGS/NOAA public-domain distribution; attribution and data-use limitations retained',
              'catalog_sha256':provider['catalog_sha256'],'valid_pixels':int(np.isfinite(combined).sum()),'bounds':bounds,
              'horizontal_transform':'GDAL NAD83(2011)/UTM10 to WGS84 approximation; no survey-grade time-dependent datum transformation claimed'}
    return cache.put(key,payload.getvalue(),metadata)

def terrain_layer(scene,elevation):
    t=scene['terrain'];shape=(t['height'],t['width']);assert elevation.shape==shape
    if 'NAVD88' not in t.get('vertical_datum','').upper().replace(' ',''):raise ValueError('Bathymetry requires a compatible NAVD88 scene datum')
    coast=scene['coast'];assert coast['status']=='resolved'
    regions=coast.get('water_regions',[{'exterior':p,'holes':[]} for p in coast['water_polygons']])
    water=shapely.union_all([shapely.Polygon([p[:2] for p in r['exterior']],[[p[:2] for p in h] for h in r['holes']]) for r in regions])
    protected=shapely.union_all([shapely.LineString([p[:2] for p in r['points']]).buffer(r['width_m']/2+8) for r in scene['roads']]+
                              [shapely.Polygon([p[:2] for p in b['footprint']]).buffer(5) for b in scene['buildings']])
    bounds=shapely.box(t['west_m'],t['south_m'],t['east_m'],t['north_m'])
    # The download rectangle is not a shoreline. Blending to terrestrial
    # sea-fill along that rectangle raises a false rim across open water.
    shore=water.boundary.difference(bounds.boundary.buffer(.001))
    transition=shapely.union_all([shore.buffer(2),protected])
    # Prepared coast rings are rounded to 0.1 mm; the source grid bounds are
    # not. Include those boundary vertices without leaving a one-vertex rim.
    domain=water.buffer(.0001).intersection(bounds).difference(transition)
    old=np.asarray(t['heights_m']).reshape(shape);new=elevation-float(t['origin_source_elevation_m'])
    x=np.linspace(t['west_m'],t['east_m'],shape[1]);y=np.linspace(t['north_m'],t['south_m'],shape[0])
    weights=np.zeros(shape)
    for row in range(shape[0]):
        points=shapely.points(x,np.full(len(x),y[row]));inside=shapely.covers(domain,points)
        distance=shapely.distance(points[inside],transition) if not transition.is_empty else np.full(int(inside.sum()),6.)
        u=np.clip(distance/6,0,1)
        weights[row,inside]=u**3*(10-15*u+6*u*u)
    valid=np.isfinite(new)&(weights>0)
    result=old.copy();result[valid]=old[valid]+weights[valid]*(new[valid]-old[valid])
    indices=np.flatnonzero(valid)
    overrides=[[int(i),round(float(result.flat[i]),6)] for i in indices]
    return {'schema_version':1,'vertex_overrides':overrides,'overrides_sha256':hashlib.sha256(json.dumps(overrides,separators=(',',':')).encode()).hexdigest(),'generator':'mapped_offshore_coned_v2',
            'coast_inset_m':2,'blend_width_m':6,'road_margin_m':8,'building_margin_m':5,'boundary_rounding_tolerance_m':.0001,
            'changed_vertices':len(overrides),'missing_source_vertices':int(((weights>0)&~np.isfinite(new)).sum()),
            'depth_range_navd88_m':[float(elevation[valid].min()),float(elevation[valid].max())] if valid.any() else None,
            'source_dem_unchanged':True,'limitations':'Only mapped coastal water; preserve dry land, roads/buildings and a narrow inferred transition. Historical composite is not a contemporary survey. Zero NAVD88 water level is not a tide prediction.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--catalog',type=Path);p.add_argument('--output',type=Path);p.add_argument('--cache-gib',type=float,default=2);a=p.parse_args()
    if not math.isfinite(a.cache_gib) or a.cache_gib<=0:p.error('Cache budget must be positive and finite')
    scene=json.loads(a.scene.read_text());output=a.output or a.scene
    if scene.get('coast',{}).get('status')!='resolved':
        print('No resolved coastal water; no bathymetry layer generated.');raise SystemExit(0)
    from inspect_bathymetry import inspect
    catalog=json.loads(a.catalog.read_text()) if a.catalog else inspect(scene,a.cache_gib)
    available=next(p for p in catalog['providers'] if p['id']=='noaa_coned_puget_9112')['intersecting_items']
    if not available:
        scene['bathymetry_source_status']={'status':'no_supported_coverage','scope':catalog['scope']}
        report=scene['bathymetry_source_status']
    else:
        path,meta=read_window(scene,catalog,a.cache_gib)
        with np.load(path) as data:layer=terrain_layer(scene,data['navd88_m'])
        target=ROOT/'data/rasters'/('bathymetry_'+meta['sha256'][:16]+'.npz');target.write_bytes(path.read_bytes())
        layer.update(source=meta,file=target.relative_to(ROOT).as_posix(),sha256=meta['sha256'])
        scene['terrain_bathymetry']=layer;report={k:v for k,v in layer.items() if k!='vertex_overrides'}
    temporary=output.with_suffix('.bathy.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));os.replace(temporary,output)
    print(json.dumps(report,indent=2))
