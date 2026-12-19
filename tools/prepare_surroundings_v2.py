"""Bounded geographic surroundings outside a detailed scene, with explicit LOD (generator v2).

v2 (tools/prepare_surroundings_v2.py) is a versioned copy of the hash-locked tools/prepare_surroundings.py, which
stays byte-identical for existing scenes/proofs (validate_surroundings.py binds old scenes to the v1 sha and accepts
this file's sha only for scenes whose surroundings.source.generator names it). Changes, nothing else:
  * every text read is UTF-8 (non-Latin OSM names in the coastline response raised UnicodeDecodeError on Windows,
    which v1 swallowed as 'Overpass unavailable'); the collected Overpass errors are printed when it is unavailable;
  * context ring / seam collar imagery comes from tools/location_imagery_v1.context_download (the location's
    registry provider or season-aware Sentinel-2 BOA dates, same as the core; falls back to context_imagery.download
    when the scene was not prepared with location_imagery_v1);
  * surroundings.source records generator = tools/prepare_surroundings_v2.py.

The inner source-resolution terrain is untouched. Context is display-only:
coarse USGS DEM/NAIP imagery, directed OSM coasts, and local curvature. It does
not extend collision, bathymetry validation, or the target simulation domain.
"""
import argparse
import bisect
import datetime
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import urllib.parse
import numpy as np
from PIL import Image
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from scipy.ndimage import label
from scipy.ndimage import binary_erosion
from rasterio.features import shapes
from rasterio.transform import from_bounds
from download_cache import DownloadCache
from enrich_geography import classify_coast, parts
from grade_roads import render_terrain
from prepare_rasters import download
from location_imagery_v1 import context_download as download_context_imagery
from global_rasters import download_global,conus
from prepare_scene import local_point
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def core_boundary(terrain):
    xs=np.linspace(terrain['west_m'],terrain['east_m'],terrain['width'])
    ys=np.linspace(terrain['south_m'],terrain['north_m'],terrain['height'])
    # Retain each edge sample so the coarse context meets the detailed mesh
    # without replacing its irregular boundary heights with a long straight edge.
    return Polygon([(x,ys[0]) for x in xs]+[(xs[-1],y) for y in ys[1:]]+
                   [(x,ys[-1]) for x in xs[-2::-1]]+[(xs[0],y) for y in ys[-2:0:-1]])


def triangulate_context(geometry,step):
    if geometry.is_empty:return np.empty((0,3)),np.empty((0,3),dtype=np.uint32)
    xmin,ymin,xmax,ymax=geometry.bounds
    xs=np.arange(math.floor(xmin/step),math.ceil(xmax/step))*step
    ys=np.arange(math.floor(ymin/step),math.ceil(ymax/step))*step
    x,y=np.meshgrid(xs,ys);x=x.ravel();y=y.ravel()
    tiles=shapely.box(x,y,x+step,y+step);shapely.prepare(geometry)
    full=shapely.covers(geometry,tiles);partial=shapely.intersects(geometry,tiles)&~full
    x,y=x[full],y[full]
    a=np.column_stack((x,y));b=a+[step,0];c=a+[step,step];d=a+[0,step]
    triangles=[np.stack((a,b,c),axis=1).reshape(-1,2),np.stack((a,c,d),axis=1).reshape(-1,2)]
    for polygon in shapely.intersection(tiles[partial],geometry):
        for piece in parts(polygon,'Polygon'):
            if piece.area<1e-7:continue
            for tri in shapely.constrained_delaunay_triangles(piece).geoms:
                triangles.append(np.asarray(orient(tri,1).exterior.coords)[:3,:2])
    points=np.round(np.concatenate(triangles),6)
    xy,inverse=np.unique(points,axis=0,return_inverse=True)
    if len(xy)>1000000 or len(inverse)>6000000:raise ValueError('Context geometry exceeds budget')
    return conform_edges(np.column_stack((xy,np.zeros(len(xy)))),inverse.reshape(-1,3).astype(np.uint32))


def conform_edges(vertices,faces):
    # Coastal cuts insert additional nodes along shared grid edges. Split the
    # adjacent coarse triangles too; otherwise the draped heights leave cracks.
    lines=[{},{}]
    for i,v in enumerate(vertices):
        for axis in (0,1):lines[axis].setdefault(v[axis],[]).append((v[1-axis],i))
    for group in lines:
        for key in group:group[key].sort()
    result=[];extra=[]
    for face in faces:
        boundary=[]
        for ai,bi in zip(face,np.roll(face,-1)):
            a,b=vertices[ai],vertices[bi];boundary.append(int(ai))
            axis=0 if a[0]==b[0] else 1 if a[1]==b[1] else None
            if axis is None:continue
            other=1-axis;line=lines[axis][a[axis]];lo=min(a[other],b[other]);hi=max(a[other],b[other])
            start=bisect.bisect_right(line,(lo+1e-7,len(vertices)));end=bisect.bisect_left(line,(hi-1e-7,-1))
            nodes=[i for _,i in line[start:end]]
            boundary.extend(nodes if b[other]>a[other] else reversed(nodes))
        if len(boundary)==3:result.append(list(face));continue
        centre=len(vertices)+len(extra);extra.append(vertices[face].mean(axis=0))
        result.extend([centre,a,b] for a,b in zip(boundary,boundary[1:]+boundary[:1]))
    if extra:vertices=np.vstack((vertices,extra))
    return vertices,np.asarray(result,dtype=np.uint32)


def curvature(points,latitude):
    phi=math.radians(latitude);a=6378137.;e2=6.69437999014e-3
    n=a/math.sqrt(1-e2*math.sin(phi)**2);m=a*(1-e2)/(1-e2*math.sin(phi)**2)**1.5
    return points[:,0]**2/(2*n)+points[:,1]**2/(2*m)


def save_mesh(path,vertices,faces,fade):
    if not np.isfinite(vertices).all():raise ValueError('Nonfinite context vertex')
    records=np.column_stack((vertices,fade))
    path.write_bytes(struct.pack('<4sIII',b'TTC1',1,len(vertices),faces.size)+records.astype('<f4').tobytes()+faces.astype('<u4').tobytes())
    return {'file':path.relative_to(ROOT).as_posix(),'sha256':digest(path),'bytes':path.stat().st_size,'vertices':len(vertices),'triangles':len(faces)}


def raster_terrain(path,metadata,latitude,longitude):
    image=Image.open(path)
    if image.mode!='F':raise ValueError('Context DEM must be raw float elevations, not shaded relief')
    values=np.asarray(image,dtype=np.float64);e=metadata['response']['extent']
    sw=local_point(e['ymin'],e['xmin'],latitude,longitude,digits=None);ne=local_point(e['ymax'],e['xmax'],latitude,longitude,digits=None)
    dx=(ne[0]-sw[0])/image.width;dy=(ne[1]-sw[1])/image.height
    return {'width':image.width,'height':image.height,'west_m':sw[0]+dx/2,'east_m':ne[0]-dx/2,'south_m':sw[1]+dy/2,'north_m':ne[1]-dy/2,'heights_m':values.ravel()},values


def connected_marine(classes,extent,marine):
    """Only retain observed-water components touching known marine seed cells.

    Inland lakes stay on their DEM surface, not a fictitious zero-height ocean.
    Four-neighbour connectivity does not join diagonal corner contacts.
    """
    h,w=classes.shape;transform=from_bounds(extent['west_m'],extent['south_m'],extent['east_m'],extent['north_m'],w,h)
    rows,cols=np.indices(classes.shape)
    x=extent['west_m']+(cols+.5)*(extent['east_m']-extent['west_m'])/w
    y=extent['north_m']-(rows+.5)*(extent['north_m']-extent['south_m'])/h
    labels,_=label(classes==80)
    interior=marine.buffer(-20)
    seed=shapely.contains_xy(interior,x,y)&(labels!=0)
    ids=np.unique(labels[seed]);ids=ids[ids!=0]
    if not len(ids):raise ValueError('Observed-water mosaic has no verified marine seed')
    selected=np.isin(labels,ids).astype(np.uint8)
    polygons=[shapely.geometry.shape(geom) for geom,value in shapes(selected,mask=selected.astype(bool),transform=transform) if value==1]
    return unary_union(polygons),{'selected_components':ids.tolist(),'marine_seed_pixels':int(seed.sum()),'selected_water_pixels':int(selected.sum())}


def worldcover_marine(scene,radius,cache_gib):
    coast=scene.get('coast',{})
    # Without an established marine seed the raster classes cannot distinguish
    # sea level from a high-altitude lake. Refuse that ambiguity.
    if coast.get('status')!='resolved':raise ValueError('WorldCover marine fallback requires resolved inner coastline')
    key=hashlib.sha256(json.dumps([scene['origin'],radius]).encode()).hexdigest()[:20]
    path=ROOT/'data/preparation'/('context_landcover_'+key+'.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'name':'context_landcover','origin':scene['origin'],'radius_m':radius/1.25}),encoding='utf-8')
    subprocess.run([sys.executable,str(ROOT/'tools/prepare_landcover.py'),str(path),'--cache-gib',str(cache_gib)],check=True,timeout=300)
    raster=json.loads(path.read_text(encoding='utf-8'))['landcover_raster'];image=ROOT/raster['file']
    if digest(image)!=raster['source']['sha256']:raise ValueError('WorldCover raster checksum mismatch')
    marine=unary_union([Polygon([p[:2] for p in r['exterior']],[[p[:2] for p in h] for h in r['holes']]) for r in coast['water_regions']])
    water,audit=connected_marine(np.asarray(Image.open(image)),raster,marine)
    evidence={'raster':raster,'selection':audit,'classification':'Observed permanent-water pixels connected to mapped marine seeds; not a surveyed coastline'}
    path.write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    return water,path,{'sha256':digest(path),'provider':'ESA WorldCover 2021 marine connectivity fallback','license':'CC-BY-4.0','license_url':'https://esa-worldcover.org/en/data-access','raster':raster,'selection':audit}


def context_bathymetry(scene,coarse,dem_meta,water,cache_gib):
    if water.is_empty:return None,Polygon(),{'status':'no_marine_water'}
    from inspect_bathymetry import inspect
    from prepare_bathymetry import read_window
    target={'origin':scene['origin'],'terrain':{**coarse,'dem_source':dem_meta}}
    catalog=inspect(target,cache_gib)
    supported=next(p for p in catalog['providers'] if p['id']=='noaa_coned_puget_9112')
    if not supported['intersecting_items']:return None,Polygon(),{'status':'no_supported_coverage','scope':catalog['scope']}
    path,meta=read_window(target,catalog,cache_gib)
    with np.load(path) as source:z=source['navd88_m'].copy()
    valid=np.isfinite(z);safe=binary_erosion(valid,iterations=1)
    dx=(coarse['east_m']-coarse['west_m'])/(coarse['width']-1);dy=(coarse['north_m']-coarse['south_m'])/(coarse['height']-1)
    transform=from_bounds(coarse['west_m']-dx/2,coarse['south_m']-dy/2,coarse['east_m']+dx/2,coarse['north_m']+dy/2,coarse['width'],coarse['height'])
    coverage=unary_union([shapely.geometry.shape(g) for g,value in shapes(safe.astype(np.uint8),mask=safe,transform=transform) if value==1])
    # Persist the actual source crop separately from the disposable HTTP cache.
    saved=ROOT/'data/rasters'/('context_bathymetry_'+meta['sha256'][:16]+'.npz');saved.write_bytes(path.read_bytes())
    meta={**meta,'file':saved.relative_to(ROOT).as_posix(),'sha256':digest(saved),'status':'sampled_documented_coverage'}
    return {**coarse,'heights_m':z.ravel()},water.intersection(coverage),meta


def prepare(scene_path,output,radius=10000,spacing=60,cache_gib=2):
    if not 2000<=radius<=20000 or not 25<=spacing<=150:raise ValueError('Context requires radius 2–20 km and spacing 25–150 m')
    scene=json.loads(Path(scene_path).read_text(encoding='utf-8'));latitude=scene['origin']['latitude'];longitude=scene['origin']['longitude']
    global_profile=scene.get('raster_profile',{}).get('id')=='global_baseline'
    swiss_profile=scene.get('raster_profile',{}).get('id')=='swiss_open'
    if not global_profile and not swiss_profile and not conus(latitude,longitude):raise ValueError('Prepare a supported raster profile before surrounding scenery')
    def raster(kind,bbox,size,cache):
        if kind=='imagery':return download_context_imagery(scene,bbox,size,cache)
        if scene.get('raster_profile',{}).get('regional_elevation',{}).get('id')=='ign_mdt05_egm2008':
            from spain_elevation import download as download_ign
            return download_ign(bbox,max(257,size),cache)
        if swiss_profile:
            from swiss_rasters import download_swiss,DATUM
            if scene['origin'].get('vertical_datum')!=DATUM:raise ValueError('Swiss context requires the same LN02 datum as the core')
            return download_swiss(kind,bbox,size,cache,scene['raster_profile'].get('imagery_preferred_product_year') if kind=='imagery' else None)
        return download_global(kind,bbox,size,cache,scene.get('raster_profile',{}).get('imagery_year')) if global_profile else download(kind,bbox,size,cache)
    terrain=render_terrain(scene);core=core_boundary(terrain)
    dy=radius/111000;dx=dy/math.cos(math.radians(latitude));bbox=[longitude-dx,latitude-dy,longitude+dx,latitude+dy]
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    query='[out:json][timeout:50];way["natural"="coastline"]('+','.join(map(str,[bbox[1],bbox[0],bbox[3],bbox[2]]))+');out geom;'
    errors=[]
    raw=None
    for endpoint in ['https://overpass-api.de/api/interpreter','https://overpass.private.coffee/api/interpreter']:
        try:
            coast_path,coast_meta=cache.fetch(endpoint+'?'+urllib.parse.urlencode({'data':query}),max_bytes=16*1024**2)
            raw=json.loads(coast_path.read_bytes().decode('utf-8'))
            if raw.get('remark'):raise ValueError('Incomplete coast query: '+raw['remark'])
            break
        except Exception as error:errors.append(str(error))
    if raw is None:print('CONTEXT Overpass unavailable ('+' | '.join(e[:200] for e in errors)+'); checking observed-water fallback',flush=True)
    else:print('CONTEXT coast ways',len(raw['elements']),flush=True)
    size=min(1025,math.ceil(2*radius/spacing)+1)
    dem,dem_meta=raster('dem',bbox,size,cache)
    coarse,values=raster_terrain(dem,dem_meta,latitude,longitude)
    domain=box(coarse['west_m'],coarse['south_m'],coarse['east_m'],coarse['north_m'])
    lines=[LineString([local_point(p['lat'],p['lon'],latitude,longitude)[:2] for p in item['geometry']]) for item in (raw or {}).get('elements',[]) if item.get('tags',{}).get('natural')=='coastline' and len(item.get('geometry',[]))>1]
    if raw is None and scene.get('coast',{}).get('status')!='resolved' and np.isfinite(values).all() and values.min()>10:
        # DEM evidence rules out a sea-level surface, but says nothing about
        # elevated lakes. Keep the draped terrain and do not invent ocean.
        land=domain;water=Polygon();coast_status='Coast service unavailable; all sampled DEM elevations exceed 10 m. Terrestrial display only; inland water unmodeled.'
        diagnostic={'status':coast_status,'minimum_dem_elevation_m':float(values.min()),'overpass_errors':errors,'dem_sha256':dem_meta['sha256']}
        coast_path,coast_meta=cache.put('truthtracks://context-terrestrial/'+dem_meta['sha256'],json.dumps(diagnostic).encode(),diagnostic)
    elif raw is None:
        water,coast_path,coast_meta=worldcover_marine(scene,radius,cache_gib)
        water=water.intersection(domain);land=domain.difference(water);coast_status='Observed-water marine connectivity fallback; 10 m classification, not surveyed coastline'
        coast_meta['overpass_errors']=errors
    elif lines:
        land_parts,water_parts,error=classify_coast(domain,lines)
        if error:raise ValueError(error)
        land=unary_union(land_parts);water=unary_union(water_parts);coast_status='directed OSM coastline'
    else:
        if scene.get('coast',{}).get('status')=='resolved':raise ValueError('Detailed coastline missing from context response')
        land=domain;water=Polygon();coast_status='No coastline: render DEM/imagery surface; no ocean inferred'
    if abs(land.union(water).area-domain.area)>1 or land.intersection(water).area>1e-5:raise ValueError('Context coast partition has gaps or overlap')
    # Only mapped ocean nodata may be replaced by its mean plane. No invented
    # elevations over terrestrial nodata, including near the seam.
    invalid=~np.isfinite(values)|(values<-500)|(values>9000)
    if invalid.any():
        xs=np.linspace(coarse['west_m'],coarse['east_m'],coarse['width']);ys=np.linspace(coarse['north_m'],coarse['south_m'],coarse['height'])
        rows,cols=np.nonzero(invalid);points=shapely.points(xs[cols],ys[rows])
        on_land=~shapely.covers(water,points)
        if on_land.any() and not global_profile:
            # Regional DEM holes over land (e.g. unreleased 3DEP tiles): measured Copernicus GLO-30 heights, not invented
            # ones, aligned to the regional datum by the median difference over the cells both have (geoid and the DSM's
            # mean canopy offset). Recorded in dem_meta.
            g,gmeta=download_global('dem',bbox,size,cache)
            gcoarse,gvalues=raster_terrain(g,gmeta,latitude,longitude)
            gx=np.linspace(gcoarse['west_m'],gcoarse['east_m'],gcoarse['width']);gy=np.linspace(gcoarse['north_m'],gcoarse['south_m'],gcoarse['height'])
            from scipy.interpolate import RegularGridInterpolator
            gi=RegularGridInterpolator((gy[::-1],gx),gvalues.reshape(gcoarse['height'],gcoarse['width'])[::-1],bounds_error=False,fill_value=np.nan)
            YY,XX=np.meshgrid(ys,xs,indexing='ij');gsamp=gi(np.stack([YY.ravel(),XX.ravel()],-1)).reshape(values.shape)
            both=~invalid&np.isfinite(gsamp)
            if both.sum()<100:raise ValueError('Context DEM has missing land elevations (no global DEM overlap to align a fill)')
            offset=float(np.median(values[both]-gsamp[both]))
            fill=np.zeros_like(invalid);fill[rows[on_land],cols[on_land]]=True;fill&=np.isfinite(gsamp)
            values[fill]=gsamp[fill]+offset
            dem_meta={**dem_meta,'land_hole_fill':{'source':'Copernicus GLO-30 DSM (global_rasters.download_global)','sha256':gmeta.get('sha256'),
                      'cells':int(fill.sum()),'datum_offset_m':round(offset,3),'reason':'regional DEM has no data over these land cells'}}
            invalid=~np.isfinite(values)|(values<-500)|(values>9000)
            rows,cols=np.nonzero(invalid);points=shapely.points(xs[cols],ys[rows])
        if not np.all(shapely.covers(water,points)):raise ValueError('Context DEM has missing land elevations')
        values[invalid]=0
    coarse['heights_m']=values.ravel()
    print('CONTEXT DEM',size,'samples; meshing',flush=True)
    seabed,seabed_domain,bathy_meta=context_bathymetry(scene,coarse,dem_meta,water,cache_gib)
    origin=scene['origin'].get('altitude_m',0);bounds=core.bounds
    meshes={};geometry_audit={}
    native_radius=scene['radius_m']*1.25
    # Native Water tile coverage falls short of the requested square at some
    # camera/LOD combinations. A half-metre underlap still left a visible line;
    # a mapped ten-metre underlap closes it without changing the land boundary.
    native_overlap=10.;native_drop=.05;native_taper=native_overlap+1
    native_inner=native_radius-native_overlap
    native_core=shapely.segmentize(box(-native_inner,-native_inner,native_inner,native_inner),.5)
    for kind,geometry in [('land',land),('water',water),('water_native',water),('seabed',seabed_domain)]:
        inner=native_core if kind=='water_native' else core
        ring=geometry.difference(inner);vertices,faces=triangulate_context(ring,spacing)
        inner_bounds=inner.bounds
        if len(vertices):
            distance=np.maximum.reduce([inner_bounds[0]-vertices[:,0],vertices[:,0]-inner_bounds[2],inner_bounds[1]-vertices[:,1],vertices[:,1]-inner_bounds[3],np.zeros(len(vertices))])
            blend=np.clip(distance/120,0,1);blend=blend*blend*(3-2*blend)
            if kind in ('land','seabed'):
                z=terrain_heights(seabed if kind=='seabed' else coarse,vertices)-origin
                edge=terrain_heights(terrain,vertices)
                vertices[:,2]=(1-blend)*edge+blend*z
            else:vertices[:,2]=scene.get('coast',{}).get('water_surface_local_m',-origin)
            vertices[:,2]-=blend*curvature(vertices,latitude)
            triangle_xy=vertices[faces,:2]
            a=triangle_xy[:,1]-triangle_xy[:,0];b=triangle_xy[:,2]-triangle_xy[:,0]
            covered_area=float(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2)
            if abs(covered_area-ring.area)>max(.1,ring.area*1e-8):raise ValueError('Context mesh area mismatch')
            seam=distance<1e-5
            seam_error=float(abs(vertices[seam,2]-(terrain_heights(terrain,vertices[seam]) if kind in ('land','seabed') else scene['coast']['water_surface_local_m'])).max()) if seam.any() else 0
            if seam_error>.002:raise ValueError('Context seam does not match inner height samples')
            if kind=='water_native':vertices[:,2]-=native_drop*np.clip(1-distance/native_taper,0,1)
            # Both near renderers taper displacement before the shared edge.
            # Different native tile tessellation cannot share an oscillating
            # boundary with this coarse mesh without cracks.
            fade=np.zeros(len(vertices))
        else:covered_area=0;seam_error=0;fade=np.empty(0)
        meshes[kind]=(vertices,faces,fade);geometry_audit[kind]={'area_m2':covered_area,'seam_vertex_height_error_m':seam_error}
    print('CONTEXT geometry complete; downloading horizon imagery',flush=True)
    image,image_meta=raster('imagery',bbox,2048,cache)
    # A narrow higher-resolution collar avoids stretching edge texels across
    # the 120 m join. Its geographic samples blend into the distant overview.
    collar_radius=max(abs(v) for v in bounds)+260
    cy=collar_radius/111000;cx=cy/math.cos(math.radians(latitude))
    print('CONTEXT horizon imagery complete; downloading seam collar',flush=True)
    collar,collar_meta=raster('imagery',[longitude-cx,latitude-cy,longitude+cx,latitude+cy],2048,cache)
    ce=collar_meta['response']['extent'];csw=local_point(ce['ymin'],ce['xmin'],latitude,longitude);cne=local_point(ce['ymax'],ce['xmax'],latitude,longitude)
    e=image_meta['response']['extent'];sw=local_point(e['ymin'],e['xmin'],latitude,longitude);ne=local_point(e['ymax'],e['xmax'],latitude,longitude)
    key=hashlib.sha256((dem_meta['sha256']+image_meta['sha256']+collar_meta['sha256']+coast_meta['sha256']+json.dumps(bathy_meta,sort_keys=True)+digest(scene_path)+str(spacing)+digest(__file__)).encode()).hexdigest()[:20]
    folder=ROOT/'data/surroundings'/key;folder.mkdir(parents=True,exist_ok=True)
    image_path=folder/'imagery.jpg';image_path.write_bytes(image.read_bytes())
    collar_path=folder/'collar.jpg';collar_path.write_bytes(collar.read_bytes())
    (folder/'coastline.json').write_bytes(coast_path.read_bytes())
    spec={'schema_version':1,'radius_m':radius,'grid_spacing_m':spacing,'latitude':latitude,'longitude':longitude,
          'core_bounds_m':list(bounds),'origin_altitude_m':origin,'water_base_absolute_m':origin+scene.get('coast',{}).get('water_surface_local_m',-origin),'display_only':True,
          'coordinate_model':'Core local east/north approximation; WGS84 directional second-order curvature outside a 120 m seam blend. Orthometric datum/geoid approximation; not geodetic ground truth.',
          'native_water_overlap':{'width_m':native_overlap,'maximum_submergence_m':native_drop,'taper_width_m':native_taper,'purpose':'Mapped display seam skirt under native tile coverage; displacement flattens before the overlap. Not water-level or vessel truth.'},
          'source':{'dem':dem_meta,'imagery':image_meta,'collar_imagery':collar_meta,'coastline':coast_meta,'bathymetry':bathy_meta,'coast_classification':coast_status,'source_scene_sha256':digest(scene_path),'generator':'tools/prepare_surroundings_v2.py','generator_sha256':digest(__file__)},
          'collar_imagery_file':collar_path.relative_to(ROOT).as_posix(),'collar_imagery_sha256':digest(collar_path),
          'collar_imagery_extent_m':{'west_m':csw[0],'east_m':cne[0],'south_m':csw[1],'north_m':cne[1]},
          'imagery_file':image_path.relative_to(ROOT).as_posix(),'imagery_sha256':digest(image_path),
          'imagery_extent_m':{'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]},
          'imagery_pixel_spacing_m':[(ne[0]-sw[0])/image_meta['response']['width'],(ne[1]-sw[1])/image_meta['response']['height']],
          'coastline_file':(folder/'coastline.json').relative_to(ROOT).as_posix(),
          'meshes':{kind:save_mesh(folder/(kind+'.bin'),*data) for kind,data in meshes.items()},
          'audit':{'passed':True,'geometry':geometry_audit,'detailed_terrain_unchanged':True},
          'limitations':['Display LOD only: no buildings, trees, collision or target route extension outside the detailed tile. Coarse measured seabed appears only where the supported source has valid coverage; it does not extend vessel navigation checks.',
                         ('Swiss regional COG overviews; LN02 datum shared with the detailed terrain. Source acquisition years may vary across tiles.' if swiss_profile else 'Global baseline Sentinel-2 display imagery and Copernicus DSM; not bare-earth terrain or highest available regional resolution.' if global_profile else 'Distant NAIP imagery and multi-resolution USGS elevation resampled for a bounded overview; detailed scene source resolution unchanged.'),
                         'Context ends at its own radius. Regional provider discovery and camera-driven tile streaming remain pending.',
                         'Distant water uses flat geometry with curvature and a shared optical wave field. Near native displacement tapers for 20 m before the overlap; no physical far-field wave spectrum.',
                         'Marine boundaries use directed OSM coastline or a declared WorldCover connectivity fallback, not tidal flooding or shoreline dynamics; no inland water surface reconstruction.']}
    (folder/'manifest.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    scene['surroundings']=spec
    output=Path(output);temporary=output.with_suffix('.context.tmp')
    temporary.write_text(json.dumps(scene,separators=(',',':')),encoding='utf-8');temporary.replace(output)
    print(json.dumps({'output':str(output),'folder':str(folder),'bytes':sum(p.stat().st_size for p in folder.iterdir()),'meshes':spec['meshes'],'audit':spec['audit']},indent=2))
    return spec


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scene',type=Path,required=True);parser.add_argument('--output-scene',type=Path,required=True)
    parser.add_argument('--radius',type=float,default=10000);parser.add_argument('--spacing',type=float,default=60);parser.add_argument('--cache-gib',type=float,default=2)
    args=parser.parse_args();prepare(args.scene,args.output_scene,args.radius,args.spacing,args.cache_gib)
