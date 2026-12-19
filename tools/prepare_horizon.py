"""Attach bounded distant display terrain outside an existing context mesh."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import numpy as np
from PIL import Image
import shapely
from shapely.geometry import LineString,Polygon,box
from shapely.ops import unary_union
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt
from download_cache import DownloadCache
from enrich_geography import classify_coast
from global_rasters import DATUM,download_global,grid_dimensions
from horizon_elevation import acquire
from prepare_scene import local_point
from prepare_surroundings import triangulate_context,curvature,save_mesh
from prepare_elevation_collar import read_mesh
from refine_terrain_surface import terrain_heights
from raster_budget import RasterBudget

ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def context_boundary(context):
    meshes=[]
    for kind in ('land','water'):
        vertices,faces=read_mesh(context['meshes'][kind])
        if not len(vertices):continue
        normal=np.zeros_like(vertices)
        triangles=vertices[faces];face_normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        for corner in range(3):np.add.at(normal,faces[:,corner],face_normal)
        slopes=np.divide(-normal[:,:2],normal[:,2:3],out=np.zeros((len(vertices),2)),where=abs(normal[:,2:3])>1e-10)
        meshes.append(np.column_stack((vertices,slopes)))
    points=np.concatenate(meshes)
    low=points[:,:2].min(axis=0);high=points[:,:2].max(axis=0)
    edges=[];ring=[]
    for axis,value,reverse in [(1,low[1],False),(0,high[0],False),(1,high[1],True),(0,low[0],True)]:
        edge=points[abs(points[:,axis]-value)<.002]
        order=np.argsort(edge[:,1-axis]);edge=edge[order]
        unique=np.r_[True,np.diff(edge[:,1-axis])>.001];edge=edge[unique]
        if len(edge)<2:raise ValueError('Context outer boundary is not a supported rectangle')
        edges.append((axis,value,edge))
        ring.extend(edge[::-1,:2] if reverse else edge[:,:2])
    polygon=Polygon(ring)
    if not polygon.is_valid:raise ValueError('Context boundary topology invalid')
    def height(xy):
        clamped=np.clip(xy,low,high);out=np.empty(len(xy));distance=[]
        for axis,value,edge in edges:distance.append(abs(clamped[:,axis]-value))
        which=np.argmin(distance,axis=0)
        for index,(axis,value,edge) in enumerate(edges):
            chosen=which==index
            coordinate=clamped[chosen,1-axis]
            base=np.interp(coordinate,edge[:,1-axis],edge[:,2])
            gradient=np.column_stack([np.interp(coordinate,edge[:,1-axis],edge[:,component]) for component in (3,4)])
            out[chosen]=base+np.sum((xy[chosen]-clamped[chosen])*gradient,axis=1)
        return out
    return polygon,height,[float(low[0]),float(low[1]),float(high[0]),float(high[1])]

def coast(scene,bbox,domain,cache):
    query='[out:json][timeout:50];way["natural"="coastline"]('+','.join(map(str,[bbox[1],bbox[0],bbox[3],bbox[2]]))+');out geom;'
    errors=[]
    for endpoint in ('https://overpass-api.de/api/interpreter','https://overpass.private.coffee/api/interpreter'):
        try:
            path,metadata=cache.fetch(endpoint+'?'+urllib.parse.urlencode({'data':query}),max_bytes=16*1024**2)
            raw=json.loads(path.read_bytes())
            if raw.get('remark') or not isinstance(raw.get('elements'),list):raise ValueError('Incomplete coastline response')
            break
        except (OSError,ValueError,RuntimeError) as error:errors.append(str(error))
    else:raise ValueError('Distant coastline acquisition failed: '+'; '.join(errors))
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude']
    lines=[LineString([local_point(p['lat'],p['lon'],lat,lon,digits=None)[:2] for p in way['geometry']]) for way in raw['elements'] if len(way.get('geometry',[]))>1 and way.get('tags',{}).get('natural')=='coastline']
    if not lines:
        return domain,Polygon(),path,{**metadata,'classification':'No coastline in complete query; terrestrial surface only, no marine plane inferred'}
    land,water,error=classify_coast(domain,lines)
    if error:raise ValueError('Distant coastline topology: '+error)
    return unary_union(land),unary_union(water),path,{**metadata,'classification':'Directed OSM coastline: land left, water right','license':'ODbL-1.0','attribution':'© OpenStreetMap contributors'}

def imagery(scene,bbox,land,cache):
    latitude,longitude=scene['origin']['latitude'],scene['origin']['longitude']
    scale=local_point(latitude+1,longitude+1,latitude,longitude,digits=None)
    geographic=shapely.transform(land,lambda xy:np.column_stack((longitude+xy[:,0]/scale[0],latitude+xy[:,1]/scale[1])))
    canvas=np.zeros((2048,2048,3),dtype=np.uint8);records=[];budget=RasterBudget(cache)
    west,south,east,north=bbox;mx=(west+east)/2;my=(south+north)/2
    for row,(bottom,top) in enumerate(((my,north),(south,my))):
        for col,(left,right) in enumerate(((west,mx),(mx,east))):
            bounds=[left,bottom,right,top];w,h,_=grid_dimensions(bounds,1024,10)
            if (w,h)!=(1024,1024):raise ValueError('Horizon imagery requires four 1024-square overview crops')
            required=geometry_mask([shapely.geometry.mapping(geographic)],out_shape=(h,w),transform=from_bounds(*bounds,w,h),invert=True,all_touched=True)
            if not required.any():continue
            print('Horizon imagery quadrant',row,col,'required pixels',int(required.sum()),flush=True)
            path,metadata=download_global('imagery',bounds,1024,cache,scene.get('raster_profile',{}).get('imagery_year'),required_mask=required,range_budget=budget,refinement_range_bytes=16*1024**2,appearance_fill_distance_m=250)
            rgb=np.asarray(Image.open(path).convert('RGB'));assert rgb.shape==(1024,1024,3)
            canvas[row*1024:(row+1)*1024,col*1024:(col+1)*1024]=rgb
            records.append({'row':row,'column':col,'metadata':metadata})
    visible=geometry_mask([shapely.geometry.mapping(geographic)],out_shape=(2048,2048),transform=from_bounds(*bbox,2048,2048),invert=True,all_touched=True)
    distance,nearest=distance_transform_edt(~visible,return_indices=True)
    padding=(~visible)&(distance<=16)
    canvas[padding]=canvas[nearest[0,padding],nearest[1,padding]]
    return canvas,{'quadrants':records,'range_budget':budget.summary(),'padding_pixels':int(padding.sum()),
        'outside_land_rgb':'Nearest observed land texels pad up to 16 excluded pixels for mip filtering. Padding is outside mapped land geometry and carries no geographic imagery claim; remaining excluded pixels are black.'}

def prepare(scene_path,output,elevation_path=None,cache_gib=2):
    scene=json.loads(Path(scene_path).read_bytes());origin=scene['origin'];context=scene['surroundings']
    if origin.get('vertical_datum')!=DATUM:raise ValueError('Horizon vertical alignment currently requires an EGM2008 core; regional-datum transforms are pending')
    if elevation_path is None:elevation_path,_=acquire(scene_path,cache_gib=cache_gib)
    evidence=json.loads(Path(elevation_path).read_bytes());source=ROOT/evidence['artifact']['file']
    if digest(source)!=evidence['artifact']['sha256'] or evidence['vertical_datum']!=DATUM or any(evidence[k]!=origin[k] for k in ('latitude','longitude')):raise ValueError('Horizon evidence identity or origin mismatch')
    with np.load(source) as values:z=values['elevation_egm2008_m']
    bbox=evidence['bounds_lon_lat'];west,south,east,north=bbox;h,w=z.shape
    sw=local_point(south,west,origin['latitude'],origin['longitude'],digits=None);ne=local_point(north,east,origin['latitude'],origin['longitude'],digits=None)
    dx=(ne[0]-sw[0])/w;dy=(ne[1]-sw[1])/h
    field={'width':w,'height':h,'west_m':sw[0]+dx/2,'east_m':ne[0]-dx/2,'south_m':sw[1]+dy/2,'north_m':ne[1]-dy/2,'heights_m':z.ravel()}
    domain=box(field['west_m'],field['south_m'],field['east_m'],field['north_m'])
    inner,boundary_height,bounds=context_boundary(context)
    if not domain.covers(inner.buffer(2000)):raise ValueError('Horizon must extend at least 2 km outside current surroundings')
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3))
    try:
        land,water,coast_path,coast_record=coast(scene,bbox,domain,cache)
        if not water.is_empty and np.any(z<-100):raise ValueError('Review below-sea-level land before publishing horizon marine classification')
        rgb,image_record=imagery(scene,bbox,land,cache)
        key=hashlib.sha256((digest(scene_path)+digest(elevation_path)+coast_record['sha256']+hashlib.sha256(rgb.tobytes()).hexdigest()+json.dumps(image_record,sort_keys=True)+digest(__file__)).encode()).hexdigest()[:20]
        folder=ROOT/'data/horizon'/key;folder.mkdir(parents=True,exist_ok=True)
        image=folder/'imagery.png';Image.fromarray(rgb).save(image)
        coastline=folder/'coastline.json';coastline.write_bytes(coast_path.read_bytes())
        meshes={};audits={}
        for kind,geometry,spacing in [('land',land,250),('water',water,1000)]:
            ring=geometry.difference(inner);vertices,faces=triangulate_context(ring,spacing)
            if len(vertices):
                distance=np.maximum.reduce([bounds[0]-vertices[:,0],vertices[:,0]-bounds[2],bounds[1]-vertices[:,1],vertices[:,1]-bounds[3],np.zeros(len(vertices))])
                blend=np.clip(distance/1000,0,1);blend=blend*blend*(3-2*blend)
                target=(terrain_heights(field,vertices) if kind=='land' else np.zeros(len(vertices)))-origin['altitude_m']-curvature(vertices,origin['latitude'])
                old=boundary_height(vertices[:,:2]);vertices[:,2]=old*(1-blend)+target*blend
                seam=distance<.002;error=float(abs(vertices[seam,2]-old[seam]).max()) if seam.any() else 0
                if kind=='water' and seam.any() and np.max(abs(old[seam]-target[seam]))>.1:raise ValueError('Marine seam differs from existing context; explicit water-level alignment required')
                if error>.002:raise ValueError('Horizon seam height mismatch')
            else:error=0
            meshes[kind]=save_mesh(folder/(kind+'.bin'),vertices,faces,np.zeros(len(vertices)))
            audits[kind]={'seam_height_error_m':error,'display_grid_spacing_m':spacing,'mapped_area_m2':ring.area}
        spec={'schema_version':1,'display_only':True,'latitude':origin['latitude'],'longitude':origin['longitude'],'origin_altitude_m':origin['altitude_m'],
            'vertical_datum':DATUM,'radius_m':evidence['radius_m'],'inner_bounds_m':bounds,'join_width_m':1000,
            'imagery_file':image.relative_to(ROOT).as_posix(),'imagery_sha256':digest(image),'imagery_extent_m':{'west_m':sw[0],'east_m':ne[0],'south_m':sw[1],'north_m':ne[1]},
            'meshes':meshes,'source_context_mesh_sha256':{kind:context['meshes'][kind]['sha256'] for kind in ('land','water')},'source_context_imagery_sha256':context['imagery_sha256'],
            'source':{'elevation':evidence,'elevation_metadata_sha256':digest(elevation_path),'coastline':coast_record,'coastline_file':coastline.relative_to(ROOT).as_posix(),'imagery':image_record,'generator_sha256':digest(__file__)},
            'audit':audits,'limitations':['Distant display only; collision, navigation, sensor truth and target domain remain bounded by the detailed scene.',
                'Legacy local east/north approximation with directional WGS84 second-order curvature; not an ellipsoidal geodetic world mesh.',
                'The first kilometre outside context interpolates its boundary into the coarser source; this is display seam alignment, not new elevation evidence.',
                'Satellite composite may mix seasons and dates. Open regional provider discovery is incomplete.','Marine level is the source zero-height approximation, with no new tidal datum or far-field hydrodynamics.']}
        (folder/'manifest.json').write_text(json.dumps(spec,indent=2));scene['distant_horizon']=spec
        temporary=Path(output).with_suffix('.horizon.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));temporary.replace(output)
        print(json.dumps({'output':str(output),'horizon':str(folder),'meshes':meshes,'imagery_range_bytes':image_record['range_budget']['unique_range_bytes']},indent=2),flush=True)
        return scene
    finally:cache.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--elevation',type=Path);parser.add_argument('--cache-gib',type=float,default=2);args=parser.parse_args()
    prepare(args.scene,args.output,args.elevation,args.cache_gib)
