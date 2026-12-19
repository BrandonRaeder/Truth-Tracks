"""Original MIT. Opt-in source-tagged pedestrian appearance, never traffic roads.

Known concrete/asphalt linear footways only, clipped to the selected actual
grid and existing solids/water/pavement. Widths without tags are labelled priors.
"""
import argparse,copy,hashlib,json,math,os,sys
from collections import Counter
from pathlib import Path
from context_budget_v1 import HARD_CONTEXT_BYTES
import numpy as np
import shapely
from shapely.geometry import LineString,Polygon,box
from shapely.geometry.polygon import orient
from rasterio.features import rasterize,shapes as raster_shapes
from rasterio.transform import from_bounds
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
if str(ROOT/'tools') not in sys.path:sys.path.append(str(ROOT/'tools'))
from prepare_scene import local_point,number,from_xml
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight
from prepare_surface_mask import ground_exclusions
from generate_road_surfaces import polygons
from urban_paving import _non_ground

MODEL='mapped_linear_footways_v1'
MATERIALS={role:dict(path='/Game/Materials/M_Surface_'+role+'.M_Surface_'+role,file='Content/Materials/M_Surface_'+role+'.uasset') for role in ('concrete','asphalt')}


def need(ok,message):
    if not ok:raise ValueError(message)


def path(value):
    p=Path(os.path.abspath(value if Path(value).is_absolute() else ROOT/value))
    need(p.is_relative_to(ROOT),'Path leaves project');return p


def sha(p):return hashlib.sha256(path(p).read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def receipt(value,expected=None,limit=128*1024**2):
    p=path(value);need(p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized input: '+str(value))
    h=sha(p);need(expected is None or h==expected,'Input hash changed: '+str(value));return dict(file=p.relative_to(ROOT).as_posix(),sha256=h,bytes=p.stat().st_size)


def retained_source(scene):
    # Paving raw is explicitly tied to this origin and can survive an evicted
    # historical scene cache. Never claim that it is that older source extract.
    evidence=scene.get('ground_surface_evidence',{}).get('source')
    original=scene.get('source',{})
    if isinstance(evidence,dict) and evidence.get('origin') and evidence.get('file'):
        need(all(abs(evidence['origin'][k]-scene['origin'][k])<1e-9 for k in ('latitude','longitude')),'Retained paving origin mismatch')
        ref=receipt(evidence['file'],evidence['sha256'],32*1024**2);basis='retained_origin_bound_paving_extract';terms=copy.deepcopy(evidence)
    else:
        ref=receipt(original['raw_file'],original['raw_sha256'],32*1024**2);basis='retained_original_core_extract';terms=copy.deepcopy(original)
    payload=path(ref['file']).read_bytes();raw=from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    need(isinstance(raw.get('elements'),list) and not raw.get('remark') and len(raw['elements'])<=200000,'Incomplete/oversized mapped source')
    return raw,dict(**ref,basis=basis,provider=terms.get('provider','OpenStreetMap contributors'),license=terms.get('license','ODbL-1.0'),attribution_url=terms.get('attribution_url','https://www.openstreetmap.org/copyright'),origin={k:scene['origin'][k] for k in ('latitude','longitude')})


def selection(raw,origin,bounds,max_ways=512):
    rows=[];held=Counter();seen=set()
    for e in sorted(raw['elements'],key=lambda e:(e.get('type',''),int(e.get('id',0)))):
        tags=e.get('tags',{});identity='osm_'+e.get('type','')+'_'+str(e.get('id'))
        if e.get('type')!='way' or tags.get('highway')!='footway':continue
        need(identity not in seen,'Duplicate source way');seen.add(identity)
        if any(k in tags for k in ('construction','disused','abandoned','demolished','proposed','razed','planned')) or any(k.startswith(('construction:','disused:','abandoned:','demolished:','proposed:','razed:')) for k in tags):held['lifecycle_disabled']+=1;continue
        if _non_ground(tags) or tags.get('embankment')=='yes' or tags.get('bridge:support') or tags.get('raised')=='yes' or tags.get('kerb')=='raised' or number(tags.get('kerb:height'),0)>0:held['non_ground_or_raised']+=1;continue
        if tags.get('footway') not in (None,'sidewalk') or tags.get('crossing') not in (None,'no'):held['crossing_or_special_footway']+=1;continue
        if tags.get('area')=='yes' or tags.get('area:highway'):held['area_not_linear']+=1;continue
        role=tags.get('surface')
        if role not in MATERIALS:held['unknown_or_unsupported_surface']+=1;continue
        geom=e.get('geometry',[])
        if len(geom)<2 or len(geom)>20000:held['missing_or_oversized_geometry']+=1;continue
        points=[local_point(p['lat'],p['lon'],origin['latitude'],origin['longitude'],digits=None)[:2] for p in geom]
        need(np.isfinite(points).all(),'Nonfinite mapped geometry')
        line=LineString(points).intersection(bounds)
        if line.is_empty or line.length<.25:continue
        width=number(tags['width'],math.nan) if 'width' in tags else 1.5
        if not math.isfinite(width) or not .6<=width<=4:held['unsupported_mapped_width']+=1;continue
        if len(rows)>=max_ways:held['source_way_budget']+=1;continue
        rows.append(dict(id=identity,tags=copy.deepcopy(tags),points=points,material=role,width_m=width,width_basis='mapped_width' if 'width' in tags else 'bounded1.5m_geometry_prior',shape=line.buffer(width/2,cap_style='flat',join_style='round').intersection(bounds)))
    return rows,held


def exclusions(scene,terrain,regenerate_masks=False):
    shapes=ground_exclusions(scene);dependencies=[]
    features=scene.get('surroundings',{}).get('features')
    if features:
        ref=receipt(features['file'],features['sha256'],HARD_CONTEXT_BYTES);dependencies.append(ref);context=json.loads(path(ref['file']).read_bytes())
        # Raised/roof-only structures are conservatively excluded too. Missing
        # minimum clearance is not permission to put a path underneath them.
        for b in context['buildings']:
            rings=b['wall_rings'];p=Polygon([v[:2] for v in rings[0]],[[v[:2] for v in ring] for ring in rings[1:]])
            need(p.is_valid,'Invalid context building');shapes.append(p.buffer(.5))
        for tree in context.get('trees',[]):
            e,n=tree['position'][:2];radius=max(.3,.025*float(tree['height_m']))
            if terrain['west_m']-radius<=e<=terrain['east_m']+radius and terrain['south_m']-radius<=n<=terrain['north_m']+radius:
                shapes.append(shapely.Point(e,n).buffer(radius))
    w,h=terrain['width'],terrain['height'];dx=(terrain['east_m']-terrain['west_m'])/(w-1);dy=(terrain['north_m']-terrain['south_m'])/(h-1)
    water=scene.get('water_surfaces',{});blocked_quads=np.zeros((h-1,w-1),dtype='uint8')
    for start,count in water.get('terrain_quad_exclusions',{}).get('runs',[]):
        need(0<=start and 0<=count and start+count<=(w-1)*(h-1),'Invalid excluded quad run');blocked_quads.flat[start:start+count]=1
    for cut in water.get('terrain_shore_cuts',{}).get('cuts',[]):
        index=int(cut['quad']);need(0<=index<blocked_quads.size,'Invalid shore quad');blocked_quads.flat[index]=1
    transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],w-1,h-1)
    for geometry,value in raster_shapes(blocked_quads,mask=blocked_quads.astype(bool),transform=transform):
        if value:shapes.append(shapely.geometry.shape(geometry))
    # Existing collision-free visual grass is not reclassified/removed. Keep a
    # modest stem prior clearance, while allowing a path beneath crown branches.
    for t in scene.get('vegetation',{}).get('instances',[]):
        from shapely.geometry import Point
        shapes.append(Point(t['position'][:2]).buffer(max(.3,.025*float(t['height_m']))))
    def woody(position,radius):
        if terrain['west_m']-5<=position[0]<=terrain['east_m']+5 and terrain['south_m']-5<=position[1]<=terrain['north_m']+5:
            need(math.isfinite(radius) and 0<radius<=5,'Unsupported woody footprint')
            shapes.append(shapely.Point(position[:2]).buffer(radius+.15)) # includes <=5cm current shrub tip sway plus10cm margin
    for item in scene.get('shrubs',{}).get('instances',[]):woody(item['position_enu_m'],float(item['footprint_radius_m']))
    for item in scene.get('deadwood',{}).get('instances',[]):
        p=Polygon(item['footprint_enu_m']);need(p.is_valid,'Invalid woody prop footprint');shapes.append(p.buffer(.15))
    under=None if regenerate_masks else scene.get('surroundings',{}).get('features',{}).get('understory')
    if under:
        ref=receipt(under['file'],under['sha256'],48*1024**2);dependencies.append(ref);layer=json.loads(path(ref['file']).read_bytes());version=layer['schema_version']
        catalog_file='data/assets/shrub_catalog.json' if version==1 else 'data/assets/understory_catalog.json';dependencies.append(receipt(catalog_file,layer['asset_catalog_sha256']));catalog=json.loads(path(catalog_file).read_bytes())
        for item in layer['instances']:
            if version==3:
                need(len(item)==10,'Unsupported packed understory row');variant=int(item[4]);scale=float(item[5]);need(0<=variant<len(catalog) and .1<=scale<=3,'Invalid understory geometry')
                woody(item[1:4],float(catalog[variant]['footprint_radius_m'])*scale+.05)
            else:woody(item['position_enu_m'],float(item['footprint_radius_m']))
    # Avoid duplicate coplanar paving and do not add a solid visual path through
    # existing grass candidates. Preserve all original masks/grass instances.
    # One source texel of dilation conservatively covers bilinear influence.
    ground=scene.get('ground_materials',{})
    raster_blocks=[]
    urban=ground.get('urban_paving')
    if urban:raster_blocks.append((urban['mask_file'],urban['sha256'],urban['extent_m'],'urban_paving'))
    if not regenerate_masks and ground.get('mask_file'):
        raster_blocks.append((ground['mask_file'],ground['mask_sha256'],ground['extent_m'],'grass'))
    fg=scene.get('surroundings',{}).get('features',{}).get('forest_grass',{}).get('fields',{}).get('core')
    if not regenerate_masks and fg:raster_blocks.append((fg['mask']['file'],fg['mask']['sha256'],fg['extent_m'],'forest_grass'))
    for filename,expected,extent,kind in raster_blocks:
        dependencies.append(receipt(filename,expected,32*1024**2));im=np.asarray(Image.open(path(filename)))
        if kind=='urban_paving':active=im[:,:,3]>0
        elif kind=='grass':active=im[:,:,0]>0
        else:active=im>0 if im.ndim==2 else im[:,:,0]>0
        active=binary_dilation(active,structure=np.ones((3,3),bool))
        transform=from_bounds(extent['west_m'],extent['south_m'],extent['east_m'],extent['north_m'],active.shape[1],active.shape[0])
        for geometry,value in raster_shapes(active.astype('uint8'),mask=active,transform=transform):
            if value:shapes.append(shapely.geometry.shape(geometry))
    return shapely.union_all(shapes),dependencies


def terrain_mesh(shape,terrain,height,*,max_slope=.35,offset_m=.015,max_triangles=100000,terrain_mode='runtime'):
    """Intersect with each actual runtime-grid triangle; not DEM re-draping.

    Reuses the source grid's RenderedHeight diagonal and shared polygon iterator.
    Every output triangle lies inside one source triangle, giving exact affine
    support over its whole area before the declared small visual offset.
    """
    out={'vertices':[],'triangles':[]};held=Counter()
    if shape.is_empty:return out,held
    w,h=terrain['width'],terrain['height'];west,east,south,north=[terrain[k] for k in ('west_m','east_m','south_m','north_m')];dx=(east-west)/(w-1);dy=(north-south)/(h-1)
    minx,miny,maxx,maxy=shape.bounds;x0=max(0,int(math.floor((minx-west)/dx)));x1=min(w-1,int(math.ceil((maxx-west)/dx)));y0=max(0,int(math.floor((north-maxy)/dy)));y1=min(h-1,int(math.ceil((north-miny)/dy)))
    if x0>=x1 or y0>=y1:return out,held
    mask=rasterize([(shape,1)],out_shape=(y1-y0,x1-x0),transform=from_bounds(west+x0*dx,north-y1*dy,west+x1*dx,north-y0*dy,x1-x0,y1-y0),all_touched=True,fill=0,dtype='uint8')
    yi,xi=np.nonzero(mask);xi+=x0;yi+=y0;xx=west+xi*dx;yy=north-yi*dy
    a=np.column_stack((xx,yy));b=a+[dx,0];c=a+[0,-dy];d=a+[dx,-dy]
    need(terrain_mode in ('runtime','native'),'Unsupported actual terrain mode')
    source=np.concatenate((np.stack((a,d,b),axis=1),np.stack((a,c,d),axis=1))) if terrain_mode=='native' else np.concatenate((np.stack((a,c,b),axis=1),np.stack((b,c,d),axis=1)))
    pieces=shapely.intersection(shapely.polygons(source),shape)
    for piece in pieces:
        for polygon in polygons(piece):
            if polygon.area<1e-7:continue
            for tri in shapely.constrained_delaunay_triangles(polygon).geoms:
                xy=np.asarray(orient(tri,1).exterior.coords)[:3];a,b=xy[1]-xy[0],xy[2]-xy[0];area=(a[0]*b[1]-a[1]*b[0])*.5
                # UE's centimetre-space GetSafeNormal uses squared-cross
                # tolerance float32(1e-8). Keep a stronger positive area bound
                # instead of admitting micrometre overlay ears that normalize
                # to zero in the actual native mesh builder.
                if area<1e-8:
                    held['render_degenerate_triangles']+=1;held['render_degenerate_omitted_area_m2']+=float(area);continue
                z=height.height(xy);need(np.isfinite(z).all(),'Nonfinite displayed support')
                gradient=np.linalg.solve(np.column_stack((xy[1]-xy[0],xy[2]-xy[0])).T,z[1:]-z[0])
                if np.linalg.norm(gradient)>max_slope:held['steep_source_triangle']+=1;continue
                if len(out['triangles'])//3>=max_triangles:raise OverflowError('Triangle budget holds complete source way')
                start=len(out['vertices']);out['vertices'].extend(np.column_stack((xy,z+offset_m)).tolist());out['triangles'].extend((start,start+1,start+2))
    return out,held


def prepare(scene_file,output_dir,*,max_ways=512,max_triangles=100000,publish_data=False,regenerate_masks=False,terrain_mode='runtime',native_support=None):
    need(1<=max_ways<=512 and 1<=max_triangles<=150000,'Bounded way/triangle budget required')
    parent=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes());need('pedestrian_surfaces' not in scene,'Pedestrian appearance already prepared')
    folder=path(output_dir);need(not folder.exists() and folder.resolve().is_relative_to(ROOT),'Fresh project output required')
    source_terrain=render_terrain(scene);terrain=source_terrain;native_receipt=None;hidden=None
    need(terrain_mode in ('runtime','native'),'Unsupported actual terrain mode')
    if terrain_mode=='native':
        from native_footway_support import validate
        need(native_support is not None,'Native mode requires actual saved editor Landscape readback')
        need('ground_albedo' not in scene,'Declared ground-albedo profile currently requires runtime terrain; preserve it and hold native preparation')
        need(not scene.get('water_surfaces',{}).get('terrain_shore_cuts',{}).get('cuts'),'Native terrain does not admit marine shore-cut topology')
        terrain,height,hidden,native_receipt=validate(source_terrain,native_support)
    else:
        need(native_support is None,'Runtime mode must not claim native support')
        height=RenderedHeight(terrain,native=False)
    need(2<=terrain['width']<=2048 and 2<=terrain['height']<=2048,'Displayed grid outside bounded scope')
    bounds=box(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m']);raw,source=retained_source(scene);rows,held=selection(raw,scene['origin'],bounds,max_ways)
    blocked,dependencies=exclusions(scene,source_terrain,regenerate_masks)
    if hidden is not None and hidden.any():
        # Conservatively omit a whole native quad if any mip0 visibility node
        # is hidden; source runtime water-quad indices are never reinterpreted.
        mask=(hidden[:-1,:-1]>0)|(hidden[1:,:-1]>0)|(hidden[:-1,1:]>0)|(hidden[1:,1:]>0)
        transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],terrain['width']-1,terrain['height']-1)
        holes=[shapely.geometry.shape(g) for g,v in raster_shapes(mask.astype('u1'),mask=mask,transform=transform) if v]
        blocked=shapely.union_all([blocked,*holes])
    blocked=blocked.buffer(.000002);block_parts=list(polygons(blocked));block_index=shapely.STRtree(block_parts);meshes={r:dict(vertices=[],triangles=[]) for r in MATERIALS};admitted=[];occupied=[];total=0
    for number_row,row in enumerate(rows):
        if number_row%50==0:print('FOOTWAYS '+str(number_row)+'/'+str(len(rows))+' triangles='+str(total),flush=True)
        neighbors=block_index.query(row['shape'],predicate='intersects')
        shape=shapely.difference(row['shape'],shapely.union_all([block_parts[i] for i in neighbors]),grid_size=.000001) if len(neighbors) else row['shape']
        if occupied:
            neighbors=shapely.STRtree(occupied).query(shape,predicate='intersects')
            if len(neighbors):shape=shapely.difference(shape,shapely.union_all([occupied[i] for i in neighbors]).buffer(.000002),grid_size=.000001)
        try:mesh,reasons=terrain_mesh(shape,terrain,height,max_triangles=max_triangles-total,terrain_mode=terrain_mode)
        except OverflowError:held['triangle_budget_complete_way']+=1;continue
        held.update(reasons)
        if not mesh['triangles']:held['fully_excluded_or_steep']+=1;continue
        target=meshes[row['material']];start=len(target['vertices']);target['vertices'].extend(mesh['vertices']);target['triangles'].extend(i+start for i in mesh['triangles']);total+=len(mesh['triangles'])//3
        tri=np.asarray(mesh['vertices'])[np.asarray(mesh['triangles']).reshape(-1,3),:2];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];area=float(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])*.5)
        # Occupancy may conservatively include steep pieces held by this way;
        # it must not accumulate every source-grid vertex in a global union.
        occupied.append(shape)
        admitted.append({k:v for k,v in row.items() if k!='shape'}|dict(output_triangles=len(mesh['triangles'])//3,area_m2=area))
    materials={role:{**ref,'sha256':receipt(ref['file'])['sha256']} for role,ref in MATERIALS.items()}
    support=dict(terrain_mode=terrain_mode,grid_width=terrain['width'],grid_height=terrain['height'],grid_encoding='little_endian_float32_centimetres',grid_sha256=hashlib.sha256((np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])*100).astype('<f4').tobytes()).hexdigest(),extent_m={k:terrain[k] for k in ('west_m','east_m','south_m','north_m')},visual_offset_m=.015,max_slope=.35)
    if native_receipt:support['native_landscape']=native_receipt
    payload=dict(schema_version=1,model=MODEL,parent_scene=parent,source=source,support=support,materials=materials,meshes=meshes,admitted_ways=admitted,held=dict(held),dependencies=dependencies,producer=receipt(__file__),scope='Static pedestrian appearance only. No traffic/contact-road/crowd-route changes; mapped line/material observations, inferred missing widths and small visual offset; not surveyed kerbs or accessible-path engineering.')
    data=canonical(payload)+b'\n';need(len(data)<=48*1024**2,'Pedestrian payload exceeds48MiB');digest=hashlib.sha256(data).hexdigest();destination='data/pedestrian_surfaces/'+digest[:24]+'.json'
    folder.mkdir(parents=True);staged=folder/'pedestrian_surfaces.json';staged.write_bytes(data)
    if publish_data:
        target=path(destination);target.parent.mkdir(parents=True,exist_ok=True);need(not target.exists() or target.read_bytes()==data,'Immutable output collision')
        if not target.exists():target.write_bytes(data)
    before=copy.deepcopy(scene);scene['pedestrian_surfaces']=dict(schema_version=1,model=MODEL,terrain_mode=terrain_mode,file=destination,sha256=digest,bytes=len(data),ways=len(admitted),triangles=total)
    need({k:v for k,v in scene.items() if k!='pedestrian_surfaces'}==before,'Original scene changed')
    target=folder/'scene.json';target.write_bytes(canonical(scene)+b'\n');need(receipt(parent['file'])==parent,'Parent scene changed during preparation')
    report=dict(passed=True,native_ready=publish_data,scene=receipt(target),payload=receipt(staged),destination=destination,source=source,ways=len(admitted),triangles=total,held=dict(held),input_fields_preserved=True)
    (folder/'preparation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('--output-dir',required=True);p.add_argument('--max-ways',type=int,default=512);p.add_argument('--max-triangles',type=int,default=100000);p.add_argument('--publish-data',action='store_true');p.add_argument('--terrain-mode',choices=('runtime','native'),default='runtime');p.add_argument('--native-support');a=p.parse_args();print(json.dumps(prepare(a.scene,a.output_dir,max_ways=a.max_ways,max_triangles=a.max_triangles,publish_data=a.publish_data,terrain_mode=a.terrain_mode,native_support=a.native_support)))
