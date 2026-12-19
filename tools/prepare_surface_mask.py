"""Classify near-field ground materials from explicit OSM and WorldCover evidence.

Unknown/built-up/cropland/water/snow retain imagery; bare cover does not imply
sand. Regional ecology and detailed urban ground segmentation remain pending.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import numpy as np
import shapely
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, LineString, Point

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())

def vegetation_proxy(scene):
    """Read validated matching evidence; never silently use a stale mosaic."""
    spec=scene.get('vegetation_evidence')
    if not spec or spec.get('status')!='ready':return None
    source=spec['source']
    if source['rgb_sha256']!=scene['terrain']['imagery_source']['sha256']:
        reference=spec.get('reference_imagery')
        if not reference or reference['sha256']!=source['rgb_sha256']:raise ValueError('Vegetation evidence does not match scene imagery or an explicit retained reference')
        if any(abs(reference[k]-scene['origin'][k])>1e-8 for k in ('latitude','longitude')) or reference['extent_m']!=spec['extent_m']:
            raise ValueError('Independent vegetation reference does not share the scene coordinate frame')
        if hashlib.sha256((ROOT/reference['file']).read_bytes()).hexdigest()!=reference['sha256']:
            raise ValueError('Independent vegetation RGB reference hash mismatch')
    payload=(ROOT/spec['file']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=spec['sha256']:raise ValueError('Vegetation evidence hash mismatch')
    from prepare_vegetation_evidence import ratio
    with np.load(io.BytesIO(payload),allow_pickle=False) as data:
        red=data['red'];nir=data['nir'];valid=data['valid']
        shape=(spec['height'],spec['width'])
        if red.shape!=shape or nir.shape!=shape or valid.shape!=shape:raise ValueError('Vegetation evidence dimensions mismatch')
        # A conservative DN threshold limits dark-shadow instability. This is
        # an inference prior, not a species/grass classifier or calibrated NDVI.
        confident=valid & (nir>=48) & (red.astype(float)+nir>=64) & (ratio(red,nir)>=.3)
    return {'confidence':confident.astype(float),'extent_m':spec['extent_m']}

def sample_proxy(evidence,east,north):
    """Bilinear pixel-centre sampling in the same local rectangle as imagery."""
    data=evidence['confidence'];extent=evidence['extent_m'];height,width=data.shape
    x=(east-extent['west_m'])/(extent['east_m']-extent['west_m'])*width-.5
    y=(extent['north_m']-north)/(extent['north_m']-extent['south_m'])*height-.5
    inside=(x[None,:]>=-.5)&(x[None,:]<=width-.5)&(y[:,None]>=-.5)&(y[:,None]<=height-.5)
    x=np.clip(x,0,width-1);y=np.clip(y,0,height-1)
    ix=np.minimum(x.astype(int),width-2);iy=np.minimum(y.astype(int),height-2);fx=x-ix;fy=y-iy
    top=data[iy[:,None],ix[None,:]]*(1-fx)+data[iy[:,None],ix[None,:]+1]*fx
    bottom=data[iy[:,None]+1,ix[None,:]]*(1-fx)+data[iy[:,None]+1,ix[None,:]+1]*fx
    return (top*(1-fy[:,None])+bottom*fy[:,None])*inside

def ground_exclusions(scene):
    shapes=[Polygon([p[:2] for p in b['footprint']]).buffer(.5) for b in scene.get('buildings',[])]
    for name in ('asphalt','sidewalk'):
        mesh=scene.get('road_surfaces',{}).get(name,{})
        if mesh.get('vertices'):
            vertices=np.asarray(mesh['vertices']);faces=np.asarray(mesh['triangles']).reshape(-1,3)
            shapes.append(shapely.union_all(shapely.polygons(vertices[faces,:2])))
    if not scene.get('road_surfaces'):
        shapes += [LineString([p[:2] for p in road['points']]).buffer(road['width_m']/2+2) for road in scene.get('roads',[])]
    coastal_ids={f['id'] for f in scene.get('coastal_surface',{}).get('mapped_features',[])}
    intertidal=shapely.union_all([Polygon([p[:2] for p in item['footprint']]) for item in scene.get('landcover',[]) if item.get('id') in coastal_ids])
    shapes += [Polygon([p[:2] for p in ring]).buffer(.5).difference(intertidal) for ring in scene.get('coast',{}).get('water_polygons',[])]
    regions=[r for b in scene.get('inland_water',{}).get('bodies',[]) for r in b.get('regions',[])]
    islands=shapely.union_all([Polygon(hole) for r in regions for hole in r['holes']])
    shapes += [Polygon(r['exterior'],r['holes']).buffer(.5) for r in regions]
    # Preserve explicit islands even when an outer way also carries water tags.
    shapes += [Polygon([p[:2] for p in item['footprint']]).buffer(.5).difference(islands)
               for item in scene.get('landcover',[])
               if item.get('tags',{}).get('natural')=='water' or item.get('tags',{}).get('waterway')=='riverbank']
    from pedestrian_surface_exclusions import ground_polygons
    shapes += ground_polygons(scene)
    return [s for s in shapes if not s.is_empty and s.is_valid]

def soften(values):
    kernel=np.exp(-.5*(np.arange(-2,3)/.65)**2);kernel/=kernel.sum()
    padded=np.pad(values,((2,2),(0,0)),mode='edge')
    result=sum(weight*padded[i:i+values.shape[0]] for i,weight in enumerate(kernel))
    padded=np.pad(result,((0,0),(2,2)),mode='edge')
    return sum(weight*padded[:,i:i+values.shape[1]] for i,weight in enumerate(kernel))

def classify(scene,classes,spacing_m=2.,evidence=None,return_inferred=False):
    if not math.isfinite(spacing_m) or spacing_m<=0:raise ValueError('Spacing must be positive and finite')
    terrain=scene['terrain'];cover=scene['landcover_raster']
    width=math.ceil((terrain['east_m']-terrain['west_m'])/spacing_m);height=math.ceil((terrain['north_m']-terrain['south_m'])/spacing_m)
    if width*height>4_000_000:raise ValueError('Surface mask exceeds current bounded preparation limit')
    east=terrain['west_m']+(np.arange(width)+.5)/width*(terrain['east_m']-terrain['west_m'])
    north=terrain['north_m']-(np.arange(height)+.5)/height*(terrain['north_m']-terrain['south_m'])
    x=np.floor((east-cover['west_m'])/(cover['east_m']-cover['west_m'])*classes.shape[1]).astype(int)
    y=np.floor((cover['north_m']-north)/(cover['north_m']-cover['south_m'])*classes.shape[0]).astype(int)
    inside=(x[None,:]>=0)&(x[None,:]<classes.shape[1])&(y[:,None]>=0)&(y[:,None]<classes.shape[0])
    values=classes[np.clip(y,0,classes.shape[0]-1)[:,None],np.clip(x,0,classes.shape[1]-1)[None,:]]
    role=np.zeros((height,width),dtype=np.uint8)
    role[inside & np.isin(values,[30,90])]=1 # Grassland and herbaceous wetland; crops and woody wetlands are distinct.
    role[inside & np.isin(values,[10,20,60])]=2 # Generic ground prior under tree/scrub/bare cover.
    inferred=np.zeros(role.shape,dtype=bool)
    if evidence is not None:
        # Only supplement the previously unknown built-up class. Forest,
        # cropland, water, snow and explicit OSM cover retain their semantics.
        inferred=inside & (values==50) & (sample_proxy(evidence,east,north)>=.8)
        role[inferred]=1
    shapes=[]
    # Lower priority forest/grass overrides precede explicit sand/beach.
    for item in scene.get('landcover',[]):
        tags=item.get('tags',{});kind=tags.get('natural');landuse=tags.get('landuse');code=0
        if kind in ('wood','scrub') or landuse=='forest':code=2
        if kind=='grassland' or landuse in ('grass','meadow','village_green'):code=1
        if kind=='wetland' and tags.get('wetland') in ('marsh','reedbed','saltmarsh','wet_meadow'):code=1
        if kind=='sand' or (kind=='beach' and tags.get('surface','sand')=='sand'):code=3
        if kind=='beach' and tags.get('surface') in ('gravel','fine_gravel','pebblestone','shingle'):code=4
        if kind=='beach' and tags.get('surface','sand') not in ('sand','gravel','fine_gravel','pebblestone','shingle'):code=255
        if code:
            polygon=Polygon([p[:2] for p in item['footprint']])
            if not polygon.is_valid:raise ValueError('Invalid mapped ground-material polygon')
            shapes.append((polygon,code))
    if shapes:
        shapes.sort(key=lambda item:item[1]>=3)
        mapped=rasterize(shapes,out_shape=role.shape,transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],width,height),fill=0,dtype=np.uint8)
        role[mapped>0]=mapped[mapped>0]
        role[mapped==255]=0
    mapped_receipt=None;mapped_blocked=None
    if scene.get('mapped_ground_surfaces') is not None:
        from mapped_ground_surfaces import overlay
        role,mapped_receipt,mapped_blocked=overlay(scene,role,terrain)
    transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],width,height)
    exclusions=ground_exclusions(scene)
    blocked=rasterize([(p,1) for p in exclusions],out_shape=role.shape,transform=transform,fill=0,dtype=np.uint8)>0 if exclusions else np.zeros(role.shape,dtype=bool)
    if mapped_blocked is not None:blocked |= mapped_blocked
    role[blocked]=0
    weights=np.stack([soften((role==k).astype(float)) for k in (1,2,3,4)],axis=2)
    weights[blocked]=0
    # Alpha is coverage, not opacity. Unknown material retains aerial imagery.
    # v2 retains legacy RGB/coverage packing. Gravel is the nonnegative
    # residual alpha-R-G-B; a material parameter gates it for old v1 masks.
    rgba=np.concatenate((weights[:,:,:3],weights.sum(axis=2,keepdims=True)),axis=2)
    image=np.rint(np.clip(rgba,0,1)*255).astype(np.uint8)
    counts={name:int(np.sum(role==i)) for i,name in enumerate(['unknown','grass','soil','sand','gravel'])}
    if evidence is not None:counts['inferred_urban_vegetation']=int(np.sum(inferred & (role==1)))
    if mapped_receipt is not None:
        counts['mapped_explicit_soft_proposal_pixels']=mapped_receipt['raster_proposals']['mapped_soft_pixels']
        counts['mapped_explicit_hard_proposal_pixels']=mapped_receipt['raster_proposals']['mapped_hard_pixels']
    if return_inferred:return image,counts,inferred & (role==1)
    return image,counts


def inspection_points(scene,image,natural=None):
    """Find reproducible unobstructed ground patches, not hand-placed city cameras."""
    terrain=scene['terrain'];height,width=image.shape[:2]
    transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],width,height)
    obstacles=[Polygon([p[:2] for p in b['footprint']]).buffer(6) for b in scene.get('buildings',[])]
    obstacles += [LineString([p[:2] for p in road['points']]).buffer(road['width_m']/2+3) for road in scene.get('roads',[])]
    obstacles += [Polygon([p[:2] for p in ring]).buffer(5) for ring in scene.get('coast',{}).get('water_polygons',[])]
    obstacles += [Point(tree['position'][:2]).buffer(2.5) for tree in scene.get('vegetation',{}).get('instances',[])]
    blocked=rasterize([(p,1) for p in obstacles if p.is_valid],out_shape=(height,width),transform=transform,fill=0,dtype=np.uint8) if obstacles else np.zeros((height,width),dtype=np.uint8)
    result={}
    from grass_coverage import compose
    grass=compose(image,natural)
    for channel,role in enumerate(('grass','soil','sand','gravel')):
        values=image[:,:,channel] if channel<3 else np.maximum(0,image[:,:,3].astype(int)-image[:,:,:3].astype(int).sum(axis=2))
        if channel==0:values=grass
        y,x=np.where((values>=254)&(blocked==0))
        if len(x)==0:continue
        east=terrain['west_m']+(x+.5)/width*(terrain['east_m']-terrain['west_m'])
        north=terrain['north_m']-(y+.5)/height*(terrain['north_m']-terrain['south_m'])
        if role=='grass' and 'heights_m' in terrain:
            # Match the renderer's gentle-slope intent with margin; a land-cover
            # grass pixel alone can lie on a slope where no clumps are allowed.
            from refine_terrain_surface import terrain_heights
            from grade_roads import render_terrain
            rendered=render_terrain(scene);xy=np.column_stack([east,north])
            dx=(terrain_heights(rendered,xy+[.25,0])-terrain_heights(rendered,xy-[.25,0]))/.5
            dy=(terrain_heights(rendered,xy+[0,.25])-terrain_heights(rendered,xy-[0,.25]))/.5
            suitable=dx*dx+dy*dy<.16
            east=east[suitable];north=north[suitable]
            if not len(east):continue
        i=np.argmin(east**2+north**2)
        result[role]=[float(east[i]),float(north[i]),0.]
    return result

def prepare(path,output=None):
    scene=json.loads(path.read_text());cover=scene['landcover_raster'];source=ROOT/cover['file'];payload=source.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=cover['source']['sha256']:raise ValueError('Land-cover source hash mismatch')
    evidence=vegetation_proxy(scene);spacing=1. if evidence is not None else 2.
    image,counts,inferred=classify(scene,np.asarray(Image.open(source)),spacing_m=spacing,evidence=evidence,return_inferred=True)
    digest=hashlib.sha256(image.tobytes()).hexdigest();target=ROOT/'data/rasters'/('surface_mask_'+digest[:16]+'.png')
    Image.fromarray(image).save(target)
    terrain=scene['terrain']
    scene['ground_materials']={'mask_file':target.relative_to(ROOT).as_posix(),'mask_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'mask_width':image.shape[1],'mask_height':image.shape[0],'extent_m':{k:terrain[k] for k in ('west_m','east_m','south_m','north_m')},'channels':{'r':'grass','g':'soil','b':'sand','a':'assigned coverage'},'source_landcover_sha256':cover['source']['sha256'],'source_osm_sha256':scene['source']['raw_sha256'],'class_pixels':counts,'transition_width_m':1.3,'palette':'Poly Haven CC0 surface palette v1','limitations':['WorldCover is 10 m; a 2 m output grid does not improve source resolution','Soil under trees/scrub/bare cover is a generic prior, not measured composition','Sand only on explicitly mapped sand/beach','Unknown urban ground, cropland, snow, water and other classes retain imagery','No grass blades, pebble geometry, relief displacement or regional palette selection yet']}
    ground=scene['ground_materials']
    ground['schema_version']=2
    if scene.get('mapped_ground_surfaces') is not None:
        from mapped_ground_surfaces import proposals
        ground['mapped_surface_coverage']=proposals(scene)[1]
    ground['wetland_policy']={'source':'WorldCover 2021 class 90 and explicit OSM marsh/reedbed/saltmarsh/wet_meadow',
        'appearance':'Herbaceous ground support with a separate wetland graminoid form. Woody swamp and mangrove are not converted into grass.',
        'limitations':'No inference of present-day flooding, water elevation, salinity, peat, species or seasonal moisture. Mapped open water, roads and buildings remain excluded.',
        'definition_url':'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf'}
    ground['channels']['gravel']='max(0, a-r-g-b), enabled only for v2 masks'
    ground['limitations'][2]='Explicit sand or inferred untagged beach uses sand; gravel/pebblestone/shingle beach tags use generic CC0 rounded-pebble material. Other mapped beach surfaces remain imagery.'
    if scene.get('coastal_surface'):
        ground['intertidal_cover_preserved']=scene['coastal_surface']['mapped_features']
        ground['limitations'].append('Mapped intertidal cover is retained over supported bathymetry; material palette is not a local sediment survey')
        coastal_ids={f['id'] for f in scene['coastal_surface']['mapped_features']}
        polygons=[Polygon([p[:2] for p in item['footprint']]) for item in scene.get('landcover',[]) if item['id'] in coastal_ids]
        if polygons:
            transform=from_bounds(terrain['west_m'],terrain['south_m'],terrain['east_m'],terrain['north_m'],image.shape[1],image.shape[0])
            wet=rasterize([(p,1) for p in polygons],out_shape=image.shape[:2],transform=transform,fill=0,dtype=np.uint8).astype(float)
            blocked=ground_exclusions(scene)
            if blocked:wet[rasterize([(p,1) for p in blocked],out_shape=wet.shape,transform=transform,fill=0,dtype=np.uint8)>0]=0
            wet=np.rint(soften(wet)*255).astype(np.uint8)
            wet_path=ROOT/'data/rasters'/('coastal_wetness_'+hashlib.sha256(wet.tobytes()).hexdigest()[:16]+'.png');Image.fromarray(wet).save(wet_path)
            ground['coastal_wetness']={'mask_file':wet_path.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(wet_path.read_bytes()).hexdigest(),
                'width':wet.shape[1],'height':wet.shape[0],'source':'Mapped coastal-cover footprints only; same extent as ground mask',
                'model':'Analytic water-plane wetness band: 0.30 m above to 0.20 m below the plane; artistic albedo/roughness response, no drying history or measured capillary transport'}
    ground.pop('transition_width_m')
    ground['transition_sigma_m']=.65*spacing
    ground['output_spacing_target_m']=spacing
    ground['mapped_obstacles_excluded']=True
    if evidence is not None:
        ground['vegetation_evidence_sha256']=scene['vegetation_evidence']['sha256']
        ground['urban_vegetation_inference']={'ratio_threshold':.3,'minimum_nir_dn':48,'minimum_red_plus_nir_dn':64,'minimum_interpolated_support':.8,
            'scope':'Vegetated ground prior only within WorldCover built-up cells; mapped buildings, pavement and coastal water excluded',
            'limitations':['NIR vegetation does not distinguish grass from tree canopies; grass-like ground is an inferred visual prior','Uncalibrated NAIP digital numbers; no physical vegetation index or seasonal/species claim']}
        ground['limitations'][0]='WorldCover remains 10m; matching NAIP red/NIR pixels supplement only unknown built-up vegetation at their recorded source resolution'
    from natural_surfaces import prepare_natural
    prepare_natural(scene,np.asarray(Image.open(source)),ROOT)
    natural_image=np.asarray(Image.open(ROOT/ground['natural_surfaces']['mask_file']).convert('RGBA'))
    ground['inspection_points']=inspection_points(scene,image,natural_image)
    if evidence is not None:
        inferred_image=np.zeros_like(image);inferred_image[:,:,0]=np.where(inferred,image[:,:,0],0)
        inferred_points=inspection_points(scene,inferred_image,natural_image)
        if 'grass' in inferred_points:
            ground['urban_vegetation_inspection_point']=inferred_points['grass']
            ground['inspection_points']['grass']=inferred_points['grass']
    from grass_appearance import prepare as prepare_grass_appearance
    prepare_grass_appearance(scene,ROOT)
    from grass_forms import prepare as prepare_grass_forms
    prepare_grass_forms(scene,ROOT)
    from forest_floor import prepare as prepare_forest_floor
    prepare_forest_floor(scene,ROOT)
    (output or path).write_text(json.dumps(scene,separators=(',',':')))
    return scene['ground_materials']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();print(json.dumps(prepare(a.scene,a.output)))
