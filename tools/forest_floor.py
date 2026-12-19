"""Bounded woodland floor appearance priors; not a litter/species survey.

The R channel is woodland support, G is an inferred needle fraction. Renderers
must additionally multiply support by their resolved SOIL weight (including
rock/snow priority). The field never changes terrain or semantic ground masks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon
from ecology import ClimateSampler, CanopySampler, ForestTypeSampler, forest_conifer_fraction, profile
from precipitation import PrecipitationSampler,habitat

ROOT=Path(__file__).resolve().parents[1]


def humid_prior(code):
    """Broad habitat appearance only; neither rainfall nor current soil water."""
    if code in (1,2):return .85
    if code in (14,15,16):return .8
    if code in (25,26,27,28):return .6
    if code in (8,9,10,11,12,13,17,18,19,20,21,22,23,24):return .35
    if code==3:return .25
    return 0.


def geographic_patch(lon,lat):
    """Continuous, deterministic 16 m-ish patches on a geographic lattice."""
    x=np.asarray(lon)*111320/16;y=np.asarray(lat)*110574/16
    ix=np.floor(x);iy=np.floor(y);u=x-ix;v=y-iy
    u=u*u*(3-2*u);v=v*v*(3-2*v)
    def noise(a,b):
        z=np.sin(a*127.1+b*311.7+941)*43758.5453
        return z-np.floor(z)
    return (1-v)*((1-u)*noise(ix,iy)+u*noise(ix+1,iy))+v*((1-u)*noise(ix,iy+1)+u*noise(ix+1,iy+1))


def verified_image(root, filename, digest):
    path=(root/filename).resolve()
    if not path.is_relative_to(root.resolve()/'data/rasters'):
        raise ValueError('Forest floor source must be a local raster')
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=digest:
        raise ValueError('Forest floor source hash mismatch')
    with Image.open(path) as image:
        return np.asarray(image).copy()


def prepare(scene,root=ROOT):
    ground=scene.get('ground_materials');cover=scene.get('landcover_raster')
    if not ground or not cover:return None
    extent=ground['extent_m'];west,east,south,north=(extent[k] for k in ('west_m','east_m','south_m','north_m'))
    if not all(math.isfinite(v) for v in (west,east,south,north)) or east<=west or north<=south:
        raise ValueError('Invalid forest floor extent')
    base=verified_image(root,ground['mask_file'],ground['mask_sha256'])
    if base.ndim!=3 or base.shape[2]!=4:raise ValueError('Expected RGBA ground mask')
    classes=verified_image(root,cover['file'],cover['source']['sha256'])
    if classes.ndim!=2:raise ValueError('Expected scalar land cover')
    natural=ground.get('natural_surfaces')
    if natural:
        overlay=verified_image(root,natural['mask_file'],natural['sha256'])
        if overlay.shape!=base.shape:raise ValueError('Natural and base mask grids must match')
    # Keep the authored field bounded regardless of requested scene size.
    w=max(1,min(512,math.ceil((east-west)/2)));h=max(1,min(512,math.ceil((north-south)/2)))
    x=west+(np.arange(w)+.5)/w*(east-west);y=north-(np.arange(h)+.5)/h*(north-south)
    cw=cover['east_m']-cover['west_m'];ch=cover['north_m']-cover['south_m']
    if not cw>0 or not ch>0:raise ValueError('Invalid land cover extent')
    cx=np.floor((x-cover['west_m'])/cw*classes.shape[1]).astype(int)
    cy=np.floor((cover['north_m']-y)/ch*classes.shape[0]).astype(int)
    inside=(cx[None,:]>=0)&(cx[None,:]<classes.shape[1])&(cy[:,None]>=0)&(cy[:,None]<classes.shape[0])
    sampled=np.where(inside,classes[np.clip(cy,0,classes.shape[0]-1)[:,None],np.clip(cx,0,classes.shape[1]-1)[None,:]],0)
    woodland=sampled==10
    # Only explicit woodland polygons supplement the satellite class. Scrub,
    # orchards, generic parks and isolated tree points do not imply forest floor.
    woods=[];leaf_types=[]
    for item in scene.get('landcover',[]):
        tags=item.get('tags',{})
        if tags.get('natural')!='wood' and tags.get('landuse')!='forest':continue
        polygon=Polygon([p[:2] for p in item['footprint']])
        if not polygon.is_valid or polygon.is_empty:continue
        woods.append((polygon,1))
        value={'broadleaved':1,'needleleaved':2,'mixed':3}.get(tags.get('leaf_type'))
        if value:leaf_types.append((polygon,value))
    transform=from_bounds(west,south,east,north,w,h)
    if woods:
        woodland|=rasterize(woods,out_shape=(h,w),transform=transform,fill=0,dtype='uint8')>0
    climate=ClimateSampler(scene['ecology']) if scene.get('ecology') else None
    leaves=ForestTypeSampler(scene['forest_type']) if scene.get('forest_type') else None
    canopy=CanopySampler(scene['canopy_evidence']) if scene.get('canopy_evidence') else None
    precipitation=PrecipitationSampler(scene['precipitation'],root) if scene.get('precipitation') else None
    latitude=scene['origin']['latitude'];longitude=scene['origin']['longitude']
    phi=math.radians(latitude);den=1-6.69437999014e-3*math.sin(phi)**2
    meridian=6378137*(1-6.69437999014e-3)/den**1.5;prime=6378137/math.sqrt(den)
    lats=latitude+y/meridian*180/math.pi;lons=longitude+x/(prime*math.cos(phi))*180/math.pi
    needle=np.full((h,w),.4);evidence=np.zeros((h,w),dtype=np.uint8);humid=np.zeros((h,w));canopy_valid=0;precip_valid=0
    # Sample the whole grid so the mixture remains continuous across feathered
    # support edges. Unknown climate uses the documented 40% fallback.
    polar_override=0
    if climate or leaves or precipitation:
        for j,lat in enumerate(lats):
            for i,lon in enumerate(lons):
                code,reason=climate.at(float(lon),float(lat)) if climate else (0,'unresolved')
                model=profile(code,float(lat))
                # A coarse polar climate cell says no inferred trees, not
                # "broadleaf forest". Explicit woodland evidence takes priority
                # here, using the cold-forest prior as vegetation generation
                # does for canopy-supported trees inside polar climate cells.
                if not model['trees']:
                    model=profile(27,float(lat));polar_override+=int(woodland[j,i])
                needle[j,i]=model['conifer_fraction']
                evidence[j,i]={'unresolved':0,'native_cell':1,'nearest_land_cell_within_2km':2}[reason]
                if leaves:
                    leaf=leaves.at(float(lon),float(lat));needle[j,i]=forest_conifer_fraction(leaf,needle[j,i])
                    if leaf in (1,2,3,4):evidence[j,i]=4
                height=canopy.at(float(lon),float(lat)) if canopy else None
                canopy_valid+=int(height is not None and woodland[j,i])
                shade=.5 if height is None else float(np.clip(height/25,0,1))
                annual,dry=precipitation.at(float(lon),float(lat)) if precipitation else (None,None)
                precip_valid+=int(annual is not None and woodland[j,i])
                humid[j,i]=habitat(annual,dry,humid_prior(code))*(.35+.65*shade)
    if leaf_types:
        # Conflicting overlapping tags are ambiguous, not last-feature wins.
        present=[rasterize([(p,1) for p,k in leaf_types if k==kind],out_shape=(h,w),transform=transform,fill=0,dtype='uint8')>0
                 if any(k==kind for _,k in leaf_types) else np.zeros((h,w),bool) for kind in (1,2,3)]
        broad,conifer,mixed=present;explicit=broad|conifer|mixed
        needle[broad&~conifer&~mixed]=0;needle[conifer&~broad&~mixed]=1
        needle[mixed|(broad&conifer)]=.5;evidence[explicit]=3
    # Support is smooth, but the final material must still apply soil/rock/snow
    # weights at its native sampling resolution. Do not bake a second soil
    # multiplier here, which would undesirably square transition weights.
    support=gaussian_filter(woodland.astype(float),sigma=.65,mode='nearest',truncate=3)
    humid*=.55+.45*geographic_patch(lons[None,:],lats[:,None])
    rgba=np.stack((np.rint(support*255).astype(np.uint8),np.rint(needle*255).astype(np.uint8),evidence,np.rint(humid*255).astype(np.uint8)),axis=2)
    target=root/'data/rasters'/('forest_floor_'+hashlib.sha256(rgba.tobytes()).hexdigest()[:16]+'.png')
    target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(rgba).save(target)
    result={'schema_version':2,'file':target.relative_to(root).as_posix(),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'width':w,'height':h,'extent_m':extent.copy(),'source_mask_sha256':ground['mask_sha256'],
        'source_landcover_sha256':cover['source']['sha256'],'source_osm_sha256':scene['source']['raw_sha256'],
        'channels':{'r':'woodland support; MUST multiply by resolved soil weight','g':'needle fraction; linear UNORM','b':'0 unresolved, 1 native climate, 2 nearby climate, 3 explicit OSM leaf type, 4 CGLS forest type','a':'humid habitat appearance strength; linear UNORM, NOT measured moisture'},
        'woodland_pixels':int(woodland.sum()),'transition_sigma_pixels':.65,'output_spacing_m':[(east-west)/w,(north-south)/h],
        'model':'woodland_floor_prior_v3','unresolved_needle_fraction':.4,
        'canopy_supported_woodland_pixels':canopy_valid,'humid_strength_range':[float(humid.min()),float(humid.max())],
        'precipitation_supported_woodland_pixels':precip_valid,
        'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'habitat_generator_sha256':hashlib.sha256((Path(__file__).parent/'precipitation.py').read_bytes()).hexdigest(),
        'limitations':'Four reusable scans, not measured litter, moss cover, soil moisture or season. Annual and dry-month precipitation normals condition an inferred habitat blend; missing precipitation retains climate priors. Canopy height approximates shade and geographic patches add variation. Missing climate and precipitation stays dry; missing canopy uses 50% shade. OSM overrides CGLS leaf type. No displacement or source-resolution improvement.'}
    if natural:result['source_natural_mask_sha256']=natural['sha256']
    if climate:result['source_climate_sha256']=scene['ecology']['sha256']
    if leaves:result['source_forest_type_sha256']=scene['forest_type']['sha256']
    if canopy:result['source_canopy_tiles']=[t['sha256'] for t in scene['canopy_evidence']['tiles']]
    if precipitation:result['source_precipitation_sha256']=scene['precipitation']['sha256']
    if polar_override:
        result['coarse_polar_woodland_override']={'pixels':polar_override,'needle_fraction':.8,
            'reason':'Mapped woodland within a coarse polar climate cell uses the cold-forest appearance prior; explicit OSM leaf types still override it.'}
    ground['forest_floor']=result
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=json.loads(a.scene.read_text());spec=prepare(scene);a.output.write_text(json.dumps(scene,separators=(',',':')));print(json.dumps(spec,indent=2))
