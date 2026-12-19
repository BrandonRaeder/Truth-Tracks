"""Evidence-conditioned rock and persistent snow/ice appearance masks.

Slope is a rock prior only on mapped bare terrain. Absolute altitude never
creates rock or snow. This describes appearance, not geology or snow depth.
"""
import hashlib
import json
import numpy as np
from scipy.ndimage import minimum_filter
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import Polygon


def classify_natural(scene,classes,shape,blocked,observed_classes=None):
    from prepare_surface_mask import soften
    t=scene['terrain'];cover=scene['landcover_raster'];h,w=shape
    east=t['west_m']+(np.arange(w)+.5)/w*(t['east_m']-t['west_m'])
    north=t['north_m']-(np.arange(h)+.5)/h*(t['north_m']-t['south_m'])
    x=np.floor((east-cover['west_m'])/(cover['east_m']-cover['west_m'])*classes.shape[1]).astype(int)
    y=np.floor((cover['north_m']-north)/(cover['north_m']-cover['south_m'])*classes.shape[0]).astype(int)
    inside=(x[None,:]>=0)&(x[None,:]<classes.shape[1])&(y[:,None]>=0)&(y[:,None]<classes.shape[0])
    values=classes[np.clip(y,0,classes.shape[0]-1)[:,None],np.clip(x,0,classes.shape[1]-1)[None,:]]
    elevations=np.asarray(t['heights_m'],dtype=float).reshape(t['height'],t['width'])
    if not np.isfinite(elevations).all():raise ValueError('Nonfinite terrain cannot support natural surface inference')
    dy=(t['north_m']-t['south_m'])/(t['height']-1);dx=(t['east_m']-t['west_m'])/(t['width']-1)
    gy,gx=np.gradient(elevations,dy,dx)
    angles=np.degrees(np.arctan(np.hypot(gx,gy)))
    # Bilinear terrain-node to mask-pixel-centre sampling.
    u=(np.arange(w)+.5)/w*(t['width']-1);v=(np.arange(h)+.5)/h*(t['height']-1)
    ix=np.minimum(u.astype(int),t['width']-2);iy=np.minimum(v.astype(int),t['height']-2)
    fx=u-ix;fy=v-iy
    slope=(angles[iy[:,None],ix]*(1-fx)+angles[iy[:,None],ix+1]*fx)*(1-fy[:,None])
    slope+=(angles[iy[:,None]+1,ix]*(1-fx)+angles[iy[:,None]+1,ix+1]*fx)*fy[:,None]
    rock=np.where(inside & (values==60),np.clip((slope-25)/20,0,1),0)
    snow=(inside & (values==70)).astype(float)
    mapped=[(Polygon([p[:2] for p in item['footprint']]),1) for item in scene.get('landcover',[])
            if item.get('tags',{}).get('natural')=='bare_rock']
    if mapped:
        if any(not p.is_valid for p,_ in mapped):raise ValueError('Invalid mapped rock polygon')
        explicit=rasterize(mapped,out_shape=shape,transform=from_bounds(t['west_m'],t['south_m'],t['east_m'],t['north_m'],w,h),fill=0,dtype=np.uint8)>0
        rock[explicit]=1;snow[explicit]=0
    if observed_classes is not None:
        if observed_classes.shape!=shape:raise ValueError('Observed snow classification shape mismatch')
        # Same-acquisition clear SCL observations refine the annual land-cover
        # prior. Dark/unclassified cells cannot prove either snow or absence.
        snow[np.isin(observed_classes,[4,5,6])]=0
        snow[observed_classes==11]=1;rock[observed_classes==11]=0
    rock[blocked]=0;snow[blocked]=0
    weights=np.stack([soften(rock),soften(snow)],axis=2)
    weights[blocked]=0
    weights/=np.maximum(1,weights.sum(axis=2,keepdims=True))
    image=np.zeros((h,w,4),dtype=np.uint8);image[:,:,:2]=np.rint(weights*255).astype(np.uint8)
    image[:,:,3]=np.maximum(image[:,:,0],image[:,:,1])
    return image,{'rock_supported_pixels':int(np.count_nonzero(rock)),
                  'snow_ice_supported_pixels':int(np.count_nonzero(snow)),
                  'maximum_source_slope_degrees':float(slope.max())}


def prepare_natural(scene,classes,root):
    from prepare_surface_mask import ground_exclusions
    ground=scene['ground_materials'];t=scene['terrain'];shape=(ground['mask_height'],ground['mask_width'])
    transform=from_bounds(t['west_m'],t['south_m'],t['east_m'],t['north_m'],shape[1],shape[0])
    obstacles=ground_exclusions(scene)
    blocked=rasterize([(p,1) for p in obstacles],out_shape=shape,transform=transform,fill=0,dtype=np.uint8)>0 if obstacles else np.zeros(shape,dtype=bool)
    observed=None;reference=t.get('imagery_source',{}).get('scene_classification')
    if reference:
        payload=(root/reference['file']).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=reference['sha256']:raise ValueError('Imagery classification hash mismatch')
        source=np.asarray(Image.open(root/reference['file']))
        if source.shape!=(reference['height'],reference['width']):raise ValueError('Imagery classification dimensions mismatch')
        e=t['imagery_extent_m'];h,w=shape
        east=t['west_m']+(np.arange(w)+.5)/w*(t['east_m']-t['west_m']);north=t['north_m']-(np.arange(h)+.5)/h*(t['north_m']-t['south_m'])
        x=np.floor((east-e['west_m'])/(e['east_m']-e['west_m'])*source.shape[1]).astype(int)
        y=np.floor((e['north_m']-north)/(e['north_m']-e['south_m'])*source.shape[0]).astype(int)
        valid=(x[None,:]>=0)&(x[None,:]<source.shape[1])&(y[:,None]>=0)&(y[:,None]<source.shape[0])
        observed=np.where(valid,source[np.clip(y,0,source.shape[0]-1)[:,None],np.clip(x,0,source.shape[1]-1)[None,:]],0)
    image,counts=classify_natural(scene,classes,shape,blocked,observed)
    name='natural_surfaces_'+hashlib.sha256(image.tobytes()).hexdigest()[:20]+'.png'
    path=root/'data/rasters'/name;Image.fromarray(image).save(path)
    points={};point_coverage={}
    for channel,role in enumerate(('rock','snow')):
        # Inspect a supported interior, not an arbitrary blend boundary.
        margin=max(1,int(np.ceil(3/ground['output_spacing_target_m'])))
        supported=minimum_filter(image[:,:,channel],size=2*margin+1,mode='constant',cval=0)
        # Slope ramps can contain useful rock without any fully opaque 3 m patch.
        # Choose the strongest supported interior; report its actual coverage.
        threshold=min(254,int(supported.max())) if role=='rock' else 254
        interior=(supported>=threshold) & (supported>=128)
        y,x=np.where(interior)
        if len(x):
            east=t['west_m']+(x+.5)/shape[1]*(t['east_m']-t['west_m'])
            north=t['north_m']-(y+.5)/shape[0]*(t['north_m']-t['south_m'])
            i=np.argmin(east**2+north**2);points[role]=[float(east[i]),float(north[i]),0]
            point_coverage[role]=float(supported[y[i],x[i]])/255
    ground['natural_surfaces']={'schema_version':1,'mask_file':path.relative_to(root).as_posix(),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'width':shape[1],'height':shape[0],
        'channels':{'r':'rock','g':'persistent snow/ice appearance prior'},'inspection_points':points,
        'inspection_minimum_coverage_within_3m':point_coverage,
        'source_landcover_sha256':scene['landcover_raster']['source']['sha256'],
        'source_dem_sha256':t.get('dem_source',{}).get('sha256'),
        'source_osm_sha256':scene['source']['raw_sha256'],'counts':counts,
        'observed_snow_reference':dict(reference,imagery_sha256=t['imagery_source']['sha256']) if reference else None,
        'policy':'Explicit OSM bare_rock or WorldCover bare ground with a 25–45 degree slope ramp. WorldCover 70 supports the snow/ice appearance layer, refined by same-acquisition Sentinel SCL snow/ice or clear non-snow observations where available. Roads, buildings and mapped water excluded.',
        'limitations':['Rock is an appearance prior, not a lithology measurement; bare soil cliffs can be misclassified.',
                       'WorldCover snow/ice is persistent cover, not acquisition-date snow depth or current weather. The snow scan is a proxy; exposed glacier ice needs a separate model.',
                       'Masks retain source resolution limits; no relief displacement or change to DEM/ground truth.',
                       'OSM glaciers without WorldCover snow/ice support do not create snow automatically.']}
    return ground['natural_surfaces']
