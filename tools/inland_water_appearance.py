"""Aerial-colour appearance prior, explicitly not an optical inversion.

No image-derived depth, sediment concentration or attenuation measurement is
claimed. The fitted RGB single-scattering albedo and fixed attenuation length
only initialize regional preview appearance under changing engine lighting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import shapely

ROOT=Path(__file__).resolve().parents[1]

def infer(body,rgb,extent):
    height,width=rgb.shape[:2]
    spacing=max((extent['east_m']-extent['west_m'])/width,(extent['north_m']-extent['south_m'])/height)
    region=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])
    interior=region.buffer(-max(5.,3*spacing))
    fallback=lambda reason:{'version':1,'status':'fallback','reason':reason}
    if interior.is_empty:return fallback('No interior at least three imagery pixels from shore')
    left,bottom,right,top=interior.bounds
    nx=min(129,max(2,int((right-left)/spacing)));ny=min(129,max(2,int((top-bottom)/spacing)))
    x,y=np.meshgrid(np.linspace(left,right,nx),np.linspace(bottom,top,ny))
    inside=shapely.contains_xy(interior,x,y)
    x=x[inside];y=y[inside]
    ix=np.floor((x-extent['west_m'])/(extent['east_m']-extent['west_m'])*width).astype(int)
    iy=np.floor((extent['north_m']-y)/(extent['north_m']-extent['south_m'])*height).astype(int)
    valid=(ix>=0)&(ix<width)&(iy>=0)&(iy<height)
    if not valid.all():return fallback('Lake interior extends outside source imagery')
    pixels=np.unique(np.column_stack((iy,ix)),axis=0)
    samples=rgb[pixels[:,0],pixels[:,1]]/255.
    if samples.shape[1]==4:
        samples=samples[samples[:,3]>=.99,:3]
    # Invalid black/white fill, heavy glare and obvious snow/cloud are excluded.
    valid=(samples.max(axis=1)>.04)&(samples.min(axis=1)<.95)
    samples=samples[valid]
    if len(samples)<32:return fallback('Fewer than 32 valid distinct interior pixels')
    low,median,high=np.percentile(samples,[10,50,90],axis=0)
    if np.max(high-low)>.25:return fallback('Interior has mixed or strongly nonuniform appearance')
    linear=np.where(median<=.04045,median/12.92,((median+.055)/1.055)**2.4)
    luminance=float(linear@np.array([.2126,.7152,.0722]))
    if not .015<=luminance<=.65:return fallback('Interior too dark or bright for a reliable colour prior')
    albedo=np.clip(linear,.015,.85)
    return {'version':1,'status':'inferred','model':'aerial_rgb_single_scattering_albedo_prior_v1',
            'scattering_per_m':albedo.tolist(),'absorption_per_m':(1-albedo).tolist(),'phase_g':0.,
            'evidence':{'samples':len(samples),'interior_margin_m':max(5.,3*spacing),
                        'median_srgb':median.tolist(),'median_linear_rgb':linear.tolist(),
                        'p10_srgb':low.tolist(),'p90_srgb':high.tolist()},
            'assumptions':{'extinction_per_m':1.,'colour_gain':1.,'single_scattering_albedo_bounds':[.015,.85]},
            'limitations':['RGB radiance includes source illumination, reflections and possible bed colour; not measured optical coefficients',
                           'Fixed one-metre attenuation length and isotropic phase are appearance priors, not water clarity or sediment measurements',
                           'No seasonal colour model, ice detection or spatial sediment plumes; one robust colour per mapped water body']}

def prepare(scene,root=ROOT):
    bodies=scene.get('inland_water',{}).get('bodies',[])
    if not bodies:return []
    t=scene['terrain'];path=root/t['imagery_file'];payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if digest!=t['imagery_source']['sha256']:raise ValueError('Water appearance imagery hash mismatch')
    with Image.open(path) as image:
        if image.mode not in ('RGB','RGBA'):raise ValueError('Water appearance requires RGB/RGBA imagery')
        rgb=np.asarray(image)
    extent=t.get('imagery_extent_m') or {k:t[k] for k in ('west_m','east_m','south_m','north_m')}
    output=[]
    for body in bodies:
        appearance=infer(body,rgb,extent)
        appearance['source']={'file':t['imagery_file'],'sha256':digest,'extent_m':extent,
                              'license':t['imagery_source'].get('license'),'attribution':t['imagery_source'].get('attribution')}
        body['optics']=appearance;output.append({'id':body['id'],**appearance})
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    scene=json.loads(a.scene.read_text());result=prepare(scene)
    (a.output or a.scene).write_text(json.dumps(scene,separators=(',',':')));print(json.dumps(result,indent=2))
