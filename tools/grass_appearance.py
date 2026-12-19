"""Infer a bounded green/dry appearance prior from imagery over eligible grass."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1]


def appearance_field(rgb, support, spacing_m):
    rgb=np.asarray(rgb,dtype=float)/255.
    support=np.asarray(support,dtype=float)/255.
    if rgb.shape[:2]!=support.shape or rgb.shape[2]!=3 or min(spacing_m)<=0:
        raise ValueError('Aligned RGB, grass support and positive spacing required')
    if not np.isfinite(rgb).all() or not np.isfinite(support).all():raise ValueError('Nonfinite appearance source')
    # A 3 m neighbourhood limits high-frequency texture/shadow copying and
    # prevents pavement/building colours from contributing through the mask.
    sigma=(3/spacing_m[1],3/spacing_m[0])
    weight=gaussian_filter(support,sigma,mode='constant')
    mean=np.stack([gaussian_filter(rgb[:,:,c]*support,sigma,mode='constant')/np.maximum(weight,1e-8) for c in range(3)],axis=2)
    total=mean.sum(axis=2)
    excess=(2*mean[:,:,1]-mean[:,:,0]-mean[:,:,2])/np.maximum(total,1e-8)
    live=np.clip((excess-.05)/.25,0,1);live=live*live*(3-2*live)
    valid=(weight>=.1)&(total>=.12)&(support>=.02)
    result=np.zeros((*support.shape,4),dtype=np.uint8)
    result[:,:,0]=np.rint(live*255).astype(np.uint8)
    result[:,:,1]=np.where(valid,255,0)
    result[:,:,3]=255
    return result


def prepare(scene,root=ROOT):
    ground=scene.get('ground_materials');terrain=scene.get('terrain',{})
    if not ground or not terrain.get('imagery_file'):return None
    source=root/terrain['imagery_file'];mask=root/ground['mask_file']
    if hashlib.sha256(mask.read_bytes()).hexdigest()!=ground['mask_sha256']:raise ValueError('Grass mask hash mismatch')
    extent=ground['extent_m'];image_extent=terrain.get('imagery_extent_m',terrain)
    dx=extent['east_m']-extent['west_m'];dy=extent['north_m']-extent['south_m']
    w=min(512,max(1,math.ceil(dx/2)));h=min(512,max(1,math.ceil(dy/2)))
    image=Image.open(source).convert('RGB')
    transform=(image.width*dx/w/(image_extent['east_m']-image_extent['west_m']),0,
               image.width*(extent['west_m']-image_extent['west_m'])/(image_extent['east_m']-image_extent['west_m']),
               0,image.height*dy/h/(image_extent['north_m']-image_extent['south_m']),
               image.height*(image_extent['north_m']-extent['north_m'])/(image_extent['north_m']-image_extent['south_m']))
    rgb=np.asarray(image.transform((w,h),Image.Transform.AFFINE,transform,resample=Image.Resampling.BILINEAR))
    from grass_coverage import compose
    natural_spec=ground.get('natural_surfaces');natural=None
    if natural_spec:
        natural_path=root/natural_spec['mask_file']
        if hashlib.sha256(natural_path.read_bytes()).hexdigest()!=natural_spec['sha256']:raise ValueError('Natural coverage hash mismatch')
        natural=np.asarray(Image.open(natural_path).convert('RGBA'))
    resolved=compose(np.asarray(Image.open(mask).convert('RGBA')),natural)
    support=np.asarray(Image.fromarray(resolved).resize((w,h),Image.Resampling.BOX))
    field=appearance_field(rgb,support,(dx/w,dy/h))
    path=root/'data/rasters'/('grass_appearance_'+hashlib.sha256(field.tobytes()).hexdigest()[:16]+'.png')
    Image.fromarray(field).save(path)
    record={'schema_version':1,'file':path.relative_to(root).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'width':w,'height':h,'extent_m':extent.copy(),'bytes':path.stat().st_size,
            'source_imagery_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_mask_sha256':ground['mask_sha256'],
            'model':'masked 3 m Gaussian RGB neighbourhood; normalized sRGB green excess, smoothstep 0.05 to 0.30',
            'channels':{'r':'green blade mixture weight','g':'supported appearance sample','b':'reserved zero','a':'opaque'},
            'scope':'Imagery-date appearance prior only, not measured albedo, species, moisture or seasonal phenology; shadows and acquisition colour balance can bias the result.'}
    ground['grass_appearance']=record
    if natural_spec:record['source_natural_mask_sha256']=natural_spec['sha256']
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    scene=json.loads(a.scene.read_text());record=prepare(scene);a.output.write_text(json.dumps(scene,separators=(',',':')));print(json.dumps(record,indent=2))
