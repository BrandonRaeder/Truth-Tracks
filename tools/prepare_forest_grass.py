"""Bounded grass support fields from actual display triangles and ground masks.

No geometry or observed land-cover data is changed. Forest grass cover is an
appearance prior; woodland classification does not measure herbaceous cover.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import shapely
from context_features import ROOT,SurfaceSampler,digest
from prepare_understory import sample
from grass_appearance import appearance_field


def barycentric(triangles,points):
    a=triangles[:,1,:2]-triangles[:,0,:2];b=triangles[:,2,:2]-triangles[:,0,:2]
    d=points-triangles[:,0,:2];den=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    u=(d[:,0]*b[:,1]-d[:,1]*b[:,0])/den;v=(a[:,0]*d[:,1]-a[:,1]*d[:,0])/den
    return np.column_stack((1-u-v,u,v))


def contained_triangles(source,query,tolerance=1e-6):
    """Containment proves the whole small triangle stays in one source plane."""
    weights=np.stack([barycentric(source,query[:,i,:2]) for i in range(3)],axis=1)
    inside=(weights>=-tolerance).all(axis=(1,2))&(weights<=1+tolerance).all(axis=(1,2))
    expected=np.sum(weights*source[:,None,:,2],axis=2)
    error=np.max(abs(expected-query[:,:,2]),axis=1)
    return inside&(error<.002),error


def support_grid(sampler,radius):
    if not isinstance(radius,int) or not 1<=radius<=1024:raise ValueError('Grass support radius must be an integer in 1..1024 m')
    w=2*radius+1;heights=np.empty((w,w),dtype='<f4')
    x=np.arange(-radius,radius+1,dtype=float)
    for start in range(0,w,32):
        y=radius-np.arange(start,min(w,start+32),dtype=float);xx,yy=np.meshgrid(x,y)
        heights[start:start+len(y)]=(sampler.sample(np.column_stack((xx.ravel(),yy.ravel()))).reshape(len(y),w)*100).astype('<f4')
    valid=np.zeros((w-1,w-1),dtype=bool);max_error=0.;tested=0
    for start in range(0,w-1,16):
        rows=np.arange(start,min(w-1,start+16));xx,yy=np.meshgrid(np.arange(w-1),rows)
        xx=xx.ravel();yy=yy.ravel();e=xx-radius;n=radius-yy
        a=np.column_stack((e,n,heights[yy,xx]*.01));b=np.column_stack((e+1,n,heights[yy,xx+1]*.01))
        c=np.column_stack((e,n-1,heights[yy+1,xx]*.01));d=np.column_stack((e+1,n-1,heights[yy+1,xx+1]*.01))
        # Same north-down anti-diagonal as M_Grass's runtime-grid branch.
        triangles=np.concatenate((np.stack((a,b,c),axis=1),np.stack((b,d,c),axis=1)))
        centres=triangles[:,:,:2].mean(axis=1)
        p,t=sampler.tree.query(shapely.points(centres),predicate='covered_by')
        certified=np.zeros(len(triangles),dtype=bool)
        if len(p):
            p,first=np.unique(p,return_index=True);source=sampler.triangles[t[first]]
            good,error=contained_triangles(source,triangles[p]);certified[p]=good
            if good.any():max_error=max(max_error,float(error[good].max()))
            tested+=len(p)
        valid[rows]=np.logical_and(*np.split(certified,2)).reshape(len(rows),w-1)
    # Values over the core/hole/water never support drawing. Finite placeholders
    # allow a bounded texture without implying interpolated land there.
    heights=np.nan_to_num(heights,nan=0.,posinf=0.,neginf=0.)
    if np.max(abs(heights))>1500000:raise ValueError('Grass height grid outside local coordinate bounds')
    return heights,valid,{'certified_cells':int(valid.sum()),'cells':valid.size,'source_triangle_queries':tested,'maximum_certified_vertex_error_m':max_error}


def patch_field(xy):
    """Smooth deterministic spatial variation, not surveyed herbaceous cover."""
    e,n=xy[...,0],xy[...,1]
    return np.clip(.5+.25*np.sin(e*.079+n*.031)+.20*np.sin(e*.021-n*.113+1.7),0,1)


def coverage(base,natural,forest,xy,core):
    soil=(base[...,1]>=230)&(base[...,0]<8)
    remaining=1-np.minimum(255,natural[...,:2].astype(float).sum(axis=-1))/255
    woods=forest[...,0]/255
    needle=forest[...,1]/255
    # Forests retain gaps and a dry/needle-weighted low cover prior. Existing
    # core grass is separate; only soil with negligible grass gains this layer.
    herb=soil*woods*(.15+.65*patch_field(xy))*(1-.3*needle)
    weight=herb if core else np.maximum(base[...,0]/255,herb)
    return np.rint(np.clip(weight*remaining,0,1)*255).astype('uint8')


def save_image(pixels,role):
    path=ROOT/'data/surroundings'/('forest_grass_'+role+'_'+hashlib.sha256(pixels.tobytes()).hexdigest()[:20]+'.png')
    Image.fromarray(pixels).save(path)
    return {'file':path.relative_to(ROOT).as_posix(),'sha256':digest(path),'bytes':path.stat().st_size,'width':pixels.shape[1],'height':pixels.shape[0]}


def verified_image(spec):
    path=ROOT/spec['file']
    if digest(path)!=spec['sha256']:raise ValueError('Forest grass source identity mismatch')
    return np.asarray(Image.open(path))


def raster_points(extent,w,h):
    e=extent['west_m']+(np.arange(w)+.5)*(extent['east_m']-extent['west_m'])/w
    n=extent['north_m']-(np.arange(h)+.5)*(extent['north_m']-extent['south_m'])/h
    x,y=np.meshgrid(e,n);return np.stack((x,y),axis=-1)


def appearance(image_path,image_extent,extent,cover):
    h,w=cover.shape;image=Image.open(image_path).convert('RGB')
    dx=extent['east_m']-extent['west_m'];dy=extent['north_m']-extent['south_m']
    transform=(image.width*dx/w/(image_extent['east_m']-image_extent['west_m']),0,
        image.width*(extent['west_m']-image_extent['west_m'])/(image_extent['east_m']-image_extent['west_m']),
        0,image.height*dy/h/(image_extent['north_m']-image_extent['south_m']),
        image.height*(image_extent['north_m']-extent['north_m'])/(image_extent['north_m']-image_extent['south_m']))
    rgb=np.asarray(image.transform((w,h),Image.Transform.AFFINE,transform,resample=Image.Resampling.BILINEAR))
    return appearance_field(rgb,cover,(dx/w,dy/h))


def prepare(original):
    scene=copy.deepcopy(original);context=scene.get('surroundings',{});features=context.get('features',{});ground=features.get('ground_materials')
    if not ground:return scene
    core=scene['ground_materials'];forest_core=core.get('forest_floor')
    if not forest_core:raise ValueError('Core forest-floor evidence required for supplemental grass')
    sampler=SurfaceSampler(scene);radius=min(1024,math.floor(features['radius_m']),math.ceil(max(map(abs,context['core_bounds_m']))+400))
    heights,valid,audit=support_grid(sampler,radius)
    extent=dict(west_m=-radius,east_m=radius,south_m=-radius,north_m=radius)
    context_xy=raster_points(extent,2*radius,2*radius)
    masks={k:verified_image(v) for k,v in ground['masks'].items()}
    core_base=verified_image({'file':core['mask_file'],'sha256':core['mask_sha256']})
    natural=core.get('natural_surfaces');core_natural=verified_image({'file':natural['mask_file'],'sha256':natural['sha256']}) if natural else np.zeros_like(core_base)
    core_forest=verified_image(forest_core)
    core_xy=raster_points(core['extent_m'],core_base.shape[1],core_base.shape[0])
    core_mask=coverage(core_base,core_natural,sample(core_forest,core['extent_m'],core_xy),core_xy,True)
    ffv=scene.get('forest_floor_v1')
    if ffv:  # forest floor v1: herbs follow the light reaching the floor (dense in gaps / edges, sparse under closed crowns)
        ffm=verified_image(ffv['mask']);light=np.clip(1.35-1.2*sample(ffm,ffv['extent_m'],core_xy)[...,2].astype(float)/255,.08,1.35)
        core_mask=np.rint(np.clip(core_mask*light,0,255)).astype('uint8')
    b=np.array(context['core_bounds_m']);inside=((core_xy>=b[:2])&(core_xy<=b[2:])).all(axis=-1)
    core_mask*=binary_erosion(inside,structure=np.ones((3,3)))
    context_mask=coverage(*[sample(masks[k],ground['extent_m'],context_xy) for k in ('base','natural','forest')],context_xy,False)
    # Bilinear mask interpolation is safe only when every contributing texel
    # is one full cell away from uncertified terrain or a domain edge.
    supported=binary_erosion(valid,structure=np.ones((3,3)),border_value=0)
    context_mask*=supported
    height_bytes=heights.tobytes();sha=hashlib.sha256(height_bytes).hexdigest();path=ROOT/'data/surroundings'/('forest_grass_height_'+sha[:20]+'.f32');path.write_bytes(height_bytes)
    fields={}
    for label,mask,ex,img,img_ex in [('core',core_mask,core['extent_m'],scene['terrain']['imagery_file'],scene['terrain'].get('imagery_extent_m',scene['terrain'])),
            ('context',context_mask,extent,features['collar_imagery_file'],features['collar_imagery_extent_m'])]:
        fields[label]={'extent_m':ex,'mask':save_image(mask,label+'_mask'),
            'appearance':save_image(appearance(ROOT/img,img_ex,ex,mask),label+'_appearance'),'source_imagery_sha256':digest(ROOT/img),
            'nonzero_pixels':int(np.count_nonzero(mask)),'mean_coverage':float(mask.mean()/255)}
    fields['context'].update(heights={'file':path.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(height_bytes),'width':heights.shape[1],'height':heights.shape[0],'units':'centimetres'},
        valid_cells=save_image(valid.astype('uint8')*255,'valid'),support_audit=audit)
    features['forest_grass']={'schema_version':1,'fields':fields,'source_features_sha256':features['sha256'],
        'source_land_mesh_sha256':context['meshes']['land']['sha256'],'source_context_masks':{k:v['sha256'] for k,v in ground['masks'].items()},
        'source_core_mask_sha256':core['mask_sha256'],'source_core_natural_sha256':natural['sha256'] if natural else None,
        'source_core_forest_sha256':forest_core['sha256'],'generator_sha256':digest(__file__),'radius_m':radius,
        'scope':'Camera-local supplemental forest grass in core soil and grass/forest cover on supported surrounding terrain. No new collision or tracked targets.',
        'limitations':['Forest grass abundance and patch structure are appearance priors, not measured cover, species or canopy-light modelling.',
            'A 1 m display-height field is valid only where each output triangle lies within one actual source triangle with less than 2 mm vertex discrepancy. Other cells and a one-cell interpolation margin are excluded.',
            'Core forest cover does not replace existing grass. Some sparse strips remain at core/context and unsupported mesh interfaces.',
            'RGB green excess is an appearance prior; imagery over woodland may show the canopy rather than the forest floor.']}
    return scene


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scene',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=prepare(json.loads(args.scene.read_bytes()));args.output.write_text(json.dumps(result,separators=(',',':')))
    spec=result.get('surroundings',{}).get('features',{}).get('forest_grass',{})
    print(json.dumps({'radius_m':spec.get('radius_m'),'fields':{k:{p:v[p] for p in ('nonzero_pixels','mean_coverage')} for k,v in spec.get('fields',{}).items()}}))
