"""Original MIT. Optional scan-anchored grass/soil macro albedo reference.

Photo pixels retain geographic hue and bounded relative variation, not absolute
photographic brightness. This is an appearance prior, not measured reflectance
or imagery de-lighting. Unsupported roles retain the existing exact path.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
import shapely

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
LUMA=np.array([.2126,.7152,.0722])
ROLES=('grass','soil')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def linear(rgb):
    c=np.asarray(rgb,dtype=float)/255
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def sample(image,extent,points):
    h,w=image.shape[:2];p=np.asarray(points);u=np.clip((p[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*w-.5,0,w-1)
    v=np.clip((extent['north_m']-p[:,1])/(extent['north_m']-extent['south_m'])*h-.5,0,h-1)
    x=u.astype(int);y=v.astype(int);xx=np.minimum(x+1,w-1);yy=np.minimum(y+1,h-1);a=(u-x)[:,None];b=(v-y)[:,None]
    return (1-b)*((1-a)*image[y,x]+a*image[y,xx])+b*((1-a)*image[yy,x]+a*image[yy,xx])
def checked(name,expected):
    path=(ROOT/name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or sha(path)!=expected:raise ValueError('Albedo reference source/hash mismatch: '+str(name))
    return path

def scan_contracts():
    palette=json.loads((ROOT/'data/assets/surfaces/provenance.json').read_bytes());stats=json.loads((ROOT/'data/assets/surfaces/palette_stats.json').read_bytes());result={}
    for role in ROLES:
        spec=palette['materials'][role]['files']['color'];path=checked(spec['path'],spec['sha256']);ref=stats['materials'][role]
        if ref['sha256']!=spec['sha256']:raise ValueError('Scan mean source mismatch')
        # Fixed grid of original scan samples; no code-space colour averaging.
        image=np.asarray(Image.open(path).convert('RGB').resize((512,512),Image.Resampling.NEAREST));values=linear(image)@LUMA
        mean=np.asarray(ref['mean_linear_rgb']);anchor=float(mean@LUMA);low,high=np.quantile(values,[.02,.98])
        if not 0<low<=anchor<=high<1:raise ValueError('Invalid scan luminance envelope')
        result[role]=dict(scan_file=spec['path'],scan_sha256=spec['sha256'],mean_linear_rgb=mean.tolist(),anchor_luminance=anchor,
            luminance_bounds=[float(low),float(high)],bounds_model='2nd/98th percentile of fixed512x512 nearest original scan samples, linear sRGB',license='CC0-1.0')
    return result

def source_references(scene,contracts,grid=256):
    """Core cohort for CPU review. Deployment must share one union-core/context profile."""
    g=scene['ground_materials'];t=scene['terrain'];extent=g['extent_m']
    from pedestrian_ground_roles import read as appearance_read
    appearance=appearance_read(scene);masks=appearance['core']['masks'] if appearance else None
    base=masks['base'] if masks else dict(file=g['mask_file'],sha256=g['mask_sha256'])
    mask=np.asarray(Image.open(checked(base['file'],base['sha256'])).convert('RGBA'),float)/255
    image=linear(np.asarray(Image.open(checked(t['imagery_file'],t['imagery_source']['sha256'])).convert('RGB')))
    xx=extent['west_m']+(np.arange(grid)+.5)/grid*(extent['east_m']-extent['west_m']);yy=extent['north_m']-(np.arange(grid)+.5)/grid*(extent['north_m']-extent['south_m'])
    points=np.stack(np.meshgrid(xx,yy),axis=-1).reshape(-1,2);coverage=sample(mask,extent,points);colors=sample(image,t.get('imagery_extent_m',t),points);lum=colors@LUMA
    # Source roof radiance must not set a ground-role reference merely because
    # a coarse mask failed to distinguish a newly admitted building footprint.
    # This changes only the normalization cohort, never any scene class mask.
    from people_context_obstacles import context_building_obstacles
    context_solids,context_proof=context_building_obstacles(scene,root=ROOT)
    core=[shapely.Polygon([p[:2] for p in b['footprint']],[[p[:2] for p in ring] for ring in b.get('footprint_holes',[])]).buffer(.3) for b in scene.get('buildings',[])]
    solids=shapely.union_all(core+context_solids);outside=~shapely.intersects(shapely.points(points),solids)
    natural=np.zeros((len(points),4));forest=np.zeros_like(natural)
    if 'natural_surfaces' in g:
        spec=g['natural_surfaces'];ref=masks['natural'] if masks else dict(file=spec['mask_file'],sha256=spec['sha256']);im=np.asarray(Image.open(checked(ref['file'],ref['sha256'])).convert('RGBA'),float)/255;natural=sample(im,spec.get('extent_m',extent),points)
    if 'forest_floor' in g:
        spec=g['forest_floor'];ref=masks['forest'] if masks else spec;im=np.asarray(Image.open(checked(ref['file'],ref['sha256'])).convert('RGBA'),float)/255;forest=sample(im,spec.get('extent_m',extent),points)
    result={}
    for index,role in enumerate(ROLES):
        valid=(coverage[:,index]>=.8)&(natural[:,:2].sum(axis=1)<.05)&(lum>1e-4)&outside
        if role=='soil':valid &= forest[:,0]<.05 # organic floor already has its own authored palette
        count=int(valid.sum());clipped=float(np.mean(np.max(colors[valid],axis=1)>=float(linear(254)))) if count else 0.
        enabled=count>=64 and clipped<=.2
        reference=float(np.median(lum[valid])) if enabled else contracts[role]['anchor_luminance']
        result[role]={**contracts[role], 'enabled':enabled,'reference_luminance':reference,'cohort_samples':count,
            'source_clipped_channel_fraction':clipped,'hold_reason':None if enabled else 'insufficient_or_clipped_source_cohort',
            'context_dependency_proof':context_proof,
            'reference_model':'Median source linear luminance over >=.8 role support, natural<.05 and outside actual core/context building solids; soil excludes forest-floor support. Minimum64of65536 fixed core samples. Hold if >20% have any source channel>=254DN; lost hue/variation cannot be reconstructed. Not camera-dependent.'}
    return result

def remap(macro,profile,role):
    c=np.asarray(macro,dtype=float)
    if role not in ROLES or not profile['enabled']:return c.copy()
    if c.shape[-1]!=3 or not np.isfinite(c).all() or np.any(c<0):raise ValueError('Finite nonnegative linear RGB required')
    lum=c@LUMA;reference=profile['reference_luminance'];anchor=profile['anchor_luminance'];low,high=profile['luminance_bounds']
    # Half-log contrast keeps monotonic geographic variation and limits baked
    # acquisition shadows/highlights. These are explicit appearance controls.
    relative=np.sqrt(np.clip(lum/max(reference,1e-6),.25,4.))
    target=np.clip(anchor*relative,low,high)
    mapped=c*(target/np.maximum(lum,1e-6))[...,None]
    mapped*=np.minimum(1.,.98/np.maximum(mapped.max(axis=-1),1e-6))[...,None]
    return np.where((lum>0)[...,None],mapped,0.)

from ground_albedo_material import HLSL,author_macro
