"""CPU reference for the original optical cloud density; no meteorology claim."""
from functools import lru_cache
import numpy as np
from cloud_material import ROOT,DEFAULTS,PERIODS,TEXTURES


def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)


def hash2(p):
    p=np.asarray(p,dtype=np.uint32)
    with np.errstate(over='ignore'):
        v=p[...,0]*np.uint32(0x9e3779b9)+p[...,1]*np.uint32(0x85ebca6b)+np.uint32(0x68bc21eb)
        v^=v>>16;v*=np.uint32(0x7feb352d);v^=v>>15;v*=np.uint32(0x846ca68b)
        return v^(v>>16)


def value2(uv,cells):
    p=np.mod(uv,1)*cells;i=np.floor(p).astype(np.int64);f=p-i
    f=f*f*f*(f*(f*6-15)+10)
    def at(x,y):return (hash2((i+[x,y])&(cells-1))&0xffffff)/16777215
    a=at(0,0)*(1-f[...,0])+at(1,0)*f[...,0]
    b=at(0,1)*(1-f[...,0])+at(1,1)*f[...,0]
    return a*(1-f[...,1])+b*f[...,1]


def weather(uv):
    w=.57*value2(uv,8)+.29*value2(uv+[.371,.173],16)+.14*value2(uv+[.117,.713],32)
    return np.clip(.5+(w-.5)*1.45,0,1)


def local_coverage(coverage,w):
    if coverage<=0:return np.zeros_like(w)
    c=np.clip(coverage,0,1)
    return smooth(1-c-.12,1-c+.12,w)*(.72+.28*c)


def height_envelope(h,kind,w):
    lower=smooth(0,.075,h);upper=1-smooth(.62+.20*w,.995,h)
    if kind==2:result=lower*(1-smooth(.78,.995,h))
    elif kind==3:result=lower*(1-smooth(.84,.998,h))
    elif kind==4:result=smooth(0,.20,h)*(1-smooth(.55,1,h))
    else:result=lower*upper*(.55+.45*smooth(.06,.30,h))
    return np.where((h>0)&(h<1),result,0)


@lru_cache(maxsize=2)
def load_noise(name):
    row=TEXTURES[name];size=row['dimensions'][0]
    bgra=np.frombuffer((ROOT/row['raw_file']).read_bytes(),np.uint8).reshape(size,size,size,4)
    return bgra[...,[2,1,0,3]].astype(np.float32)/255


def sample_volume(data,uv):
    size=data.shape[0];p=np.mod(uv,1)*size-.5;i=np.floor(p).astype(np.int64);f=p-i
    result=np.zeros(uv.shape[:-1]+(4,))
    for dz in (0,1):
        for dy in (0,1):
            for dx in (0,1):
                ix=(i[...,0]+dx)%size;iy=(i[...,1]+dy)%size;iz=(i[...,2]+dz)%size
                weight=(f[...,0] if dx else 1-f[...,0])*(f[...,1] if dy else 1-f[...,1])*(f[...,2] if dz else 1-f[...,2])
                result+=data[iz,iy,ix]*weight[...,None]
    return result


@lru_cache(maxsize=2)
def noise_mips(name):
    levels=[load_noise(name)]
    while levels[-1].shape[0]>1:
        d=levels[-1];size=d.shape[0]//2
        average=d.reshape(size,2,size,2,size,2,4).mean(axis=(1,3,5))
        levels.append(np.rint(average*255).astype(np.float32)/255)
    return levels


def sample_volume_lod(name,uv,lod):
    levels=noise_mips(name);lod=np.broadcast_to(np.clip(lod,0,len(levels)-1),uv.shape[:-1])
    low=np.floor(lod).astype(np.int32);weight=lod-low;result=np.zeros(uv.shape[:-1]+(4,))
    for level in range(len(levels)):
        lo=low==level
        if np.any(lo):result[lo]+=sample_volume(levels[level],uv[lo])*(1-weight[lo,None])
        hi=(np.minimum(low+1,len(levels)-1)==level)&(weight>0)
        if np.any(hi):result[hi]+=sample_volume(levels[level],uv[hi])*weight[hi,None]
    return result


def pixel_footprint_m(position_enu,camera_enu,view_size,tan_half_fov):
    distance=np.linalg.norm(np.asarray(position_enu)-np.asarray(camera_enu),axis=-1)
    return distance*np.max(2*np.abs(tan_half_fov)/np.maximum(view_size,1))


def nominal_ray_step_m(sample_count_max=192,inv_distance_to_max_per_cm=1/1500000.,shadow_distance_cm=0,shadow_max_cm=800000.,shadow_samples=20):
    primary=.01/max(1e-9,sample_count_max*inv_distance_to_max_per_cm)
    shadow=.01*shadow_max_cm/max(2,shadow_samples)
    return np.minimum(np.where(np.asarray(shadow_distance_cm)>0,shadow,primary),4096.)


def noise_mip(pixel_footprint_m,ray_step_m,ray_direction,uv_scale,size,period,max_mip):
    scale=np.asarray(uv_scale)
    pixel=np.asarray(pixel_footprint_m)*np.max(scale)
    ray=np.max(np.abs(ray_direction)*scale*np.asarray(ray_step_m)[...,None],axis=-1)
    return np.clip(np.log2(np.maximum(1.,np.maximum(pixel,ray)*size/period)),0,max_mip)


def phases(origin_enu=(0,0,0),wind_enu=(0,0,0),time_s=0,seed_offset=(.193,.417,.731)):
    # Native computes this in double before transferring small float uniforms.
    return {name:np.mod((np.asarray(origin_enu)-np.asarray(wind_enu)*time_s)/period+seed_offset,1)
            for name,period in PERIODS.items()}


def conservative(position_enu,altitude_m,settings=None,phase=None):
    s=DEFAULTS|dict(settings or {});p=np.asarray(position_enu);alt=np.asarray(altitude_m)
    phase=phases() if phase is None else phase
    uv=p[...,:2]/32768+phase['CloudWeatherPhase'][:2]
    w=weather(uv);upper_w=weather(uv[...,::-1]+[.413,.637])
    main=local_coverage(s['CloudCoverage'],w)
    upper=local_coverage(s['CloudCirrusCoverage'],upper_w) if s['CloudType']<3.5 else np.zeros_like(w)
    h=(alt-s['CloudBaseM'])/max(s['CloudThicknessM'],50)
    uh=(alt-s['CloudCirrusBaseM'])/max(s['CloudCirrusThicknessM'],50)
    main=np.where((h>0)&(h<1)&(s['CloudCoverage']>0),main,0)
    upper=np.where((uh>0)&(uh<1)&(s['CloudCirrusCoverage']>0),upper,0)
    active=s['CloudType']>=.5 and s['CloudExtinctionPerM']>0
    return np.stack((np.where(active&( (main>0)|(upper>0)),1.,0.),np.where(active,main,0),np.where(active,upper,0),w),axis=-1)


def deck(p,altitude,base,thickness,kind,coverage,w,phase,pixel_footprint_m=0,ray_step_m=0,ray_direction_enu=None):
    h=(altitude-base)/max(thickness,50);envelope=height_envelope(h,kind,w)
    uv=p/4096+phase['CloudShapePhase'];erosion_uv=p/512+phase['CloudErosionPhase']
    shape_scale=[1,8,2] if kind==4 else [1,1,1];erosion_scale=[1,3,1] if kind==4 else [1,1,1]
    uv=uv*shape_scale;erosion_uv=erosion_uv*erosion_scale
    ray_direction=np.ones_like(p) if ray_direction_enu is None else np.asarray(ray_direction_enu)
    shape_lod=noise_mip(pixel_footprint_m,ray_step_m,ray_direction,shape_scale,128,4096,7)
    erosion_lod=noise_mip(pixel_footprint_m,ray_step_m,ray_direction,erosion_scale,32,512,5)
    shape=sample_volume_lod('CloudShapeNoise128',uv,shape_lod)
    erosion=sample_volume_lod('CloudErosionNoise32',erosion_uv,erosion_lod)[...,:3]
    billow=shape[...,0]
    if kind==2:billow=.48+.52*billow
    elif kind==3:billow=np.clip(billow+smooth(.56,.78,h)*.15,0,1)
    body=np.clip((billow-(1-coverage))/np.maximum(coverage,.025),0,1)
    detail=erosion@np.array([.6,.28,.12]);edge=(1-detail)*(.28-.21*body)
    if kind==4:
        body=np.clip((shape[...,0]*.65+shape[...,1]*.35-(1-coverage))/np.maximum(coverage,.025),0,1)
        edge=(1-detail)*.20
    density=np.clip((body-edge)*2.3,0,1)*envelope*(.16 if kind==4 else 1)
    return np.where(coverage>0,density,0)


def extinction(position_enu,altitude_m,settings=None,phase=None,return_conservative=False,pixel_footprint_m=0,ray_step_m=0,ray_direction_enu=None):
    s=DEFAULTS|dict(settings or {});p=np.asarray(position_enu);alt=np.asarray(altitude_m)
    phase=phases() if phase is None else phase;c=conservative(p,alt,s,phase)
    main=deck(p,alt,s['CloudBaseM'],s['CloudThicknessM'],round(s['CloudType']),c[...,1],c[...,3],phase,pixel_footprint_m,ray_step_m,ray_direction_enu)
    upper=deck(p,alt,s['CloudCirrusBaseM'],s['CloudCirrusThicknessM'],4,c[...,2],c[...,3],phase,pixel_footprint_m,ray_step_m,ray_direction_enu) if s['CloudType']<3.5 else 0
    result=np.where(c[...,0]>0,np.clip(main+upper,0,1)*np.clip(s['CloudExtinctionPerM'],0,.15),0)
    return (result,c) if return_conservative else result


def lightning_emission(position_enu,extinction_rgb,extinction_scale,position_radius=(0,0,0,0),emission=(0,0,0,0)):
    p=np.asarray(position_enu);ext=np.asarray(extinction_rgb);radius=np.clip(position_radius[3],0,10000)
    colour=np.clip(np.asarray(emission[:3]),0,2000)
    if radius<=0 or np.all(colour<=0) or extinction_scale<=0:return np.zeros(p.shape[:-1]+(3,))
    relative=(p-np.asarray(position_radius[:3]))/max(radius,1)
    radial=np.clip(1-np.sum(relative*relative,axis=-1),0,1)
    density=np.clip(ext[...,0]/max(extinction_scale,1e-6),0,1)
    return colour*(radial*radial*density)[...,None]
