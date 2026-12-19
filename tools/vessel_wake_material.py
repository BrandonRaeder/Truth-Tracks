"""Original bounded optical wake approximation, not a fluid/ship-force solver.

Deep-water stationary gravity-wave dispersion and the two Kelvin stationary
branches motivate the phase/ray geometry. Pressure footprint, caustic cap,
strength, foam and finite trail are explicit uncalibrated appearance priors.
"""
import math

MAX_SOURCES=32
REFERENCES=['https://arxiv.org/abs/1309.6751','https://arxiv.org/abs/1404.2049']

def expression():
    inputs=['WakeCount']+[name for i in range(MAX_SOURCES) for name in (f'WakePose{i}',f'WakeShape{i}')]+['WakeKelvinOptical']
    code='if(WakeCount<0.5)return float4(0,0,0,0);\nfloat4 poses[32]={'+','.join(f'WakePose{i}' for i in range(MAX_SOURCES))+'};\n'
    code+='float4 shapes[32]={'+','.join(f'WakeShape{i}' for i in range(MAX_SOURCES))+'};\n'
    code+='''
// UV is Unreal horizontal world metres, pose.xy is the current source origin,
// pose.zw is its unit heading, shape=(length,beam,speed,draft), all SI.
float2 wakeSlope=0;float foam=0,variance=0;
float2 pixelDx=ddx(UV),pixelDy=ddy(UV);
int count=clamp((int)WakeCount,0,32);
[unroll]for(int i=0;i<32;i++) {
    if(i>=count)break;
    float4 shape=shapes[i];float speed=shape.z;
    if(speed<0.5||shape.x<2||shape.y<1)continue;
    float2 forward=poses[i].zw,side=float2(-forward.y,forward.x);
    float2 relative=UV-poses[i].xy;
    float x=dot(relative,forward),y=dot(relative,side);
    float behind=0.45*shape.x-x;
    float trail=min(600.0,max(4.0*shape.x,60.0*speed));
    if(behind<=0||behind>trail||abs(y)>0.36*behind+3.0*shape.y)continue;
    float start=smoothstep(0.0,max(2.0,0.5*shape.y),behind);
    float tail=1.0-smoothstep(0.8*trail,trail,behind);
    float kelvin=0.3535533905932738;
    float ray=abs(y)/max(behind,0.001);
    float edgeWidth=0.5*shape.y+0.015*behind;
    float outside=max(0.0,abs(y)-kelvin*behind)/edgeWidth;
    float envelope=start*tail*exp(-outside*outside)*sqrt(shape.y/(shape.y+behind));
    float r=min(ray,kelvin),delta=sqrt(max(0.0,1.0-8.0*r*r));
    float amplitude=min(0.25,0.10*speed*speed/9.80665*shape.w/shape.y);
    [unroll]for(int branch=0;branch<2;branch++) {
        if(branch==1&&r<0.005)continue;
        float tangent=branch==0?2.0*r/(1.0+delta):(1.0+delta)/(4.0*max(r,0.005));
        float cosine=rsqrt(1.0+tangent*tangent);
        float sine=tangent*cosine*(y<0?-1.0:1.0);
        float k=9.80665/(speed*speed*cosine*cosine);
        float sigmaX=max(0.4,0.25*shape.w),sigmaY=max(0.4,0.30*shape.y);
        float footprint=exp(-0.5*(pow(sigmaX*k*cosine,2.0)+pow(sigmaY*k*sine,2.0)));
        if(footprint<0.000001)continue;
        float a=amplitude*envelope*footprint*rsqrt(max(0.05,delta));
        float phase=k*(-behind*cosine+y*sine)+(branch==0?-0.7853981633974483:0.7853981633974483);
        float2 wavevector=k*(cosine*forward+sine*side);
        float2 pixel=float2(dot(wavevector,pixelDx),dot(wavevector,pixelDy));
        float filter=exp(-dot(pixel,pixel)/24.0);
        wakeSlope+=WakeKelvinOptical*a*cos(phase)*wavevector*filter;   // 0 when physical ship-wave fields are bound (ocean_material Kelvin)
        variance+=WakeKelvinOptical*0.5*a*a*dot(wavevector,wavevector)*(1.0-filter*filter);
    }
    // A separate centreline propeller-wash appearance prior. This is not
    // measured propulsor geometry, aeration, cavitation or wake-age tracking.
    float stern=-x-0.5*shape.x;
    if(stern>0) {
        float width=max(0.4,0.12*shape.y)+0.09*sqrt(stern*shape.y);
        float cross=y/width;
        float age=stern/max(speed,0.5);
        float wash=0.45*saturate(speed/4.0)*exp(-age/18.0-cross*cross)*smoothstep(0.0,2.0,stern)*tail;
        float2 cells=float2(stern-0.65*speed*Clock,y)/max(0.3,0.08*shape.y);
        float2 cell=floor(cells),fraction=frac(cells);fraction=fraction*fraction*(3.0-2.0*fraction);
        float4 hashes=0;
        [unroll]for(int corner=0;corner<4;corner++) {
            int2 index=(int2)cell+int2(corner&1,corner>>1);
            uint hash=asuint(index.x)*1664525u+asuint(index.y)*1013904223u+374761393u;
            hash^=hash>>16;hash*=2246822519u;hash^=hash>>13;hash*=3266489917u;hash^=hash>>16;
            hashes[corner]=(hash&16777215u)/16777216.0;
        }
        float noise=lerp(lerp(hashes.x,hashes.y,fraction.x),lerp(hashes.z,hashes.w,fraction.x),fraction.y);
        float cellSize=max(0.3,0.08*shape.y);
        float2 px=float2(-dot(pixelDx,forward),dot(pixelDx,side))/cellSize;
        float2 py=float2(-dot(pixelDy,forward),dot(pixelDy,side))/cellSize;
        float resolve=exp(-(dot(px,px)+dot(py,py))*2.0);
        foam+=wash*lerp(0.65,0.3+0.7*noise,resolve);
    }
}
float magnitude=length(wakeSlope);wakeSlope*=min(1.0,0.20/max(magnitude,0.000001));
return float4(wakeSlope,min(0.65,foam),min(0.04,variance));
'''
    return inputs,code

def branch_geometry(ray):
    """Independent double-precision stationary-ray and dispersion oracle."""
    if not math.isfinite(ray) or not 0<=ray<=1/math.sqrt(8):raise ValueError('Outside Kelvin stationary-ray domain')
    delta=math.sqrt(max(0,1-8*ray*ray))
    low=math.atan(2*ray/(1+delta))
    high=math.atan((1+delta)/(4*ray)) if ray else math.pi/2
    return low,high

def field(points,pose,shape,time=0):
    """Float64 optical-slope/foam oracle, excluding screen-space filtering.

    Same declared approximation with a separately expressed NumPy evaluation.
    It does not predict a measured hull's surface elevation or fluid forces.
    """
    import numpy as np
    points=np.asarray(points,float);pose=np.asarray(pose,float);shape=np.asarray(shape,float)
    if points.shape[-1:]!=(2,) or pose.shape!=(4,) or shape.shape!=(4,) or not np.isfinite(points).all() or not np.isfinite(pose).all() or not np.isfinite(shape).all() or not math.isfinite(time) or not 0<=time<=3600 or np.max(abs(points),initial=0)>100000 or np.max(abs(pose[:2]))>100000:raise ValueError('Invalid wake field input')
    if abs(np.linalg.norm(pose[2:])-1)>1e-6 or not 2<=shape[0]<=300 or not 1<=shape[1]<=80 or not 0<=shape[2]<=30 or not 0<shape[3]<=20:raise ValueError('Invalid wake source bounds')
    result=np.zeros((*points.shape[:-1],4));length,beam,speed,draft=shape
    if speed<.5:return result
    forward=pose[2:];side=np.array([-forward[1],forward[0]]);relative=points-pose[:2];x=relative@forward;y=relative@side
    behind=.45*length-x;trail=min(600,max(4*length,60*speed));valid=(behind>0)&(behind<=trail)&(abs(y)<=.36*behind+3*beam)
    smooth=lambda value:np.clip(value,0,1)**2*(3-2*np.clip(value,0,1))
    start=smooth(behind/max(2,.5*beam));tail=1-smooth((behind-.8*trail)/(.2*trail))
    outside=np.maximum(0,abs(y)-behind/math.sqrt(8))/(.5*beam+.015*behind)
    envelope=start*tail*np.exp(-outside**2)*np.sqrt(beam/(beam+np.maximum(behind,0)))
    r=np.minimum(abs(y)/np.maximum(behind,.001),1/math.sqrt(8));delta=np.sqrt(np.maximum(0,1-8*r*r))
    for branch in [0,1]:
        tangent=2*r/(1+delta) if branch==0 else (1+delta)/(4*np.maximum(r,.005));cosine=1/np.sqrt(1+tangent*tangent);sine=tangent*cosine*np.where(y<0,-1,1)
        k=9.80665/(speed*speed*cosine*cosine);pressure=np.exp(-.5*((max(.4,.25*draft)*k*cosine)**2+(max(.4,.3*beam)*k*sine)**2))
        a=min(.25,.1*speed*speed/9.80665*draft/beam)*envelope*pressure/np.sqrt(np.maximum(.05,delta))
        phase=k*(-behind*cosine+y*sine)+(-1 if branch==0 else 1)*math.pi/4
        active=valid&(pressure>=1e-6)&((r>=.005) if branch else True)
        result[...,:2]+=(a*np.cos(phase)*k*active)[...,None]*(cosine[...,None]*forward+sine[...,None]*side)
    stern=-x-.5*length;width=max(.4,.12*beam)+.09*np.sqrt(np.maximum(stern,0)*beam)
    wash=.45*min(1,speed/4)*np.exp(-np.maximum(stern,0)/speed/18-(y/width)**2)*smooth(stern/2)*tail
    cells=np.stack([stern-.65*speed*time,y],axis=-1)/max(.3,.08*beam);cell=np.floor(cells);fraction=cells-cell;fraction=smooth(fraction)
    def hashed(offset):
        index=(cell+offset).astype(np.int64);mask=np.uint64(0xffffffff)
        a=(index[...,0]&0xffffffff).astype(np.uint64);b=(index[...,1]&0xffffffff).astype(np.uint64)
        value=(a*1664525+b*1013904223+374761393)&mask
        value^=value>>16;value=(value*2246822519)&mask;value^=value>>13;value=(value*3266489917)&mask;value^=value>>16
        return (value&16777215).astype(float)/16777216
    noise=(1-fraction[...,1])*((1-fraction[...,0])*hashed([0,0])+fraction[...,0]*hashed([1,0]))+fraction[...,1]*((1-fraction[...,0])*hashed([0,1])+fraction[...,0]*hashed([1,1]))
    result[...,2]=np.minimum(.65,wash*(.3+.7*noise)*valid*(stern>0))
    magnitude=np.linalg.norm(result[...,:2],axis=-1);result[...,:2]*=np.minimum(1,.2/np.maximum(magnitude,1e-6))[...,None]
    return result
