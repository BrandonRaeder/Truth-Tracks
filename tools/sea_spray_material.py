"""Original MIT: textureless lit sea-spray sheet contract; no material clock.

The native actor owns spatial placement, seed and explicit shutter time. This
mask is an optical appearance approximation, not a droplet/breaking-wave model.
"""
import math

PATH='/Game/Materials/M_TruthSeaSpray.M_TruthSeaSpray'
DEPTH_FADE_CM=35.
ROUGHNESS=.7
SPECULAR=.2
SOURCE_FILES=['tools/sea_spray_material.py','tools/author_sea_spray_material.py','tools/audit_sea_spray_material.py']
INPUT_NAMES=['UV','Alpha','World']
MASK_MODEL='sparse_world_plumes_v2'

MASK_CODE=r'''float3 worldM=World*float3(.01,-.01,.01);
float2 worldSeed=float2(worldM.x+.619*worldM.y,worldM.z+.173*worldM.y)*.20;
float noise=0,normalizer=0;
[unroll] for(int octave=0;octave<3;++octave) {
    float frequency=octave==0?4.0:octave==1?9.3:21.7;
    float amplitude=octave==0?1.0:octave==1?.5:.25;
    float2 coordinate=UV*float2(frequency,frequency*.7)+worldSeed+float2(17.13+13.7*octave,31.57+7.1*octave);
    int2 cell=int2(floor(coordinate));float2 f=frac(coordinate);float2 w=f*f*(3-2*f);
    uint4 x=uint4(cell.x,cell.x+1,cell.x,cell.x+1);
    uint4 y=uint4(cell.y,cell.y,cell.y+1,cell.y+1);
    uint4 h=x*0x8da6b343u^y*0xd8163841u;
    h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;
    float4 value=float4(h)*(1.0/4294967296.0);
    float n=lerp(lerp(value.x,value.y,w.x),lerp(value.z,value.w,w.x),w.y);
    // Replace unresolved fraying with its mean rather than screen-space dither.
    float footprint=max(length(ddx(coordinate)),length(ddy(coordinate)));
    float resolved=1-smoothstep(.25,.6,footprint);
    noise+=amplitude*lerp(.5,n,resolved);normalizer+=amplitude;
}
noise/=normalizer;
// A few narrow, curved vertical filaments replace the old filled oval.
// World anchoring decorrelates neighbouring sheets without a material clock.
float phase=7*UV.x+.35*UV.y*UV.y+.17*(.067*worldM.x+.041*worldM.y)+.22*(noise-.5)*UV.y;
float distanceToPlume=abs(frac(phase)-.5);
float width=lerp(.075,.018,saturate(UV.y));
float pixelPhase=max(abs(ddx(phase)),abs(ddy(phase)));
float aa=max(.002,.5*pixelPhase);
float filament=1-smoothstep(width-aa,width+aa,distanceToPlume);
filament=lerp(2*width,filament,1-smoothstep(.20,.55,pixelPhase));
float fragments=smoothstep(.43,.67,noise);
float height=smoothstep(0,.035,UV.y)*(1-smoothstep(.45,1,UV.y))*(.35+.65*(1-saturate(UV.y)));
float edge=smoothstep(0,.025,UV.x)*smoothstep(0,.025,1-UV.x);
return .24*saturate(Alpha)*filament*fragments*height*edge;'''


def _smooth(a,b,value):
    t=min(1.,max(0.,(value-a)/(b-a)))
    return t*t*(3-2*t)


def _hash(x,y):
    value=((x*0x8da6b343)^(y*0xd8163841))&0xffffffff
    value^=value>>16;value=value*0x7feb352d&0xffffffff
    value^=value>>15;value=value*0x846ca68b&0xffffffff
    return (value^(value>>16))/4294967296.


def mask_reference(uv,alpha=1.,pixel_uv=0.,world_cm=(0.,0.,0.)):
    """Scalar CPU shape reference, float64; not bitwise GPU float32 proof."""
    u,v=uv
    world=(world_cm[0]*.01,-world_cm[1]*.01,world_cm[2]*.01)
    seed=((world[0]+.619*world[1])*.2,(world[2]+.173*world[1])*.2)
    total=0.
    for octave,(frequency,amplitude) in enumerate([(4.,1.),(9.3,.5),(21.7,.25)]):
        x=u*frequency+seed[0]+17.13+13.7*octave;y=v*frequency*.7+seed[1]+31.57+7.1*octave
        ix,iy=math.floor(x),math.floor(y)
        wx=_smooth(0,1,x-ix);wy=_smooth(0,1,y-iy)
        lo=_hash(ix,iy)*(1-wx)+_hash(ix+1,iy)*wx
        hi=_hash(ix,iy+1)*(1-wx)+_hash(ix+1,iy+1)*wx
        resolved=1-_smooth(.25,.6,frequency*pixel_uv)
        total+=amplitude*(.5*(1-resolved)+(lo*(1-wy)+hi*wy)*resolved)
    noise=total/1.75
    phase=7*u+.35*v*v+.17*(.067*world[0]+.041*world[1])+.22*(noise-.5)*v
    distance=abs(phase-math.floor(phase)-.5)
    width=.075+(.018-.075)*min(1.,max(0.,v))
    pixel_phase=7*pixel_uv;aa=max(.002,.5*pixel_phase)
    filament=1-_smooth(width-aa,width+aa,distance)
    resolved=1-_smooth(.20,.55,pixel_phase)
    filament=2*width*(1-resolved)+filament*resolved
    fragments=_smooth(.43,.67,noise)
    height=_smooth(0,.035,v)*(1-_smooth(.45,1,v))*(.35+.65*(1-min(1.,max(0.,v))))
    edge=_smooth(0,.025,u)*_smooth(0,.025,1-u)
    return .24*min(1.,max(0.,alpha))*filament*fragments*height*edge
