"""MIT. Author /Game/Materials/InlandWaterV4/M_InlandWaterV4 (run inside UnrealEditor-Cmd -run=pythonscript; runner
tools/run_author_inland_water_v4.py). New asset: the shared M_InlandWater is not changed (native falls back to it).

Single Layer Water for lakes, rivers and context-ring lakes (Source/TruthTracks/TruthInlandWaterV4.cpp binds it):
- Gravity waves: the declared 32-band fetch-limited JONSWAP modes (LakeWaves.h, `Wave<i>` / `WaveAmplitude<i>`), now
  limited per pixel by the LOCAL upwind fetch (`FetchTexture`, native sweep over every rendered water surface): bands
  longer than the local fetch-limited peak (omega_p = 22 (g^2 / (U F))^(1/3)) fade out, so sheltered lee shores are calm
  and open water carries the long waves. A slow domain warp (3 m on 19 m) breaks the plane-wave periodicity.
- Short ripples: six octaves of 3D value noise (0.08-1.4 m), elongated across the wind and travelling downwind at their
  capillary-gravity phase speed, slope variance from the local wind; wind gusts ("cat's paws") from a 42 m noise field
  advected with the wind leave glassy patches that mirror the shore. Local wind = U x shelter(F) x gust.
- Rivers: per-vertex flow (TexCoord1, m/s, UE frame) advects every pattern with a two-phase flow map (2 s period,
  contrast-preserving cross-fade); flow turbulence adds ripples; foam (Opacity, `FoamTint`) at rapids (TexCoord2.x),
  along banks/obstacles in moving water, and as a thin wind-dependent waterline line on exposed lake shores.
- Every wave/ripple term is filtered by its pixel footprint (smooth in distance; no band): unresolved slope variance
  goes to roughness, capped at `RoughnessMax` (default .2) so screen-space reflections of sky and shore never switch off
  at mid distance (UE fades SSR out above ~.3). Fresnel from the water IOR (specular .255 -> F0 .02).
- Optics: `ScatteringPerCm` / `AbsorptionPerCm` / `PhaseG` per body (tools/prepare_inland_water_v4.py fit from imagery
  colour + climate priors). All animation uses the explicit `SimulationTime` (previous-frame WPO from
  `PreviousSimulationTime`): deterministic with the dataset clock.
"""
import sys
from pathlib import Path

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lake_wave_material import expressions as lake_expressions  # noqa: E402

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
MATERIAL = '/Game/Materials/InlandWaterV4/M_InlandWaterV4'

SURFACE = r'''
// InlandWaterV4 surface (MIT, original). Returns float4(slope dX, slope dY (UE frame), roughness, foam).
#define IW4_HC(ix,iy,iz,OUT) { uint h_=uint(ix)*73856093u^uint(iy)*19349663u^uint(iz)*83492791u; h_=(h_^(h_>>16))*0x45d9f3bu; h_=(h_^(h_>>16))*0x45d9f3bu; h_^=h_>>16; OUT=float(h_&0x00ffffffu)*(1.0/16777216.0); }
#define IW4_VN(X,N,D) { float3 x_=(X); float3 i_=floor(x_); float3 f_=x_-i_; int3 c_=int3(i_); \
  float3 u_=f_*f_*f_*(f_*(f_*6.0-15.0)+10.0); float2 du_=30.0*f_.xy*f_.xy*(f_.xy*(f_.xy-2.0)+1.0); \
  float a_,b_,c0_,d_,e_,f0_,g_,h0_; \
  IW4_HC(c_.x,c_.y,c_.z,a_) IW4_HC(c_.x+1,c_.y,c_.z,b_) IW4_HC(c_.x,c_.y+1,c_.z,c0_) IW4_HC(c_.x+1,c_.y+1,c_.z,d_) \
  IW4_HC(c_.x,c_.y,c_.z+1,e_) IW4_HC(c_.x+1,c_.y,c_.z+1,f0_) IW4_HC(c_.x,c_.y+1,c_.z+1,g_) IW4_HC(c_.x+1,c_.y+1,c_.z+1,h0_) \
  float k1_=b_-a_,k2_=c0_-a_,k3_=e_-a_,k4_=a_-b_-c0_+d_,k5_=a_-c0_-e_+g_,k6_=a_-b_-e_+f0_,k7_=-a_+b_+c0_-d_+e_-f0_-g_+h0_; \
  N=a_+k1_*u_.x+k2_*u_.y+k3_*u_.z+k4_*u_.x*u_.y+k5_*u_.y*u_.z+k6_*u_.z*u_.x+k7_*u_.x*u_.y*u_.z; \
  D=du_*float2(k1_+k4_*u_.y+k6_*u_.z+k7_*u_.y*u_.z,k2_+k5_*u_.z+k4_*u_.x+k7_*u_.z*u_.x); }
%(ARRAYS)s
float2 P=WP.xy*0.01;
float fw=max(max(length(ddx(P)),length(ddy(P))),1e-4);   // pixel footprint, metres (smooth across triangles)
float t=Clock;
float U=max(Wind.z,0.0);
float2 wd=dot(Wind.xy,Wind.xy)>1e-8?normalize(Wind.xy):float2(1,0);
// Local upwind fetch (native sweep over all rendered water); the body mean outside the field.
float F=max(BodyFetch,1.0);
float2 fuv=(P-FetchRect.xy)*FetchRect.zw;
if(FetchRect.z>0.0&&all(fuv>0.0)&&all(fuv<1.0))F=Texture2DSampleLevel(FetchTex,FetchTexSampler,fuv,0.0).r;
F=max(F,0.5);
float shelter=0.35+0.65*pow(saturate(F/70.0),0.6);          // wind recovers downwind of the upwind shore
float gn,gn2;float2 gd;
float2 gq=(P-wd*(0.6*U*t))/42.0;
IW4_VN(float3(gq,t*0.02),gn,gd)
IW4_VN(float3(gq*2.7+11.3,t*0.05),gn2,gd)
float gust=lerp(0.45,1.4,smoothstep(0.1,0.9,0.65*gn+0.35*gn2));
float Ul=U*shelter*gust;
float wscale=U>0.05?saturate(Ul/U):0.0;
float2 flow=Flow;float sp=length(flow);float turb=saturate(Turb.x);
// Flow-map advection drags each pattern by flow x 2 s before the cross-fade resets it: at the ~3 m/s of steep streams that
// stretched ripples and foam into regular bands across the channel. Patterns advect at <= 1 m/s; foam / roughness keep sp.
float2 flowAdv=flow*min(1.0,1.0/max(sp,1e-3));
const float PER=2.0;
float ph0=frac(t/PER);float lw0=1.0-abs(2.0*ph0-1.0);
int layers=sp>0.02?2:1;
float wa,wb;float2 wdd;
IW4_VN(float3(P/19.0,3.7+t*0.03),wa,wdd)
IW4_VN(float3(P/19.0+23.1,9.1+t*0.03),wb,wdd)
float2 warp=(float2(wa,wb)-0.5)*3.0;
float wpk=22.0*pow(9.80665*9.80665/(max(U,0.3)*F),1.0/3.0);   // local fetch-limited peak (rad/s)
float rip=RippleGain*(0.004*smoothstep(0.3,3.0,Ul)+0.008*saturate((Ul-3.0)/7.0));
rip+=0.003*saturate(sp/1.5)*saturate(sp/1.5)*(1.0+2.0*turb);
float2 slope=0;float unresolved=0;float wsum=0;
[loop] for(int L=0;L<layers;++L) {
  float ph=frac(t/PER+0.5*L);
  float lw=layers==1?1.0:(L==0?lw0:1.0-lw0);
  float2 Q=P-flowAdv*(ph*PER)+(L==1?float2(37.1,11.7):float2(0,0));
  float2 s=0;
  float2 Qw=Q+warp;
  [unroll] for(int i=0;i<32;++i) {
    float4 w=waves[i];float k=length(w.xy);
    // Plane modes shorter than ~1.5 m read as a regular cross-hatch: the noise ripples carry those scales.
    float a=amplitudes[i].x*smoothstep(0.7,1.0,w.z/wpk)*sqrt(wscale)*smoothstep(4.0,9.0,6.2832/max(k,1e-4)*4.0);
    float phase=dot(Qw,w.xy)-w.z*t+w.w;
    float kf=k*fw;float filt=exp(-kf*kf/24.0);
    float2 ga=a*w.xy;
    s+=ga*cos(phase)*filt;unresolved+=lw*0.5*dot(ga,ga)*(1.0-filt*filt);
  }
  [unroll] for(int o=0;o<6;++o) {
    float Lm=1.4*pow(0.58,float(o));
    float c=sqrt(9.80665*Lm/6.2832+0.0728*6.2832/(1000.0*Lm));
    float rot=0.5*sin(float(o)*2.4);
    float2 ea=float2(cos(rot)*wd.x-sin(rot)*wd.y,sin(rot)*wd.x+cos(rot)*wd.y);float2 eb=float2(-ea.y,ea.x);
    float2 R=Q-ea*(0.8*c*t);
    float n;float2 d;
    // Wind-frame anisotropy, then a per-octave lattice rotation (golden angle) so value-noise cells never align.
    float u0=dot(R,ea)/Lm,v0=dot(R,eb)/(Lm*1.8);float th=float(o)*2.39996+0.7;float cs=cos(th),sn=sin(th);
    IW4_VN(float3(cs*u0-sn*v0,sn*u0+cs*v0,t*c/Lm*0.35+float(o)*7.13),n,d)
    float sj=sqrt(max(rip,0.0)*(0.08+0.05*float(o)));
    float du=d.x*cs+d.y*sn,dv=-d.x*sn+d.y*cs;
    float2 g=(du/Lm)*ea+(dv/(Lm*1.8))*eb;
    float kf=6.2832*fw/Lm;float filt=exp(-kf*kf/24.0);
    s+=(sj*Lm/1.1)*g*filt;unresolved+=lw*sj*sj*(1.0-filt*filt);
  }
  slope+=lw*s;wsum+=lw*lw;
}
slope*=rsqrt(max(wsum,1e-4));
float r=min(pow(pow(0.03,4.0)+unresolved,0.25),RoughMax);
// Foam: thin contact line, exposed-shore wind foam, rapids, banks/obstacles in moving water.
float shoreD=saturate(Fade)*4.0;
float cov=saturate(F/300.0)*smoothstep(2.0,7.0,Ul)*(1.0-smoothstep(0.1,1.2,shoreD));
cov+=0.12*(1.0-smoothstep(0.0,0.3,shoreD));
// Whitewater needs fast AND turbulent flow: a steep mountain stream is 'turbulent' along its whole length, and turb alone
// (x0.85) covered every stream in an even pale-white sheet once the foam pattern averaged out with distance.
cov+=0.5*turb*smoothstep(0.8,2.5,sp)+0.3*smoothstep(1.5,3.5,sp);
cov+=0.55*(1.0-smoothstep(0.2,1.6,shoreD))*smoothstep(0.35,1.5,sp);
// Whitewater is patchy: in fast reaches (Manning ~3 m/s on steep streams) the terms above passed 1 and the foam pattern
// filled the whole channel at full opacity - an opaque white ribbon. Coverage is capped so clear water dominates.
cov=saturate(min(cov,0.3)*FoamGain);
float foam=0;
if(cov>0.002) {
  float2 fdir=sp>0.02?flow/sp:wd;float2 fnr=float2(-fdir.y,fdir.x);
  float acc=0,accw=0;
  [loop] for(int L=0;L<layers;++L) {
    float ph=frac(t/PER+0.5*L);float lw=layers==1?1.0:(L==0?lw0:1.0-lw0);
    float2 Q=P-flowAdv*(ph*PER)+(L==1?float2(37.1,11.7):float2(0,0));
    // near-isotropic flecks: streaks elongated along an inferred flow direction lay across narrow channels where it is off
    float3 X=float3(dot(Q,fdir)/1.3,dot(Q,fnr)/1.0,t*0.12);
    float n1,n2;float2 dd;
    IW4_VN(X,n1,dd)
    IW4_VN(X*float3(3.1,3.1,1.7)+5.3,n2,dd)
    acc+=lw*(0.65*n1+0.35*n2);accw+=lw;
  }
  float pn=acc/max(accw,1e-4);
  foam=0.8*lerp(smoothstep(0.0,0.25,pn-(1.0-cov)),cov*0.5,saturate((fw-0.05)/0.4));
}
// Flowing water is never a mirror: riffles over the bed roughen it with speed and turbulence (a narrow stream at r 0.03
// mirrored the bright sky as a uniform white ribbon). Still lakes keep their wind-driven roughness.
r=max(r,min(RoughMax,0.05+0.08*saturate(sp/1.5)+0.05*turb*saturate(sp/0.5)));
r=lerp(r,0.55,foam);
return float4(slope,r,saturate(foam));
'''

NORMAL = 'return normalize(float3(-S.x,-S.y,1.0));'


def node(mat, kind, **props):
    n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
    for k, v in props.items():
        n.set_editor_property(k, v)
    return n


def connect(a, b, pin, out=''):
    assert EDIT.connect_material_expressions(a, out, b, pin), (a.get_name(), b.get_name(), pin, out)


def custom(mat, code, kind, sources, desc='InlandWaterV4'):
    c = node(mat, 'Custom', output_type=kind, code=code, description=desc)
    inputs = []
    for name, _, _ in sources:
        item = unreal.CustomInput(); item.set_editor_property('input_name', name); inputs.append(item)
    c.set_editor_property('inputs', inputs)
    for name, source, out in sources:
        connect(source, c, name, out)
    return c


def scalar(mat, name, value):
    return node(mat, 'ScalarParameter', parameter_name=name, default_value=value)


def vector(mat, name, rgba):
    return node(mat, 'VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*rgba))


def output(expr, prop, out=''):
    assert EDIT.connect_material_property(expr, out, prop), prop


def author():
    mat = ASSETS.load_asset(MATERIAL) if ASSETS.does_asset_exist(MATERIAL) else None
    if not mat:
        folder, name = MATERIAL.rsplit('/', 1)
        mat = TOOLS.create_asset(name, folder, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
    remaining = EDIT.get_num_material_expressions(mat)
    while remaining:
        EDIT.delete_all_material_expressions(mat)
        count = EDIT.get_num_material_expressions(mat); assert count < remaining; remaining = count
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_OPAQUE)
    mat.set_editor_property('tangent_space_normal', False)
    mat.set_editor_property('two_sided', False)
    mat.set_editor_property('max_world_position_offset_displacement', 300.)

    world = node(mat, 'WorldPosition')
    xy = node(mat, 'ComponentMask', r=True, g=True, b=False, a=False); connect(world, xy, '', 'XYZ')
    uv = node(mat, 'Divide', const_b=100.0); connect(xy, uv, 'A')
    vcol = node(mat, 'VertexColor')
    flow = node(mat, 'TextureCoordinate', coordinate_index=1)
    turb = node(mat, 'TextureCoordinate', coordinate_index=2)
    clock = scalar(mat, 'SimulationTime', 0.)
    previous = scalar(mat, 'PreviousSimulationTime', 0.)
    shore_power = scalar(mat, 'ShorePower', 1.)
    waves = {f'Wave{i}': vector(mat, f'Wave{i}', (0, 0, 0, 0)) for i in range(32)}
    amps = {f'WaveAmplitude{i}': vector(mat, f'WaveAmplitude{i}', (0, 0, 0, 0)) for i in range(32)}
    wind = vector(mat, 'WindVector', (1, 0, 3, 0))
    rect = vector(mat, 'FetchRect', (0, 0, 0, 0))
    body_fetch = scalar(mat, 'BodyFetchM', 300.)
    ripple = scalar(mat, 'RippleGain', 1.)
    foam_gain = scalar(mat, 'FoamGain', 1.)
    rough_max = scalar(mat, 'RoughnessMax', .2)
    default_tex = ASSETS.load_asset('/Game/Materials/Textures/T_OceanFieldZero'); assert default_tex
    fetch_tex = node(mat, 'TextureObjectParameter', parameter_name='FetchTexture', texture=default_tex,
                     sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)

    arrays = 'float4 waves[32]={' + ','.join(f'Wave{i}' for i in range(32)) + '};\n'
    arrays += 'float4 amplitudes[32]={' + ','.join(f'WaveAmplitude{i}' for i in range(32)) + '};\n'
    code = SURFACE.replace('%(ARRAYS)s', arrays)
    sources = [('WP', world, ''), ('Fade', vcol, 'R'), ('Flow', flow, ''), ('Turb', turb, ''), ('Clock', clock, ''),
               ('Wind', wind, 'RGBA'), ('FetchRect', rect, 'RGBA'), ('FetchTex', fetch_tex, ''), ('BodyFetch', body_fetch, ''),
               ('RippleGain', ripple, ''), ('FoamGain', foam_gain, ''), ('RoughMax', rough_max, '')]
    sources += [(k, v, 'RGBA') for k, v in waves.items()] + [(k, v, 'RGBA') for k, v in amps.items()]
    surface = custom(mat, code, unreal.CustomMaterialOutputType.CMOT_FLOAT4, sources, 'InlandWaterV4 surface')
    normal = custom(mat, NORMAL, unreal.CustomMaterialOutputType.CMOT_FLOAT3, [('S', surface, '')], 'InlandWaterV4 normal')
    rough = node(mat, 'ComponentMask', r=False, g=False, b=True, a=False); connect(surface, rough, '')
    foam = node(mat, 'ComponentMask', r=False, g=False, b=False, a=True); connect(surface, foam, '')
    foam_tint = vector(mat, 'FoamTint', (.8, .8, .78, 1))

    output(foam_tint, unreal.MaterialProperty.MP_BASE_COLOR, 'RGB')
    output(node(mat, 'Constant', r=.255), unreal.MaterialProperty.MP_SPECULAR)
    output(rough, unreal.MaterialProperty.MP_ROUGHNESS)
    output(foam, unreal.MaterialProperty.MP_OPACITY)
    output(normal, unreal.MaterialProperty.MP_NORMAL)

    water = node(mat, 'SingleLayerWaterMaterialOutput')
    connect(vector(mat, 'ScatteringPerCm', (.000025, .000060, .000045, 1)), water, 'ScatteringCoefficients', 'RGB')
    connect(vector(mat, 'AbsorptionPerCm', (.00045, .00012, .000065, 1)), water, 'AbsorptionCoefficients', 'RGB')
    connect(scalar(mat, 'PhaseG', .0), water, 'PhaseG')
    # Scene colour seen through the water: 1 for lakes (their bed is coloured wet by the ground shader); rivers / inferred
    # streams set less (TruthInlandWaterV3: the ground under a centre-line stream keeps its dry, often pale, land colour and
    # read as a white ribbon through a few cm of clear water).
    connect(scalar(mat, 'BehindWaterScale', 1.), water, 'ColorScaleBehindWater')

    # Geometry: the declared lake modes (unchanged LakeWaves model), mesh-spacing filtered, explicit current/previous clocks.
    inputs, codes = lake_expressions()
    displacement = next(c for c, prop in codes if prop == 'MP_WORLD_POSITION_OFFSET')
    def wpo(clock_node):
        src = [('UV', uv, ''), ('Fade', vcol, 'R'), ('Clock', clock_node, ''), ('ShorePower', shore_power, ''), ('Spacing', vcol, 'G')]
        src += [(k, waves[k] if k.startswith('Wave') and not k.startswith('WaveAmplitude') else amps[k], 'RGBA') for k in inputs[5:]]
        assert [s[0] for s in src] == inputs
        return custom(mat, displacement, unreal.CustomMaterialOutputType.CMOT_FLOAT3, src, 'InlandWaterV4 displacement')
    switch = node(mat, 'PreviousFrameSwitch')
    connect(wpo(clock), switch, 'Current Frame'); connect(wpo(previous), switch, 'Previous Frame')
    output(switch, unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)

    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_SINGLE_LAYER_WATER)
    EDIT.layout_material_expressions(mat)
    EDIT.recompile_material(mat)
    assert ASSETS.save_loaded_asset(mat)


author()
unreal.log('TRUTHTRACKS_INLAND_WATER_V4_AUTHORED')
