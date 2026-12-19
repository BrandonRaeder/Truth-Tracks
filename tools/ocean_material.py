"""Original MIT expressions for deterministic spectral-water appearance.

Displacement samples the original physical height fields. Whitecaps and bubble
films are bounded optical approximations reconstructed at a few prior ages,
not a breaking solver or measured entrained-air population. No frame history.
"""

INCLUDES=['/Plugin/TruthOcean/TruthOceanSampling.ush',
          '/Plugin/TruthOcean/TruthOceanAppearance.ush']
DEFAULTS=dict(OceanWindU10=5.,OceanWindFromDeg=270.,OceanFetchM=20000.,
              OceanHs=.5,OceanFoamStrength=1.,OceanFoamThreshold=.22,OceanMicroDetail=1.,OceanWaterDarkening=1.)
MICRO_PHASE_VERSION=2
MICRO_PHASE_VECTOR_COUNT=8
MICRO_MODE_COUNT=32
MICRO_DIRECTION_BANK='wind_spread_stratified_radial32_v2'
VECTOR_DEFAULTS={f'OceanMicroPhase{i}':(0.,0.,0.,0.) for i in range(MICRO_PHASE_VECTOR_COUNT)}


def micro_wavelengths():
    """Exact original 32-mode authoring contract; no UE/NumPy dependency."""
    return [.045*1.52**(i+.25*(j-1.5)+.12*((((4*i+j+1)*.4142135623730951+.29)%1.)-.5))
            for i in range(8) for j in range(4)]


def micro_spec():
    return dict(micro_direction_bank=MICRO_DIRECTION_BANK,micro_frequency_bands=8,micro_directions_per_band=4,
                micro_phase_version=MICRO_PHASE_VERSION,micro_phase_vector_count=MICRO_PHASE_VECTOR_COUNT,
                micro_mode_count=MICRO_MODE_COUNT,micro_wavelengths_m=micro_wavelengths(),
                micro_dispersion='sqrt(9.80665*k+0.000074*k^3)',
                micro_slope_power='4 half-amplitude modes per original band; unchanged total slope variance')
VERTEX_DEFAULTS=dict(OceanGeometryLod=0.)
# Kelvin ship-wave fields (tools/ocean_mesh/wake_field.py, the same files the radar sea uses): one RGBA float texture per ship,
# R = height (m), G / B = slope along the ship's forward / port axes, on a ship-frame grid. Frame{i} = (pos x, pos y, forward x,
# forward y), Port{i} = (port x, port y, grid x0, grid y0), Grid{i} = (dx, 0, 0, 0); Unreal horizontal metres. Count 0 = none.
KELVIN_SOURCES=4
KELVIN_INPUTS=['KelvinCount']+[name for i in range(KELVIN_SOURCES) for name in (f'KelvinField{i}',f'KelvinFrame{i}',f'KelvinPort{i}',f'KelvinGrid{i}')]
HEIGHT_INPUTS=['UV','Fade','Clock','OceanLengths','MeshSpacing','OceanGeometryLod']+[f'OceanField{i}' for i in range(4)]+KELVIN_INPUTS
OPTICAL_INPUTS=['UV','Fade','Clock','OceanLengths']+list(DEFAULTS)+list(VECTOR_DEFAULTS)+[f'OceanField{i}' for i in range(4)]+['Wake']+KELVIN_INPUTS


def kelvin_code(want_slope):
    """HLSL: sum of the bound ship-wave fields at Unreal horizontal metres UV. Returns height (m) or the Unreal-axes slope."""
    code='float kelvinH=0;float2 kelvinS=0;int kelvinN=clamp((int)KelvinCount,0,%d);\n'%KELVIN_SOURCES
    for i in range(KELVIN_SOURCES):
        code+=f'''if(kelvinN>{i}) {{
    uint kw{i},kh{i};KelvinField{i}.GetDimensions(kw{i},kh{i});
    float2 kr{i}=UV-KelvinFrame{i}.xy;
    float2 kq{i}=float2(dot(kr{i},KelvinFrame{i}.zw),dot(kr{i},KelvinPort{i}.xy));
    float2 kt{i}=((kq{i}-KelvinPort{i}.zw)/max(KelvinGrid{i}.x,1e-3)+0.5)/float2(kw{i},kh{i});
    if(all(kt{i}>0.0)&&all(kt{i}<1.0)) {{
        float4 kf{i}=Texture2DSampleLevel(KelvinField{i},KelvinField{i}Sampler,kt{i},0);
        kelvinH+=kf{i}.r;kelvinS+=kf{i}.g*KelvinFrame{i}.zw+kf{i}.b*KelvinPort{i}.xy;
    }}
}}
'''
    return code
PIXEL_INPUTS=['OceanOptical','BaseNormal']


def expression_inputs(property_name):
    return HEIGHT_INPUTS if property_name=='MP_WORLD_POSITION_OFFSET' else PIXEL_INPUTS


def optical_expression():
    """One shared pixel-only node: EN slopes, unresolved variance, foam cover."""
    code='''
uint oceanWidth,oceanHeight;OceanField0.GetDimensions(oceanWidth,oceanHeight);
float2 oceanDimensions=float2(oceanWidth,oceanHeight);
float2 oceanP=float2(UV.x,-UV.y);
float wind=clamp(OceanWindU10,0.0,35.0);
float windAngle=(270.0-OceanWindFromDeg)*0.0174532925199433;
float2 downwind=float2(cos(windAngle),sin(windAngle));
float2 slope=0;float unresolved=0;float4 current=0;
float4 old0=0;float4 old1=0;float4 old2=0;
'''
    for i,axis in enumerate('xyzw'):
        code+=f'''
float period{i}=OceanLengths.{axis};
float2 oceanUV{i}=TruthOceanGridUV(oceanP,period{i},oceanDimensions);
float4 field{i}=Texture2DSample(OceanField{i},OceanField{i}Sampler,oceanUV{i});
current+=field{i};slope+=field{i}.gb;
unresolved+=TruthOceanIntrinsicVariance(OceanField{i},OceanField{i}Sampler,oceanUV{i});
// Frozen dispersive-band approximation, not exact prior-time FFT fields.
// For a travelling monochromatic wave this phase translation is exact.
float speed{i}=TruthOceanBandPhaseSpeed(period{i},float(oceanWidth),wind,OceanFetchM);
float2 rewind{i}=downwind*(speed{i}-.02*wind);
old0+=Texture2DSample(OceanField{i},OceanField{i}Sampler,TruthOceanGridUV(oceanP+rewind{i}*.65,period{i},oceanDimensions));
old1+=Texture2DSample(OceanField{i},OceanField{i}Sampler,TruthOceanGridUV(oceanP+rewind{i}*1.8,period{i},oceanDimensions));
old2+=Texture2DSample(OceanField{i},OceanField{i}Sampler,TruthOceanGridUV(oceanP+rewind{i}*4.0,period{i},oceanDimensions));
'''
    code+='''
float births=TruthOceanFoamBirth(current,OceanHs,OceanFoamThreshold,wind);
float remaining=1.0-.55*births;
remaining*=1.0-.42*TruthOceanFoamBirth(old0,OceanHs,OceanFoamThreshold,wind);
remaining*=1.0-.25*TruthOceanFoamBirth(old1,OceanHs,OceanFoamThreshold,wind);
remaining*=1.0-.10*TruthOceanFoamBirth(old2,OceanHs,OceanFoamThreshold,wind);
float2 filmP=oceanP-downwind*(.02*wind)*Clock;
float patch=TruthOceanFoamBreakup(filmP,downwind);
float bubbles=TruthOceanBubbleFilm(filmP);
float aged=saturate((1.0-remaining)*patch*bubbles*max(0.0,OceanFoamStrength));
// Fresh white water forms an optically dense crest before separating into
// the older thin bubble film. This is still appearance, not a breaking solver.
float fresh=saturate(.92*births*patch*max(0.0,OceanFoamStrength));
float foam=1.0-(1.0-aged)*(1.0-fresh);
// Keep the existing displacement/land-seam taper: no white film on dry edges.
float coastFade=smoothstep(.03,.45,saturate(Fade));
foam*=coastFade;
TruthOceanAddMicroSlopes(oceanP,OceanMicroPhase0,OceanMicroPhase1,OceanMicroPhase2,OceanMicroPhase3,
                         OceanMicroPhase4,OceanMicroPhase5,OceanMicroPhase6,OceanMicroPhase7,
                         wind,downwind,max(0.0,OceanMicroDetail),slope,unresolved);
// The pre-existing wake kernel uses Unreal east/south derivatives, while the
// ocean field uses ENU derivatives. Preserve its original kernel and convert
// only the receiving slope coordinates. Its Kelvin term is switched off (WakeKelvinOptical = 0) when ship-wave fields are bound;
// those fields displace the surface (WPO) and tilt it here.
slope+=float2(Wake.x,-Wake.y)*coastFade;
'''+kelvin_code(True)+'''// Ship-wave field slopes (Unreal axes -> ENU: north = -y).
slope+=float2(kelvinS.x,-kelvinS.y)*coastFade;
unresolved+=max(0.0,Wake.w)*coastFade;
foam+=(1.0-foam)*saturate(Wake.z)*coastFade;
return float4(slope,unresolved,foam);
'''
    return OPTICAL_INPUTS,code


def expressions():
    height='''uint oceanWidth,oceanHeight;OceanField0.GetDimensions(oceanWidth,oceanHeight);
float2 oceanDimensions=float2(oceanWidth,oceanHeight);
// UV1 comes from actual maximum incident edges on the submitted mesh. The
// per-material switch stays off for native Water tiles without this contract.
float geometryEdge=(OceanGeometryLod>.5 && MeshSpacing.y>.5)?max(0.0,MeshSpacing.x):0.0;
float z=0;
'''
    for i,axis in enumerate('xyzw'):
        height+=f'float2 oceanUV{i}=TruthOceanGridUV(float2(UV.x,-UV.y),OceanLengths.{axis},oceanDimensions);\n'
        height+=f'float oceanGeometryMip{i}=TruthOceanGeometryMip(geometryEdge,OceanLengths.{axis},float(oceanWidth));\n'
        height+=f'z+=Texture2DSampleLevel(OceanField{i},OceanField{i}Sampler,oceanUV{i},oceanGeometryMip{i}).r;\n'
    height+=kelvin_code(False)+'z+=kelvinH;\n'
    height+='return float3(0,0,z*100*Fade);'
    normal='''float z=max(BaseNormal.z,.1);
float2 slope=OceanOptical.xy*(1.0-.65*OceanOptical.w);
return normalize(float3(BaseNormal.x/z-slope.x,BaseNormal.y/z+slope.y,1));'''
    roughness='return lerp(clamp(pow(pow(.08,4.0)+max(0.0,OceanOptical.z),.25),.08,.45),.53,OceanOptical.w);'
    # SLW opacity mixes the lit surface with the water volume. Constant foam
    # albedo avoids multiplying coverage twice; unfoamed opacity remains zero.
    color='return float3(.62,.66,.64);'
    opacity='return saturate(OceanOptical.w);'
    return HEIGHT_INPUTS,[(height,'MP_WORLD_POSITION_OFFSET'),(normal,'MP_NORMAL'),
                          (roughness,'MP_ROUGHNESS'),(color,'MP_BASE_COLOR'),(opacity,'MP_OPACITY')]
