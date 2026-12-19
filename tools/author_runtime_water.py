"""Author a runtime-ready native Single Layer Water material.

Optical coefficients and wave amplitudes are preview priors, not measurements.
No editor functions are used when locations are loaded by the game.
"""
import unreal
import os

assets = unreal.EditorAssetLibrary
edit = unreal.MaterialEditingLibrary
native=os.environ.get('TT_NATIVE_WATER_MATERIAL')=='1'
inland=os.environ.get('TT_INLAND_WATER_MATERIAL')=='1'
wakes=os.environ.get('TT_VESSEL_WAKE_MATERIAL')=='1'
spectral=os.environ.get('TT_SPECTRAL_OCEAN_MATERIAL')=='1'
if spectral and (inland or wakes):raise ValueError('Select the spectral coastal variant directly; it already includes optical vessel wakes')
if wakes and inland:raise ValueError('Vessel wakes currently require coastal water')
if inland and native:raise ValueError('Select only one water material kind')
name='M_InlandWater' if inland else 'M_NativeWater' if native else 'M_RuntimeWater'
if wakes:name+='_VesselWakes'
if spectral:name+='_Spectral'
path = '/Game/Materials/'+name
material = assets.load_asset(path) if assets.does_asset_exist(path) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, '/Game/Materials', unreal.Material, unreal.MaterialFactoryNew())
# Keep intermediate automatic recompiles valid while the old water output is
# removed. Restore SingleLayerWater only after all new graph inputs exist.
material.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
# UE 5.8's bulk delete iterates the collection it mutates and can leave nodes
# behind. Drain it fully before adding the single required water output.
remaining=edit.get_num_material_expressions(material)
while remaining:
    edit.delete_all_material_expressions(material)
    count=edit.get_num_material_expressions(material)
    assert count<remaining, 'Material expression cleanup made no progress'
    remaining=count
material.set_editor_property('blend_mode', unreal.BlendMode.BLEND_OPAQUE)
material.set_editor_property('tangent_space_normal', False)
if native:material.set_editor_property('used_with_water',True)


def node(cls):
    return edit.create_material_expression(material, cls)


def scalar(value):
    result = node(unreal.MaterialExpressionConstant)
    result.set_editor_property('r', value)
    return result


def vector(rgb):
    result = node(unreal.MaterialExpressionConstant3Vector)
    result.set_editor_property('constant', unreal.LinearColor(*rgb, 1))
    return result


def output(expression, prop):
    assert edit.connect_material_property(expression, '', prop)


output(vector((0, 0, 0)), unreal.MaterialProperty.MP_BASE_COLOR)
output(scalar(.255), unreal.MaterialProperty.MP_SPECULAR)  # F0 ~ .0204
output(scalar(0), unreal.MaterialProperty.MP_OPACITY)
water = node(unreal.MaterialExpressionSingleLayerWaterMaterialOutput)
def optical_parameter(default,name):
    if not inland:return vector(default)
    result=node(unreal.MaterialExpressionVectorParameter)
    result.set_editor_property('parameter_name',name)
    result.set_editor_property('default_value',unreal.LinearColor(*default,1))
    return result
phase=scalar(.35)
if inland:
    phase=node(unreal.MaterialExpressionScalarParameter);phase.set_editor_property('parameter_name','PhaseG');phase.set_editor_property('default_value',.35)
# Native coefficients are inverse centimetres: preferential red absorption.
for expr, name in [(optical_parameter((.000025, .000060, .000045),'ScatteringPerCm'), 'ScatteringCoefficients'),
                   (optical_parameter((.00045, .00012, .000065),'AbsorptionPerCm'), 'AbsorptionCoefficients'),
                   (phase, 'PhaseG'), (scalar(1), 'ColorScaleBehindWater')]:
    if spectral and name in ('ScatteringCoefficients','AbsorptionCoefficients'):
        # Optical scenario control: less subsurface return and greater red/green
        # absorption retain a dark deep-ocean body under bright foam/reflections.
        dark=node(unreal.MaterialExpressionScalarParameter)
        dark.set_editor_property('parameter_name','OceanWaterDarkening');dark.set_editor_property('default_value',1.)
        if name=='ScatteringCoefficients':
            altered=node(unreal.MaterialExpressionDivide)
            assert edit.connect_material_expressions(expr,'',altered,'A');assert edit.connect_material_expressions(dark,'',altered,'B')
        else:
            square_root=node(unreal.MaterialExpressionSquareRoot)
            assert edit.connect_material_expressions(dark,'',square_root,'')
            altered=node(unreal.MaterialExpressionMultiply)
            assert edit.connect_material_expressions(expr,'',altered,'A');assert edit.connect_material_expressions(square_root,'',altered,'B')
        expr=altered
    assert edit.connect_material_expressions(expr, '', water, name), name

# ProceduralMeshComponent stores texture coordinates in a half-float buffer.
# Metre-valued UVs therefore lose 12.5--50 cm at typical scene offsets, folding
# short ripple phases into the triangle grid. Position attributes retain float
# precision. All water meshes are stationary horizontally; WPO changes Z only.
position=node(unreal.MaterialExpressionWorldPosition)
xy=node(unreal.MaterialExpressionComponentMask)
for channel in ['r','g','b','a']:xy.set_editor_property(channel,channel in ['r','g'])
assert edit.connect_material_expressions(position,'XYZ',xy,'')
uv=node(unreal.MaterialExpressionDivide)
edit.connect_material_expressions(xy,'',uv,'A');edit.connect_material_expressions(scalar(100),'',uv,'B')
fade = node(unreal.MaterialExpressionVertexColor)
fade_output='R'
if native:
    edge=node(unreal.MaterialExpressionScalarParameter);edge.set_editor_property('parameter_name','ContextEdgeHalfSizeM');edge.set_editor_property('default_value',0)
    fade=node(unreal.MaterialExpressionCustom);fade.set_editor_property('output_type',unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    fade.set_editor_property('code','if(HalfSize<=0)return 1;float d=HalfSize-max(abs(UV.x),abs(UV.y));float t=saturate(d/20.0);return t*t*(3-2*t);')
    inputs=[]
    for name in ('UV','HalfSize'):
        item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
    fade.set_editor_property('inputs',inputs)
    edit.connect_material_expressions(uv,'',fade,'UV');edit.connect_material_expressions(edge,'',fade,'HalfSize');fade_output=''
clock = node(unreal.MaterialExpressionScalarParameter)
clock.set_editor_property('parameter_name', 'SimulationTime')
clock.set_editor_property('default_value', 0)
macro_slopes=None
coastal_wind={}
if not inland and not spectral and os.environ.get('TT_COASTAL_OPTICS_V1')!='1':
    for key,value in (('CoastalWindU10',5.),('CoastalWindFromDeg',270.)):
        coastal_wind[key]=node(unreal.MaterialExpressionScalarParameter)
        coastal_wind[key].set_editor_property('parameter_name',key);coastal_wind[key].set_editor_property('default_value',value)
if not inland:
    macro_slopes=node(unreal.MaterialExpressionScalarParameter)
    macro_slopes.set_editor_property('parameter_name','CoastalMacroSlopes')
    macro_slopes.set_editor_property('default_value',1.)
shared = '''
float k1=6.28318530718/24.0, k2=6.28318530718/9.0;
float2 d1=float2(0.8,0.6), d2=float2(-0.28,0.96);
float p1=k1*dot(UV,d1)-sqrt(9.80665*k1)*Clock;
float p2=k2*dot(UV,d2)-sqrt(9.80665*k2)*Clock+1.3;
'''
if inland:shared=shared.replace('/24.0','/6.0').replace('/9.0','/2.0')
optical = shared + '''
// Optical slopes are shared across native/runtime/context meshes. Only the
// geometry displacement uses the seam taper; tapering normals as well created
// a visibly flat rectangular ocean patch. Far slopes are unresolved detail,
// not displacement or a force-coupled ocean simulation.
float2 slope=0;
float unresolved=0;
// Integrate each sinusoid over an approximate Gaussian pixel footprint.
// Variance 1/12 matches a box pixel's second moment; unresolved slope energy
// broadens the BRDF instead of flickering as undersampled stripe highlights.
float phases[2]={p1,p2};
float2 slopes[2]={0.12*k1*d1,0.035*k2*d2};
[unroll]for(int i=0;i<2;i++) {
    float2 footprint=float2(ddx(phases[i]),ddy(phases[i]));
    float filter=exp(-dot(footprint,footprint)/24.0);
    slope+=slopes[i]*cos(phases[i])*filter*CoastalMacroSlopes;
    unresolved+=0.5*dot(slopes[i],slopes[i])*(1-filter*filter);
}
// A small original directional ripple band breaks up the previous single
// repeated ripple train. These amplitudes are appearance priors, not a
// measured wind spectrum. All phases use the explicit simulation clock.
[unroll]for(int i=0;i<8;i++) {
    float wavelength=0.31*pow(1.38,float(i));
    float k=6.28318530718/wavelength;
    float angle=-0.927295+0.85*sin(float(i)*2.399963);
    float2 direction=float2(cos(angle),sin(angle));
    float phase=k*dot(UV,direction)-sqrt(9.80665*k)*Clock+float(i)*1.618034;
    float2 footprint=float2(ddx(phase),ddy(phase));
    float filter=exp(-dot(footprint,footprint)/24.0);
    float amplitude=0.025;
    slope+=amplitude*cos(phase)*direction*filter;
    unresolved+=0.5*amplitude*amplitude*(1-filter*filter);
}
'''
coastal_v2=not inland and not spectral and os.environ.get('TT_COASTAL_OPTICS_V1')!='1'
COASTAL_V2_INCLUDE='/Plugin/TruthOcean/TruthCoastalWavesV2.ush'
if coastal_v2:
    # Coastal optics V2 (Plugins/TruthOcean/Shaders/TruthCoastalWavesV2.ush): wind-driven, non-repeating multi-scale
    # slopes with footprint filtering; replaces the two coherent swell slopes + eight ripple trains above that printed
    # a diagonal lattice. Displacement (WPO, ship-coupled swell modes) is unchanged. TT_COASTAL_OPTICS_V1=1 re-authors V1.
    optical='''float2 slope=0;
float unresolved=0;
TCW2CoastalOptics(UV,Clock,CoastalWindU10,CoastalWindFromDeg,CoastalMacroSlopes,slope,unresolved);
'''
if inland:
    # Sheltered standing-water preview, independent of sea level and tides.
    # These amplitudes are appearance priors, not a calibrated wind spectrum.
    optical=optical.replace('0.12*k1','0.012*k1').replace('0.035*k2','0.0035*k2').replace('amplitude=0.025','amplitude=0.012').replace('*CoastalMacroSlopes','')
codes=[
    (shared+('return float3(0,0,Fade*(0.012*sin(p1)+0.0035*sin(p2))*100.0);' if inland else 'return float3(0,0,Fade*(0.12*sin(p1)+0.035*sin(p2))*100.0);'), unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET),
    (optical+'return normalize(float3(-slope,1));', unreal.MaterialProperty.MP_NORMAL),
    (optical+'return pow(pow(0.08,4.0)+unresolved,0.25);', unreal.MaterialProperty.MP_ROUGHNESS)]
parameters={}
previous_clock=None
wake_field=None
spectral_inputs=[]
spectral_parameters={}
spectral_property_inputs={}
spectral_optical=None
if wakes or spectral:
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from vessel_wake_material import expression
    wake_inputs,wake_code=expression();wake_field=node(unreal.MaterialExpressionCustom)
    wake_field.set_editor_property('output_type',unreal.CustomMaterialOutputType.CMOT_FLOAT4);wake_field.set_editor_property('code',wake_code)
    inputs=[]
    for key in ['UV','Clock']+wake_inputs:
        entry=unreal.CustomInput();entry.set_editor_property('input_name',key);inputs.append(entry)
    wake_field.set_editor_property('inputs',inputs)
    edit.connect_material_expressions(uv,'',wake_field,'UV');edit.connect_material_expressions(clock,'',wake_field,'Clock')
    for key in wake_inputs:
        scalar_key=key in ('WakeCount','WakeKelvinOptical')
        value=node(unreal.MaterialExpressionScalarParameter if scalar_key else unreal.MaterialExpressionVectorParameter)
        value.set_editor_property('parameter_name',key);value.set_editor_property('default_value',(1. if key=='WakeKelvinOptical' else 0.) if scalar_key else unreal.LinearColor(0,0,0,0))
        edit.connect_material_expressions(value,'' if scalar_key else 'RGBA',wake_field,key)
if spectral:
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from ocean_material import expressions as spectral_expressions,expression_inputs,optical_expression,DEFAULTS,VECTOR_DEFAULTS,VERTEX_DEFAULTS,INCLUDES
    spectral_inputs,spectral_codes=spectral_expressions()
    codes=[(code,getattr(unreal.MaterialProperty,prop)) for code,prop in spectral_codes]
    spectral_property_inputs={getattr(unreal.MaterialProperty,prop):expression_inputs(prop) for code,prop in spectral_codes}
    default=assets.load_asset('/Game/Materials/Textures/T_OceanFieldZero');assert default
    for index in range(4):
        field=node(unreal.MaterialExpressionTextureObjectParameter)
        field.set_editor_property('parameter_name',f'OceanField{index}');field.set_editor_property('texture',default)
        field.set_editor_property('sampler_type',unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        spectral_parameters[f'OceanField{index}']=field
    # Kelvin ship-wave fields (tools/ocean_material.py KELVIN_INPUTS): textures bound per clip by TruthVesselWakes
    from ocean_material import KELVIN_SOURCES
    kc=node(unreal.MaterialExpressionScalarParameter);kc.set_editor_property('parameter_name','KelvinCount');kc.set_editor_property('default_value',0.)
    spectral_parameters['KelvinCount']=kc
    for index in range(KELVIN_SOURCES):
        field=node(unreal.MaterialExpressionTextureObjectParameter)
        field.set_editor_property('parameter_name',f'KelvinField{index}');field.set_editor_property('texture',default)
        field.set_editor_property('sampler_type',unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        spectral_parameters[f'KelvinField{index}']=field
        for stem in ('KelvinFrame','KelvinPort','KelvinGrid'):
            value=node(unreal.MaterialExpressionVectorParameter);value.set_editor_property('parameter_name',f'{stem}{index}')
            value.set_editor_property('default_value',unreal.LinearColor(0,0,0,0));spectral_parameters[f'{stem}{index}']=value
    lengths=node(unreal.MaterialExpressionVectorParameter);lengths.set_editor_property('parameter_name','OceanLengths')
    lengths.set_editor_property('default_value',unreal.LinearColor(47.3,211.7,947.9,4273.1))
    spectral_parameters['OceanLengths']=lengths
    spectral_parameters['BaseNormal']=node(unreal.MaterialExpressionVertexNormalWS)
    mesh_spacing=node(unreal.MaterialExpressionTextureCoordinate)
    mesh_spacing.set_editor_property('coordinate_index',1)
    spectral_parameters['MeshSpacing']=mesh_spacing
    for key,value in {**DEFAULTS,**VERTEX_DEFAULTS}.items():
        parameter=node(unreal.MaterialExpressionScalarParameter)
        parameter.set_editor_property('parameter_name',key);parameter.set_editor_property('default_value',value)
        spectral_parameters[key]=parameter
    # Eight complete float4 bindings carry all32 independent native phases.
    # RGB-only pins would silently discard every fourth elapsed phase.
    assert list(VECTOR_DEFAULTS)==[f'OceanMicroPhase{i}' for i in range(8)]
    for key,value in VECTOR_DEFAULTS.items():
        parameter=node(unreal.MaterialExpressionVectorParameter)
        parameter.set_editor_property('parameter_name',key);parameter.set_editor_property('default_value',unreal.LinearColor(*value))
        spectral_parameters[key]=parameter
    # Keep all derivative/noise work pixel-only, and evaluate it once for the
    # normal, roughness and surface film outputs. Physical vertex displacement
    # has no dependency on this node or a screen-space footprint.
    appearance_inputs,appearance_code=optical_expression()
    spectral_optical=node(unreal.MaterialExpressionCustom)
    spectral_optical.set_editor_property('output_type',unreal.CustomMaterialOutputType.CMOT_FLOAT4)
    spectral_optical.set_editor_property('code',appearance_code)
    spectral_optical.set_editor_property('include_file_paths',INCLUDES)
    inputs=[]
    for key in appearance_inputs:
        entry=unreal.CustomInput();entry.set_editor_property('input_name',key);inputs.append(entry)
    spectral_optical.set_editor_property('inputs',inputs)
    bindings={'UV':(uv,''),'Fade':(fade,fade_output),'Clock':(clock,'')}
    bindings['Wake']=(wake_field,'')
    bindings.update({key:(value,'RGBA' if key=='OceanLengths' or key in VECTOR_DEFAULTS or key.startswith(('KelvinFrame','KelvinPort','KelvinGrid')) else '') for key,value in spectral_parameters.items()})
    for key in appearance_inputs:
        value,pin=bindings[key];assert edit.connect_material_expressions(value,pin,spectral_optical,key)
    spectral_parameters['OceanOptical']=spectral_optical
    material.set_editor_property('max_world_position_offset_displacement',2000.)
if wakes:
    def wake_surface(code,prop,kind):
        custom=node(unreal.MaterialExpressionCustom);custom.set_editor_property('output_type',kind);custom.set_editor_property('code',code)
        entry=unreal.CustomInput();entry.set_editor_property('input_name','Wake');custom.set_editor_property('inputs',[entry]);edit.connect_material_expressions(wake_field,'',custom,'Wake');output(custom,prop)
    wake_surface('return Wake.z>0.0?float3(0.65,0.69,0.70):float3(0,0,0);',unreal.MaterialProperty.MP_BASE_COLOR,unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    wake_surface('return Wake.z;',unreal.MaterialProperty.MP_OPACITY,unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    codes=[(code.replace('return normalize(float3(-slope,1));','slope+=Wake.xy;return normalize(float3(-slope,1));').replace('return pow(pow(0.08,4.0)+unresolved,0.25);','return lerp(pow(pow(0.08,4.0)+unresolved+Wake.w,0.25),0.35,Wake.z);'),prop) for code,prop in codes]
if inland:
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from lake_wave_material import expressions
    inland_inputs,inland_codes=expressions()
    codes=[(code,getattr(unreal.MaterialProperty,prop)) for code,prop in inland_codes]
    material.set_editor_property('max_world_position_offset_displacement',300.)
    for name in inland_inputs[3:]:
        if name=='Spacing':continue
        value=node(unreal.MaterialExpressionScalarParameter if name=='ShorePower' else unreal.MaterialExpressionVectorParameter)
        value.set_editor_property('parameter_name',name)
        value.set_editor_property('default_value',1. if name=='ShorePower' else unreal.LinearColor(0,0,0,0))
        parameters[name]=value
    previous_clock=node(unreal.MaterialExpressionScalarParameter)
    previous_clock.set_editor_property('parameter_name','PreviousSimulationTime')
    previous_clock.set_editor_property('default_value',0.)
for code, prop in codes:
    custom = node(unreal.MaterialExpressionCustom)
    scalar_output=spectral and prop in (unreal.MaterialProperty.MP_ROUGHNESS,unreal.MaterialProperty.MP_OPACITY)
    custom.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT1 if scalar_output else unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    custom.set_editor_property('code', code)
    if spectral and prop==unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET:
        custom.set_editor_property('include_file_paths',['/Plugin/TruthOcean/TruthOceanSampling.ush'])
    inputs=[]
    optical_prop=not spectral and not inland and prop!=unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET
    if coastal_v2 and optical_prop:custom.set_editor_property('include_file_paths',[COASTAL_V2_INCLUDE])
    for name in (spectral_property_inputs[prop] if spectral else inland_inputs if inland else ('UV', 'Fade', 'Clock')+(('CoastalMacroSlopes',) if prop!=unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET else ())+(tuple(coastal_wind) if optical_prop else ())+(('Wake',) if wakes and prop!=unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET else ())):
        entry=unreal.CustomInput()
        entry.set_editor_property('input_name', name)
        inputs.append(entry)
    custom.set_editor_property('inputs', inputs)
    if spectral:
        bindings={'UV':(uv,''),'Fade':(fade,fade_output),'Clock':(clock,'')}
        bindings.update({key:(value,'RGBA' if key=='OceanLengths' or key in VECTOR_DEFAULTS or key.startswith(('KelvinFrame','KelvinPort','KelvinGrid')) else '') for key,value in spectral_parameters.items()})
        for key in spectral_property_inputs[prop]:
            value,pin=bindings[key];assert edit.connect_material_expressions(value,pin,custom,key)
    else:
        assert edit.connect_material_expressions(uv, '', custom, 'UV')
        assert edit.connect_material_expressions(fade, fade_output, custom, 'Fade')
        assert edit.connect_material_expressions(clock, '', custom, 'Clock')
    if macro_slopes and not spectral and prop!=unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET:
        assert edit.connect_material_expressions(macro_slopes,'',custom,'CoastalMacroSlopes')
        for key,value in coastal_wind.items():assert edit.connect_material_expressions(value,'',custom,key)
    if wakes and prop!=unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET:assert edit.connect_material_expressions(wake_field,'',custom,'Wake')
    if inland:assert edit.connect_material_expressions(fade,'G',custom,'Spacing')
    for name,value in parameters.items():assert edit.connect_material_expressions(value,'' if name=='ShorePower' else 'RGBA',custom,name)
    if inland and prop==unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET:
        previous=node(unreal.MaterialExpressionCustom);previous.set_editor_property('output_type',unreal.CustomMaterialOutputType.CMOT_FLOAT3)
        previous.set_editor_property('code',code);previous.set_editor_property('inputs',inputs)
        for name,value,pin in [('UV',uv,''),('Fade',fade,fade_output),('Spacing',fade,'G'),('Clock',previous_clock,'')]+[(name,value,'' if name=='ShorePower' else 'RGBA') for name,value in parameters.items()]:
            assert edit.connect_material_expressions(value,pin,previous,name)
        switch=node(unreal.MaterialExpressionPreviousFrameSwitch)
        assert edit.connect_material_expressions(custom,'',switch,'Current Frame')
        assert edit.connect_material_expressions(previous,'',switch,'Previous Frame')
        output(switch,prop)
    else:output(custom, prop)
material.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_SINGLE_LAYER_WATER)
edit.layout_material_expressions(material)
edit.recompile_material(material)
assert assets.save_loaded_asset(material)
unreal.log('TRUTHTRACKS_'+('INLAND' if inland else 'NATIVE' if native else 'RUNTIME')+'_WATER_MATERIAL_AUTHORED'+('_VESSEL_WAKES' if wakes else ''))
