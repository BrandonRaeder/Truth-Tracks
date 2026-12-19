"""Read actual saved original cloud/fog graphs, cache dimensions and byte hashes."""
import hashlib
import json
from pathlib import Path
import sys
import unreal

ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from cloud_material import (MATERIAL_PATH,FOG_PROBE_PATH,DEFAULTS,PERIODS,TEXTURES,ADVANCED,VIEW_INPUTS,STORM_VECTOR_DEFAULTS,
                            INCLUDES,SOURCE_FILES,conservative_expression,density_expression,emission_expression)
edit=unreal.MaterialEditingLibrary


def mip_bytes(size):
    # UE's bundled Python intentionally needs no NumPy for this saved-asset
    # audit. RGBA8 volume mips shrink all three dimensions at each level.
    return sum(max(1,size>>level)**3*4 for level in range(size.bit_length()))


def record(path):
    package=path.split('.')[0];file='Content/'+package.removeprefix('/Game/')+'.uasset'
    raw=(ROOT/file).read_bytes();return dict(path=path,file=file,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


mat=unreal.load_asset(MATERIAL_PATH);assert mat
assert mat.get_editor_property('material_domain')==unreal.MaterialDomain.MD_VOLUME
assert mat.get_editor_property('blend_mode')==unreal.BlendMode.BLEND_ADDITIVE
assert not mat.get_editor_property('is_sky')
assert mat.get_editor_property('used_with_volumetric_cloud')
nodes=list(edit.get_material_expressions(mat))
by_class={}
for node in nodes:by_class.setdefault(node.get_class().get_name(),[]).append(node)
expected=dict(MaterialExpressionWorldPosition=1,MaterialExpressionCloudSampleAttribute=1,
    MaterialExpressionViewProperty=len(VIEW_INPUTS),
    MaterialExpressionScalarParameter=len(DEFAULTS),MaterialExpressionVectorParameter=len(PERIODS)+len(STORM_VECTOR_DEFAULTS),
    MaterialExpressionTextureObjectParameter=len(TEXTURES),MaterialExpressionCustom=3,
    MaterialExpressionVolumetricAdvancedMaterialOutput=1,MaterialExpressionVolumetricAdvancedMaterialInput=1,
    MaterialExpressionSubstrateVolumetricFogCloudBSDF=1,MaterialExpressionConstant3Vector=1,MaterialExpressionConstant=1)
assert {key:len(value) for key,value in by_class.items()}==expected
parameters={str(node.get_editor_property('parameter_name')):node for node in by_class['MaterialExpressionScalarParameter']}
assert set(parameters)==set(DEFAULTS)
for name,value in DEFAULTS.items():assert abs(parameters[name].get_editor_property('default_value')-value)<1e-5
vectors={str(node.get_editor_property('parameter_name')):node for node in by_class['MaterialExpressionVectorParameter']}
assert set(vectors)==set(PERIODS)|set(STORM_VECTOR_DEFAULTS)
for node in vectors.values():
    value=node.get_editor_property('default_value');assert (value.r,value.g,value.b,value.a)==(0,0,0,0)

customs={str(node.get_editor_property('code')):node for node in by_class['MaterialExpressionCustom']}
custom_bindings={}
for expression,output in [(conservative_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT4),
                          (density_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT3),
                          (emission_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT3)]:
    names,code=expression;node=customs[code]
    assert list(node.get_editor_property('include_file_paths'))==INCLUDES
    assert node.get_editor_property('output_type')==output
    assert [str(v.get_editor_property('input_name')) for v in node.get_editor_property('inputs')]==names
    sources=edit.get_inputs_for_material_expression(mat,node);assert len(sources)==len(names) and all(sources)
    bound=dict(zip(names,sources,strict=True));custom_bindings[code]=bound
    assert bound['PositionCm']==by_class['MaterialExpressionWorldPosition'][0]
    if 'AltitudeCm' in bound:assert bound['AltitudeCm']==by_class['MaterialExpressionCloudSampleAttribute'][0]
    for name in set(names)&set(DEFAULTS):assert bound[name]==parameters[name]
    for name in set(names)&set(PERIODS):assert bound[name]==vectors[name]
    for name in set(names)&set(STORM_VECTOR_DEFAULTS):assert bound[name]==vectors[name]
advanced=by_class['MaterialExpressionVolumetricAdvancedMaterialOutput'][0]
for name,value in ADVANCED.items():
    actual=advanced.get_editor_property(name)
    assert abs(actual-value)<1e-6 if isinstance(value,float) else actual==value
adv_names=edit.get_material_expression_input_names(advanced);adv_nodes=edit.get_inputs_for_material_expression(mat,advanced)
assert dict(zip(adv_names,adv_nodes,strict=True))['ConservativeDensity']==customs[conservative_expression()[1]]
density=customs[density_expression()[1]];bound=custom_bindings[density_expression()[1]]
assert bound['Conservative']==by_class['MaterialExpressionVolumetricAdvancedMaterialInput'][0]
assert bound['ShadowDistanceCm']==by_class['MaterialExpressionCloudSampleAttribute'][0]
for name,prop in VIEW_INPUTS.items():
    assert bound[name].get_class().get_name()=='MaterialExpressionViewProperty'
    assert bound[name].get_editor_property('property')==getattr(unreal.MaterialExposedViewProperty,prop)
bsdf=by_class['MaterialExpressionSubstrateVolumetricFogCloudBSDF'][0]
assert not bsdf.get_editor_property('emissive_only')
assert edit.get_material_property_input_node(mat,unreal.MaterialProperty.MP_FRONT_MATERIAL)==bsdf
bsdf_names=edit.get_material_expression_input_names(bsdf);bsdf_nodes=edit.get_inputs_for_material_expression(mat,bsdf)
bsdf_bound=dict(zip(bsdf_names,bsdf_nodes,strict=True));assert bsdf_bound['Extinction']==density
albedo=bsdf_bound['Albedo'].get_editor_property('constant');assert all(abs(v-.995)<1e-6 for v in (albedo.r,albedo.g,albedo.b))
emission=customs[emission_expression()[1]];assert bsdf_bound['EmissiveColor']==emission
assert custom_bindings[emission_expression()[1]]['ExtinctionRGB']==density
assert bsdf_bound['AmbientOcclusion'].get_editor_property('r')==1.

texture_rows={}
texture_states={}
for name,declaration in TEXTURES.items():
    node=bound[name];assert node.get_class().get_name()=='MaterialExpressionTextureObjectParameter'
    assert str(node.get_editor_property('parameter_name'))==name
    texture=node.get_editor_property('texture');assert texture.get_path_name()==declaration['path']
    assert edit.get_material_default_texture_parameter_value(mat,name)==texture
    assert not texture.get_editor_property('srgb')
    assert texture.get_editor_property('filter')==unreal.TextureFilter.TF_TRILINEAR
    assert texture.get_editor_property('address_mode')==unreal.TextureAddress.TA_WRAP
    assert texture.get_editor_property('compression_settings')==unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP
    assert texture.get_editor_property('mip_gen_settings')==unreal.TextureMipGenSettings.TMGS_SIMPLE_AVERAGE
    assert texture.get_editor_property('never_stream')
    dimensions=unreal.TruthCloudNoiseLibrary.get_cloud_noise_dimensions(texture)
    dimensions=[dimensions.x,dimensions.y,dimensions.z]
    source_dimensions=unreal.TruthCloudNoiseLibrary.get_cloud_noise_source_dimensions(texture)
    source_dimensions=[source_dimensions.x,source_dimensions.y,source_dimensions.z]
    mips=unreal.TruthCloudNoiseLibrary.get_cloud_noise_mip_count(texture)
    pixel_format=unreal.TruthCloudNoiseLibrary.get_cloud_noise_pixel_format(texture)
    state=dict(path=texture.get_path_name(),platform_dimensions=dimensions,source_dimensions=source_dimensions,
               expected_dimensions=declaration['dimensions'],mip_count=mips,pixel_format=pixel_format)
    texture_states[name]=state
    unreal.log('TRUTHTRACKS_CLOUD_TEXTURE_STATE '+json.dumps(state))
    # Retain observed values even when a strict assertion rejects missing or
    # temporary platform data. Source dimensions never substitute for GPU data.
    (ROOT/'reports/cloud_texture_platform_state.json').write_text(json.dumps(texture_states,indent=2)+'\n')
    assert dimensions==declaration['dimensions'],state
    assert source_dimensions==dimensions,state
    assert mips==dimensions[0].bit_length(),state
    assert pixel_format in ('PF_B8G8R8A8','PF_R8G8B8A8'),pixel_format
    texture_rows[name]=dict(**record(texture.get_path_name()),dimensions=dimensions,mip_count=mips,pixel_format=pixel_format,
        srgb=False,address='wrap',filter='trilinear',gpu_bytes_with_mips=mip_bytes(dimensions[0]))
assert {t.get_path_name() for t in edit.get_used_textures(mat)}=={row['path'] for row in texture_rows.values()}
gpu_bytes=sum(row['gpu_bytes_with_mips'] for row in texture_rows.values());assert gpu_bytes<=10*1024**2

probe=unreal.load_asset(FOG_PROBE_PATH);assert probe
assert probe.get_editor_property('material_domain')==unreal.MaterialDomain.MD_SURFACE
assert probe.get_editor_property('blend_mode')==unreal.BlendMode.BLEND_OPAQUE
assert probe.get_editor_property('shading_model')==unreal.MaterialShadingModel.MSM_UNLIT
assert probe.get_editor_property('two_sided') and not probe.get_editor_property('is_sky')
probe_nodes=list(edit.get_material_expressions(probe));assert len(probe_nodes)==1
white=probe_nodes[0];assert white.get_class().get_name()=='MaterialExpressionConstant3Vector'
assert edit.get_material_property_input_node(probe,unreal.MaterialProperty.MP_EMISSIVE_COLOR)==white
value=white.get_editor_property('constant');assert (value.r,value.g,value.b)==(1,1,1)
assert list(edit.get_used_textures(probe))==[]

result=dict(schema_version=1,passed=True,material=record(mat.get_path_name()),textures=texture_rows,
    fog_probe=record(probe.get_path_name()),defaults=DEFAULTS,phase_periods_m=PERIODS,storm_vector_defaults=STORM_VECTOR_DEFAULTS,
    advanced=ADVANCED,total_gpu_noise_bytes_with_mips=gpu_bytes,
    source_sha256={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in SOURCE_FILES},
    noise_generation=json.loads((ROOT/'reports/cloud_noise_generation.json').read_text()),
    contract=dict(height='CloudSampleAttribute.Altitude centimetres ASL',
        noise_coordinates='WorldPosition east,-south,up metres plus normalized geographic/seed/advection phase',
        extinction_unit='inverse metres',type_ids={'off':0,'cumulus':1,'stratus':2,'storm':3,'cirrus':4},
        volume_noise_filter='view_pixel_and_guarded_native_nominal_ray_footprint_mips_v1',
        filter_scope='Explicit trilinear mip selection from camera distance, actual view size/tan-half-FOV and native cloud-pass configured nominal primary/shadow spacing. Not exact filtered nonlinear density or exact depth-clipped/capped interval integration. No derivatives or new native scenario uniforms.',
        storm_emission='Optional original density-weighted localized emission field, defaultoff. Position/radius in localENUmetres; RGB engine emission per metre bounded0..2000, radius0..10000m. Prescribed flash-scattering appearance, not a solved light source or calibrated lightning radiometry. No extinction/noise/profile/advection change.',
        type4='main base/thickness contains cirrus; optional upper deck suppressed',
        upper_layer='types1..3 optional upper cirrus in same material/component',
        time='No shader Time, wall-clock, history, frame random or per-scene noise texture allocation'),
    scope='Saved graph, texture dimensions/format/mip budget and source/package provenance only. Actual below/inside/above rendering, replay, shadows and performance require native captures. Procedural optical cloud density and multiple-scattering approximation; no weather forecast or calibrated cloud microphysics.')
folder=ROOT/'data/assets/atmosphere';folder.mkdir(parents=True,exist_ok=True)
(folder/'cloud_material.json').write_text(json.dumps(result,indent=2)+'\n')
(ROOT/'reports/cloud_materials.json').write_text(json.dumps(result,indent=2)+'\n')
unreal.log('TRUTHTRACKS_CLOUD_MATERIALS_AUDITED')
