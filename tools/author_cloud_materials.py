"""Author only original TruthClouds and the isolated unlit fog probe in UE.

Run by the root coordinator after the TruthAtmosphere module build. This file
does not launch Unreal, touch water assets, or use engine cloud content.
"""
import json
from pathlib import Path
import sys
import unreal

ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from cloud_material import (MATERIAL_PATH,FOG_PROBE_PATH,DEFAULTS,PERIODS,TEXTURES,ADVANCED,VIEW_INPUTS,STORM_VECTOR_DEFAULTS,
                            INCLUDES,conservative_expression,density_expression,emission_expression)

edit=unreal.MaterialEditingLibrary;assets=unreal.EditorAssetLibrary;asset_tools=unreal.AssetToolsHelpers.get_asset_tools()
noise_record=json.loads((ROOT/'reports/cloud_noise_generation.json').read_text());assert noise_record['passed']


def get_asset(path,cls,factory):
    package=path.split('.')[0];directory,name=package.rsplit('/',1)
    return assets.load_asset(package) if assets.does_asset_exist(package) else asset_tools.create_asset(name,directory,cls,factory)


textures={}
for name,record in TEXTURES.items():
    texture=get_asset(record['path'],unreal.VolumeTexture,unreal.VolumeTextureFactory());assert texture
    assert unreal.TruthCloudNoiseLibrary.fill_cloud_noise(texture,(ROOT/record['raw_file']).as_posix(),record['dimensions'][0])
    dims=unreal.TruthCloudNoiseLibrary.get_cloud_noise_source_dimensions(texture)
    assert [dims.x,dims.y,dims.z]==record['dimensions']
    assert assets.save_loaded_asset(texture);textures[name]=texture


def material(path):
    mat=get_asset(path,unreal.Material,unreal.MaterialFactoryNew());assert mat
    remaining=edit.get_num_material_expressions(mat)
    while remaining:
        edit.delete_all_material_expressions(mat);count=edit.get_num_material_expressions(mat)
        assert count<remaining;remaining=count
    return mat


mat=material(MATERIAL_PATH)
mat.set_editor_property('material_domain',unreal.MaterialDomain.MD_VOLUME)
mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_ADDITIVE)
mat.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
mat.set_editor_property('two_sided',True);mat.set_editor_property('is_sky',False)
mat.set_editor_property('used_with_volumetric_cloud',True)


def node(cls,**props):
    result=edit.create_material_expression(mat,getattr(unreal,'MaterialExpression'+cls))
    assert result
    for key,value in props.items():result.set_editor_property(key,value)
    return result


def link(source,pin,destination,input_name):assert edit.connect_material_expressions(source,pin,destination,input_name),input_name


position=node('WorldPosition');altitude=node('CloudSampleAttribute')
bindings={'PositionCm':(position,'XYZ'),'AltitudeCm':(altitude,'Altitude')}
bindings['ShadowDistanceCm']=(altitude,'ShadowSampleDistance')
for name,prop in VIEW_INPUTS.items():bindings[name]=(node('ViewProperty',property=getattr(unreal.MaterialExposedViewProperty,prop)),'')
for name,value in DEFAULTS.items():bindings[name]=(node('ScalarParameter',parameter_name=name,default_value=value),'')
for name in PERIODS:bindings[name]=(node('VectorParameter',parameter_name=name,default_value=unreal.LinearColor(0,0,0,0)),'RGBA')
for name,value in STORM_VECTOR_DEFAULTS.items():bindings[name]=(node('VectorParameter',parameter_name=name,default_value=unreal.LinearColor(*value)),'RGBA')
for name,texture in textures.items():bindings[name]=(node('TextureObjectParameter',parameter_name=name,texture=texture,sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR),'')


def custom(expression,output):
    names,code=expression;result=node('Custom',code=code,output_type=output,include_file_paths=INCLUDES)
    inputs=[]
    for name in names:
        entry=unreal.CustomInput();entry.set_editor_property('input_name',name);inputs.append(entry)
    result.set_editor_property('inputs',inputs)
    for name in names:link(*bindings[name],result,name)
    return result


conservative=custom(conservative_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT4)
advanced=node('VolumetricAdvancedMaterialOutput',**ADVANCED);link(conservative,'',advanced,'ConservativeDensity')
cached=node('VolumetricAdvancedMaterialInput');bindings['Conservative']=(cached,'ConservativeDensity as Float4')
density=custom(density_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT3)
bindings['ExtinctionRGB']=(density,'')
emission=custom(emission_expression(),unreal.CustomMaterialOutputType.CMOT_FLOAT3)
bsdf=node('SubstrateVolumetricFogCloudBSDF',emissive_only=False)
albedo=node('Constant3Vector',constant=unreal.LinearColor(.995,.995,.995,1))
ao=node('Constant',r=1.)
link(albedo,'',bsdf,'Albedo');link(density,'',bsdf,'Extinction');link(emission,'',bsdf,'EmissiveColor');link(ao,'',bsdf,'AmbientOcclusion')
assert edit.connect_material_property(bsdf,'',unreal.MaterialProperty.MP_FRONT_MATERIAL)
edit.layout_material_expressions(mat);edit.recompile_material(mat);assert assets.save_loaded_asset(mat)

# Explicit white radiance target for the native exponential-fog probe. Legacy
# unlit auto-converts to Substrate in the installed project configuration.
probe=material(FOG_PROBE_PATH)
probe.set_editor_property('material_domain',unreal.MaterialDomain.MD_SURFACE)
probe.set_editor_property('blend_mode',unreal.BlendMode.BLEND_OPAQUE)
probe.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT)
probe.set_editor_property('two_sided',True);probe.set_editor_property('is_sky',False)
white=edit.create_material_expression(probe,unreal.MaterialExpressionConstant3Vector)
white.set_editor_property('constant',unreal.LinearColor(1,1,1,1))
assert edit.connect_material_property(white,'',unreal.MaterialProperty.MP_EMISSIVE_COLOR)
edit.layout_material_expressions(probe);edit.recompile_material(probe);assert assets.save_loaded_asset(probe)
unreal.log('TRUTHTRACKS_CLOUD_MATERIALS_AUTHORED')
