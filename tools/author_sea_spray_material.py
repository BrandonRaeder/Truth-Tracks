"""MIT: author the original lit spray graph inside root's owned UE session."""
from pathlib import Path
import sys
import unreal

ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from sea_spray_material import PATH,DEPTH_FADE_CM,ROUGHNESS,SPECULAR,MASK_CODE,INPUT_NAMES

edit=unreal.MaterialEditingLibrary;assets=unreal.EditorAssetLibrary
package=PATH.split('.')[0];directory,name=package.rsplit('/',1)
mat=assets.load_asset(package) if assets.does_asset_exist(package) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(name,directory,unreal.Material,unreal.MaterialFactoryNew())
assert mat
remaining=edit.get_num_material_expressions(mat)
while remaining:
    edit.delete_all_material_expressions(mat);count=edit.get_num_material_expressions(mat);assert count<remaining;remaining=count
for key,value in dict(material_domain=unreal.MaterialDomain.MD_SURFACE,
    shading_model=unreal.MaterialShadingModel.MSM_DEFAULT_LIT,
    blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT,
    translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING,
    translucency_pass=unreal.MaterialTranslucencyPass.MTP_BEFORE_DOF,
    two_sided=True,is_sky=False,disable_depth_test=False,used_with_instanced_static_meshes=True,
    use_translucency_vertex_fog=True,apply_cloud_fogging=True,compute_fog_per_pixel=True,
    output_translucent_velocity=False).items():mat.set_editor_property(key,value)

def node(kind,**props):
    result=edit.create_material_expression(mat,getattr(unreal,'MaterialExpression'+kind));assert result
    for key,value in props.items():result.set_editor_property(key,value)
    return result

def link(source,pin,destination,input_name):
    assert edit.connect_material_expressions(source,pin,destination,input_name),input_name

vertex=node('VertexColor')
# Installed VertexColor combined RGB output is unnamed; A is named 'A'.
assert edit.connect_material_property(vertex,'',unreal.MaterialProperty.MP_BASE_COLOR)
roughness=node('Constant',r=ROUGHNESS);specular=node('Constant',r=SPECULAR)
assert edit.connect_material_property(roughness,'',unreal.MaterialProperty.MP_ROUGHNESS)
assert edit.connect_material_property(specular,'',unreal.MaterialProperty.MP_SPECULAR)
uv=node('TextureCoordinate',coordinate_index=0)
world=node('WorldPosition')
mask=node('Custom',code=MASK_CODE,output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1)
inputs=[]
for name in INPUT_NAMES:
    entry=unreal.CustomInput();entry.set_editor_property('input_name',name);inputs.append(entry)
mask.set_editor_property('inputs',inputs)
link(uv,'',mask,'UV');link(vertex,'A',mask,'Alpha');link(world,'XYZ',mask,'World')
fade=node('DepthFade',fade_distance_default=DEPTH_FADE_CM);link(mask,'',fade,'Opacity')
assert edit.connect_material_property(fade,'',unreal.MaterialProperty.MP_OPACITY)
edit.layout_material_expressions(mat);edit.recompile_material(mat);assert assets.save_loaded_asset(mat)
unreal.log('TRUTHTRACKS_SEA_SPRAY_MATERIAL_AUTHORED')
