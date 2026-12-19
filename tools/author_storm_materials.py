"""Author original rain and opaque emissive bolt materials, without launching UE."""
from pathlib import Path
import sys
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from storm_material import PATHS,RADIANCE_PARAMETERS,RAIN_MASK_CODE,RAIN_DEPTH_FADE_CM
edit=unreal.MaterialEditingLibrary;assets=unreal.EditorAssetLibrary;asset_tools=unreal.AssetToolsHelpers.get_asset_tools()

for kind,path in PATHS.items():
    package=path.split('.')[0];directory,name=package.rsplit('/',1)
    mat=assets.load_asset(package) if assets.does_asset_exist(package) else asset_tools.create_asset(name,directory,unreal.Material,unreal.MaterialFactoryNew())
    assert mat
    remaining=edit.get_num_material_expressions(mat)
    while remaining:
        edit.delete_all_material_expressions(mat);count=edit.get_num_material_expressions(mat);assert count<remaining;remaining=count
    mat.set_editor_property('material_domain',unreal.MaterialDomain.MD_SURFACE)
    mat.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_TRANSLUCENT if kind=='rain' else unreal.BlendMode.BLEND_OPAQUE)
    mat.set_editor_property('two_sided',True);mat.set_editor_property('is_sky',False)
    mat.set_editor_property('disable_depth_test',False)
    mat.set_editor_property('used_with_instanced_static_meshes',True)
    def node(cls,**props):
        n=edit.create_material_expression(mat,getattr(unreal,'MaterialExpression'+cls));assert n
        for key,value in props.items():n.set_editor_property(key,value)
        return n
    def link(a,pin,b,input):assert edit.connect_material_expressions(a,pin,b,input),input
    vertex=node('VertexColor');parameter,default=RADIANCE_PARAMETERS[kind]
    radiance=node('ScalarParameter',parameter_name=parameter,default_value=default)
    # VertexColor's combined RGB output is unnamed in installed UE5.8. The
    # separate scalar outputs are named R/G/B/A by the editing library.
    colour=node('Multiply');link(vertex,'',colour,'A');link(radiance,'',colour,'B')
    assert edit.connect_material_property(colour,'',unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    if kind=='rain':
        mat.set_editor_property('translucency_pass',unreal.MaterialTranslucencyPass.MTP_BEFORE_DOF)
        mat.set_editor_property('use_translucency_vertex_fog',True)
        mat.set_editor_property('apply_cloud_fogging',True)
        mat.set_editor_property('compute_fog_per_pixel',True)
        mat.set_editor_property('output_translucent_velocity',False)
        uv=node('TextureCoordinate',coordinate_index=0)
        mask=node('Custom',code=RAIN_MASK_CODE,output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        inputs=[]
        for name in ['UV','Alpha']:
            entry=unreal.CustomInput();entry.set_editor_property('input_name',name);inputs.append(entry)
        mask.set_editor_property('inputs',inputs);link(uv,'',mask,'UV');link(vertex,'A',mask,'Alpha')
        fade=node('DepthFade',fade_distance_default=RAIN_DEPTH_FADE_CM);link(mask,'',fade,'Opacity')
        assert edit.connect_material_property(fade,'',unreal.MaterialProperty.MP_OPACITY)
    edit.layout_material_expressions(mat);edit.recompile_material(mat);assert assets.save_loaded_asset(mat)
unreal.log('TRUTHTRACKS_STORM_MATERIALS_AUTHORED')
