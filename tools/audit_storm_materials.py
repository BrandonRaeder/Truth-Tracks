"""Audit actual original storm graphs and source/package provenance in saved UE assets."""
import hashlib
import json
from pathlib import Path
import sys
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from storm_material import PATHS,RADIANCE_PARAMETERS,RAIN_MASK_CODE,RAIN_DEPTH_FADE_CM,SOURCE_FILES
edit=unreal.MaterialEditingLibrary;rows={}


def assert_output_name(destination,source,expected):
    observed=edit.get_input_node_output_name_for_material_expression(destination,source)
    # UE Python versions expose bool+out FString as either the tuple or the
    # successful output value. Both must resolve to the exact required pin.
    if isinstance(observed,tuple):
        assert len(observed)==2 and observed[0] is True,observed
        observed=observed[1]
    assert observed==expected,(observed,expected)


for kind,path in PATHS.items():
    mat=unreal.load_asset(path);assert mat
    assert mat.get_editor_property('material_domain')==unreal.MaterialDomain.MD_SURFACE
    assert mat.get_editor_property('shading_model')==unreal.MaterialShadingModel.MSM_UNLIT
    assert mat.get_editor_property('blend_mode')==(unreal.BlendMode.BLEND_TRANSLUCENT if kind=='rain' else unreal.BlendMode.BLEND_OPAQUE)
    assert mat.get_editor_property('two_sided') and not mat.get_editor_property('is_sky') and not mat.get_editor_property('disable_depth_test')
    assert mat.get_editor_property('used_with_instanced_static_meshes')
    assert list(edit.get_used_textures(mat))==[]
    nodes=list(edit.get_material_expressions(mat));classes={}
    for node in nodes:classes.setdefault(node.get_class().get_name(),[]).append(node)
    expected=dict(MaterialExpressionVertexColor=1,MaterialExpressionScalarParameter=1,MaterialExpressionMultiply=1)
    if kind=='rain':expected.update(MaterialExpressionTextureCoordinate=1,MaterialExpressionCustom=1,MaterialExpressionDepthFade=1)
    assert {name:len(n) for name,n in classes.items()}==expected
    vertex=classes['MaterialExpressionVertexColor'][0];scalar=classes['MaterialExpressionScalarParameter'][0]
    assert list(edit.get_material_expression_output_names(vertex))==['','R','G','B','A']
    parameter,default=RADIANCE_PARAMETERS[kind]
    assert str(scalar.get_editor_property('parameter_name'))==parameter and scalar.get_editor_property('default_value')==default
    colour=classes['MaterialExpressionMultiply'][0]
    assert edit.get_material_property_input_node(mat,unreal.MaterialProperty.MP_EMISSIVE_COLOR)==colour
    assert list(edit.get_inputs_for_material_expression(mat,colour))==[vertex,scalar]
    assert_output_name(colour,vertex,'')
    if kind=='rain':
        assert mat.get_editor_property('translucency_pass')==unreal.MaterialTranslucencyPass.MTP_BEFORE_DOF
        assert mat.get_editor_property('use_translucency_vertex_fog') and mat.get_editor_property('apply_cloud_fogging') and mat.get_editor_property('compute_fog_per_pixel')
        assert not mat.get_editor_property('output_translucent_velocity')
        uv=classes['MaterialExpressionTextureCoordinate'][0];assert uv.get_editor_property('coordinate_index')==0
        mask=classes['MaterialExpressionCustom'][0]
        assert mask.get_editor_property('code')==RAIN_MASK_CODE and list(mask.get_editor_property('include_file_paths'))==[]
        assert [str(i.get_editor_property('input_name')) for i in mask.get_editor_property('inputs')]==['UV','Alpha']
        assert list(edit.get_inputs_for_material_expression(mat,mask))==[uv,vertex]
        assert_output_name(mask,vertex,'A')
        fade=classes['MaterialExpressionDepthFade'][0];assert fade.get_editor_property('fade_distance_default')==RAIN_DEPTH_FADE_CM
        assert edit.get_material_property_input_node(mat,unreal.MaterialProperty.MP_OPACITY)==fade
        assert list(edit.get_inputs_for_material_expression(mat,fade))==[mask,None]
    file='Content/'+path.split('.')[0].removeprefix('/Game/')+'.uasset';raw=(ROOT/file).read_bytes()
    rows[kind]=dict(path=path,file=file,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
        material_domain='surface',shading='unlit',blend='translucent' if kind=='rain' else 'opaque',
        two_sided=True,depth_test=True,material_time=False,textures=0,radiance_parameter=parameter,radiance_default=default)
result=dict(passed=True,schema_version=1,materials=rows,source_sha256={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in SOURCE_FILES},
    rain_mask_code_sha256=hashlib.sha256(RAIN_MASK_CODE.encode()).hexdigest(),rain_depth_fade_cm=RAIN_DEPTH_FADE_CM,
    contract=dict(rain='UV0 cross width/along streak; vertexRGB normalized linear tint, vertexA coverage/area weight; StormRainRadiance multiplies HDR brightness. Unlit appearance proxy, ordinary depth test/fogging, no sprites/Time or velocity blur.',
        lightning='Opaque emissive vertexRGB normalized tint times StormBoltRadiance. Native component must hide at zero pulse to avoid a black opaque channel. Genuine world depth allows native cloud/fog attenuation.',
        time='Native explicit per-subexposure geometry and scalar updates; shader has no clock/history.'),
    scope='Saved material graph/package/source acceptance only. Rain/bolt appearance, occlusion, shelter handling, shutter integration, flash lighting and performance need native captures. No rain/lightning microphysics or calibrated radiometry.')
folder=ROOT/'data/assets/atmosphere';folder.mkdir(parents=True,exist_ok=True)
(folder/'storm_materials.json').write_text(json.dumps(result,indent=2)+'\n')
(ROOT/'reports/storm_materials.json').write_text(json.dumps(result,indent=2)+'\n')
unreal.log('TRUTHTRACKS_STORM_MATERIALS_AUDITED')
