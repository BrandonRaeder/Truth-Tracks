"""MIT: audit saved spray graph read-only; publish bound acceptance metadata."""
import hashlib
import json
from pathlib import Path
import sys
import unreal

ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from sea_spray_material import PATH,DEPTH_FADE_CM,ROUGHNESS,SPECULAR,MASK_CODE,INPUT_NAMES,SOURCE_FILES,MASK_MODEL

edit=unreal.MaterialEditingLibrary
mat=unreal.load_asset(PATH);assert mat
properties=dict(material_domain=unreal.MaterialDomain.MD_SURFACE,
    shading_model=unreal.MaterialShadingModel.MSM_DEFAULT_LIT,
    blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT,
    translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING,
    translucency_pass=unreal.MaterialTranslucencyPass.MTP_BEFORE_DOF,
    two_sided=True,is_sky=False,disable_depth_test=False,used_with_instanced_static_meshes=True,
    use_translucency_vertex_fog=True,apply_cloud_fogging=True,compute_fog_per_pixel=True,
    output_translucent_velocity=False)
for key,value in properties.items():assert mat.get_editor_property(key)==value,(key,mat.get_editor_property(key),value)
assert list(edit.get_used_textures(mat))==[]
classes={}
for node in edit.get_material_expressions(mat):classes.setdefault(node.get_class().get_name(),[]).append(node)
assert {name:len(nodes) for name,nodes in classes.items()}==dict(MaterialExpressionVertexColor=1,
    MaterialExpressionConstant=2,MaterialExpressionTextureCoordinate=1,MaterialExpressionCustom=1,MaterialExpressionDepthFade=1,MaterialExpressionWorldPosition=1)
vertex=classes['MaterialExpressionVertexColor'][0]
assert list(edit.get_material_expression_output_names(vertex))==['','R','G','B','A']
assert edit.get_material_property_input_node(mat,unreal.MaterialProperty.MP_BASE_COLOR)==vertex
assert edit.get_material_property_input_node_output_name(mat,unreal.MaterialProperty.MP_BASE_COLOR)==''
for property in [unreal.MaterialProperty.MP_EMISSIVE_COLOR,unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET,
                 unreal.MaterialProperty.MP_NORMAL,unreal.MaterialProperty.MP_METALLIC]:
    assert edit.get_material_property_input_node(mat,property) is None,property
# Both MP_PixelDepthOffset and MaterialEditorOnlyData are hidden from UE5.8
# Python. The bounded read-only native helper checks the actual editor input:
# no Expression, and no nonzero constant override. No graph/PDO fallback.
assert unreal.TruthAuthoringLibrary.is_material_pixel_depth_offset_clear(mat)
for property,value in [(unreal.MaterialProperty.MP_ROUGHNESS,ROUGHNESS),(unreal.MaterialProperty.MP_SPECULAR,SPECULAR)]:
    constant=edit.get_material_property_input_node(mat,property)
    assert constant in classes['MaterialExpressionConstant'] and abs(constant.get_editor_property('r')-value)<1e-6
uv=classes['MaterialExpressionTextureCoordinate'][0];assert uv.get_editor_property('coordinate_index')==0
mask=classes['MaterialExpressionCustom'][0]
assert mask.get_editor_property('code')==MASK_CODE
assert mask.get_editor_property('output_type')==unreal.CustomMaterialOutputType.CMOT_FLOAT1
assert list(mask.get_editor_property('include_file_paths'))==[]
assert [str(i.get_editor_property('input_name')) for i in mask.get_editor_property('inputs')]==INPUT_NAMES
world=classes['MaterialExpressionWorldPosition'][0]
assert list(edit.get_inputs_for_material_expression(mat,mask))==[uv,vertex,world]
observed=edit.get_input_node_output_name_for_material_expression(mask,vertex)
if isinstance(observed,tuple):assert len(observed)==2 and observed[0] is True;observed=observed[1]
assert observed=='A',observed
observed=edit.get_input_node_output_name_for_material_expression(mask,uv)
if isinstance(observed,tuple):assert len(observed)==2 and observed[0] is True;observed=observed[1]
assert observed=='',observed
observed=edit.get_input_node_output_name_for_material_expression(mask,world)
if isinstance(observed,tuple):assert len(observed)==2 and observed[0] is True;observed=observed[1]
assert observed=='XYZ',observed
fade=classes['MaterialExpressionDepthFade'][0]
assert fade.get_editor_property('fade_distance_default')==DEPTH_FADE_CM
assert edit.get_material_property_input_node(mat,unreal.MaterialProperty.MP_OPACITY)==fade
assert list(edit.get_inputs_for_material_expression(mat,fade))==[mask,None]
file='Content/'+PATH.split('.')[0].removeprefix('/Game/')+'.uasset'
raw=(ROOT/file).read_bytes()
material=dict(path=PATH,file=file,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
    material_domain='surface',shading='default_lit',blend='translucent',lighting_mode='surface_per_pixel_lighting',
    translucency_pass='before_dof',two_sided=True,depth_test=True,per_pixel_fog=True,cloud_fogging=True,
    vertex_fog=True,velocity_output=False,emissive=False,material_time=False,textures=0,
    roughness=ROUGHNESS,specular=SPECULAR,depth_fade_cm=DEPTH_FADE_CM,input_names=INPUT_NAMES,mask_model=MASK_MODEL,
    pixel_depth_offset=dict(connected=False,zero_default=True,readback='native_editor_only_scalar_input',
        source_sha256={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in
            ['Source/TruthTracksEditorTools/TruthAuthoringLibrary.h','Source/TruthTracksEditorTools/TruthAuthoringLibrary.cpp']}),
    mask_code_sha256=hashlib.sha256(MASK_CODE.encode()).hexdigest(),graph_node_classes={name:len(nodes) for name,nodes in classes.items()})
result=dict(schema_version=1,passed=True,material=material,
    source_sha256={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in SOURCE_FILES},
    contract=dict(vertex_color='RGB linear diffuse tint supplied by actor, nominal0.8..0.95; A optical coverage0..1',
        coordinates='UV0 in0..1; U across the sheet, V along the elongated sheet; native actor owns geometry orientation/size',
        time='No material clock, history, external textures or emissive glow. Native actor owns explicit sample time and world placement.',
        alpha='Sparse narrow tapered vertical plumes with world-anchored filtered fraying, peak optical alpha0.24 times actor alpha. Unresolved filaments blend to their small mean coverage. DepthFade35cm; no physical droplet distribution or calibrated extinction.'),
    scope='Saved graph/package/source acceptance only. Lit native water/cloud/fog interaction, geometry occlusion, shutter replay and performance require actual captures. Optical spray sheets do not add nonlinear wave-breaking forces.')
folder=ROOT/'data/assets/atmosphere';folder.mkdir(parents=True,exist_ok=True)
(folder/'sea_spray_material.json').write_text(json.dumps(result,indent=2)+'\n')
(ROOT/'reports/sea_spray_material.json').write_text(json.dumps(result,indent=2)+'\n')
unreal.log('TRUTHTRACKS_SEA_SPRAY_MATERIAL_AUDITED')
