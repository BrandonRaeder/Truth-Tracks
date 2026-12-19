"""Original MIT. Saved graph contract for fresh shared roof-surface parents."""
import hashlib,json
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
ROLES=('membrane','shingle','slate','metal','grass','glass')
NAMESPACE='/Game/Buildings/RoofSurfaceV1'
NORMALIZE='float detail=clamp(dot(TextureColor,float3(.2126,.7152,.0722))/Mean,.35,1.8);return min(Albedo*detail,.95);'
SEAMS={'membrane':'float2 p=frac(UV/float2(1.,8.));return lerp(.84,1.,smoothstep(0,.015,min(p.x,1.-p.x)));','shingle':'float row=floor(-UV.y/.18);float2 p=frac(float2(UV.x/.32+row*.5,-UV.y/.18));return lerp(.65,1.,smoothstep(0,.018,p.y)*smoothstep(0,.035,p.x));'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def graph(mat):
    import unreal
    edit=unreal.MaterialEditingLibrary;rows=[]
    for n in sorted(edit.get_material_expressions(mat),key=lambda n:n.get_name()):
        kind=n.get_class().get_name();row=dict(name=n.get_name(),kind=kind,inputs=[x.get_name() if x else None for x in edit.get_inputs_for_material_expression(mat,n)])
        if kind in ('MaterialExpressionScalarParameter','MaterialExpressionVectorParameter'):row['parameter']=str(n.get_editor_property('parameter_name'))
        if kind=='MaterialExpressionScalarParameter':row['default']=float(n.get_editor_property('default_value'))
        if kind=='MaterialExpressionVectorParameter':
            c=n.get_editor_property('default_value');row['default']=[c.r,c.g,c.b,c.a]
        if kind=='MaterialExpressionTextureCoordinate':row['index']=int(n.get_editor_property('coordinate_index'))
        if kind=='MaterialExpressionCustom':row.update(code=n.get_editor_property('code'),pins=[str(p.get_editor_property('input_name')) for p in n.get_editor_property('inputs')])
        if kind=='MaterialExpressionTextureSample':row.update(texture=n.get_editor_property('texture').get_path_name(),sampler=str(n.get_editor_property('sampler_type')),source=str(n.get_editor_property('sampler_source')))
        props={'MaterialExpressionConstant':('r',),'MaterialExpressionConstant2Vector':('r','g'),'MaterialExpressionConstant3Vector':('constant',)}.get(kind,())
        for prop in props:
            value=n.get_editor_property(prop);row[prop]=[value.r,value.g,value.b] if hasattr(value,'b') else float(value)
        rows.append(row)
    outputs={name:(edit.get_material_property_input_node(mat,prop).get_name() if edit.get_material_property_input_node(mat,prop) else None) for name,prop in [('base',unreal.MaterialProperty.MP_BASE_COLOR),('normal',unreal.MaterialProperty.MP_NORMAL),('roughness',unreal.MaterialProperty.MP_ROUGHNESS),('metallic',unreal.MaterialProperty.MP_METALLIC),('emissive',unreal.MaterialProperty.MP_EMISSIVE_COLOR)]}
    return dict(nodes=rows,outputs=outputs)
def validate_graph(mat,role,expected_textures):
    import unreal
    edit=unreal.MaterialEditingLibrary
    for k,v in dict(material_domain=unreal.MaterialDomain.MD_SURFACE,blend_mode=unreal.BlendMode.BLEND_OPAQUE,shading_model=unreal.MaterialShadingModel.MSM_DEFAULT_LIT,two_sided=False).items():assert mat.get_editor_property(k)==v
    for prop in (unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET,unreal.MaterialProperty.MP_OPACITY,unreal.MaterialProperty.MP_OPACITY_MASK,unreal.MaterialProperty.MP_EMISSIVE_COLOR):assert edit.get_material_property_input_node(mat,prop) is None
    assert unreal.TruthAuthoringLibrary.is_material_pixel_depth_offset_clear(mat)
    data=graph(mat);nodes=data['nodes'];assert not any(n['kind'] in ('MaterialExpressionTime','MaterialExpressionPanner') for n in nodes)
    params={n.get('parameter'):n for n in nodes if 'parameter' in n};assert set(params)=={'RoofAlbedo','RoofVertexColor'} and params['RoofVertexColor']['default']==0
    assert max(abs(a-b) for a,b in zip(params['RoofAlbedo']['default'],[.15,.16,.15,1]))<1e-7
    assert sorted(t.get_path_name() for t in edit.get_used_textures(mat))==sorted(expected_textures)
    codes=[n['code'] for n in nodes if n['kind']=='MaterialExpressionCustom'];assert role=='glass' or NORMALIZE in codes
    if role in SEAMS:assert SEAMS[role] in codes
    assert all(n['index']==0 for n in nodes if n['kind']=='MaterialExpressionTextureCoordinate')
    return data
