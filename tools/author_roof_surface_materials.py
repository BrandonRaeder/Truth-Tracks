"""Original MIT. Root-owned fresh roof namespace; existing packages stay exact."""
import hashlib,json,sys
from pathlib import Path
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from surface_materials import Graph
from roof_surface_materials import ROLES,NAMESPACE,NORMALIZE,SEAMS,graph,validate_graph,sha
assets=unreal.EditorAssetLibrary;edit=unreal.MaterialEditingLibrary
spec=json.loads((ROOT/'data/assets/buildings/roof_surface_texture_inputs_v1.json').read_bytes())
for r in spec['textures']:
    assert sha(ROOT/r['file'])==r['sha256'] and sha(ROOT/r['source']['path'])==r['source']['sha256']
protected={p:sha(p) for group in ('Content/Buildings','Content/Materials/Surfaces') for p in (ROOT/group).rglob('*.uasset') if 'RoofSurfaceV1' not in p.parts};rows=[]
def custom(g,code,bindings,kind):
    n=g.node('Custom',code=code,output_type=kind);pins=[]
    for key in bindings:p=unreal.CustomInput();p.set_editor_property('input_name',key);pins.append(p)
    n.set_editor_property('inputs',pins)
    for key,value in bindings.items():g.connect(value,n,key)
    return n
for role in ROLES:
    target=NAMESPACE+'/M_Roof_'+role;assert not assets.does_asset_exist(target),'Fresh roof namespace required';g=Graph(target)
    color=g.node('LinearInterpolate');g.connect(g.vector('RoofAlbedo',(.15,.16,.15,1)),color,'A');g.connect(g.node('VertexColor'),color,'B');g.connect(g.scalar('RoofVertexColor',0),color,'Alpha')
    if role=='glass':base=color;normal=g.constant((0,0,1));rough=g.constant(.13)
    else:
        row=spec['roles'][role]
        uv=g.op('Divide',g.node('TextureCoordinate',coordinate_index=0),g.constant(row['dimensions_m']));sample,normal,rough=[g.sample(assets.load_asset(row['textures'][k]),uv,k) for k in ('color','normal','roughness')]
        base=custom(g,NORMALIZE,dict(TextureColor=sample,Mean=g.constant(row['mean_linear_luminance']),Albedo=color),unreal.CustomMaterialOutputType.CMOT_FLOAT3)
        if role in SEAMS:base=g.op('Multiply',base,custom(g,SEAMS[role],dict(UV=g.node('TextureCoordinate',coordinate_index=0)),unreal.CustomMaterialOutputType.CMOT_FLOAT1))
    g.mat.set_editor_property('material_domain',unreal.MaterialDomain.MD_SURFACE);g.mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_OPAQUE);g.mat.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_DEFAULT_LIT);g.mat.set_editor_property('two_sided',False)
    assert edit.connect_material_property(g.constant(0),'',unreal.MaterialProperty.MP_METALLIC);g.finish(base,normal,rough)
    textures=[] if role=='glass' else list(spec['roles'][role]['textures'].values());saved=validate_graph(g.mat,role,textures);file='Content/Buildings/RoofSurfaceV1/M_Roof_'+role+'.uasset'
    rows.append(dict(role=role,path=g.mat.get_path_name(),file=file,sha256=sha(ROOT/file),graph=saved))
assert all(sha(p)==h for p,h in protected.items())
sources=('tools/author_roof_surface_materials.py','tools/roof_surface_materials.py','tools/surface_materials.py','data/assets/buildings/roof_surface_texture_inputs_v1.json')
report=dict(schema_version=1,model='shared_roof_surface_v1',passed=False,materials=rows,textures=spec['textures'],reused_source_licenses=spec['source_licenses'],source_sha256={p:sha(ROOT/p) for p in sources},scope='Fresh six-role original graphs, existing unchanged licensed PBR sources, no emission/WPO/opacity/depth offset. Coated generic metal and opaque glass are appearance surrogates, not measured optical models. Saved cold audit/native acceptance pending.')
(ROOT/'data/assets/buildings/roof_surface_materials_v1.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');unreal.log('TRUTHTRACKS_SHARED_ROOF_AUTHORED')
