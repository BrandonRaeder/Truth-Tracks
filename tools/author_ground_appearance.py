"""Original MIT. Root-run new-only six-parent V2 author; never rewrites V1."""
import hashlib,json,sys
from pathlib import Path
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
import surface_materials as canonical
from ground_appearance_graph import PATHS,extended_author
from ground_appearance_material import COLOR_INPUTS,COLOR_CODE,NORMAL_INPUTS,NORMAL_CODE
from ground_albedo_material import HLSL as KNOWN_HLSL
from ground_albedo_audit_compare import compare_materials
EDIT=unreal.MaterialEditingLibrary;ASSETS=unreal.EditorAssetLibrary
TARGET=ROOT/'data/assets/surfaces/ground_appearance_materials_v2.json'
SOURCE_FILES=['tools/'+n for n in ('surface_materials.py','urban_ground_material.py','wet_surface_material.py','context_material_graph.py','ground_albedo.py','ground_albedo_material.py','ground_appearance.py','ground_appearance_material.py','ground_appearance_graph.py','author_ground_appearance.py')]+['data/assets/surfaces/'+n for n in ('provenance.json','palette_stats.json','forest_provenance.json','humid_forest_provenance.json','ground_appearance_scan_contracts_v2.json')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(path,kind):
    mat=ASSETS.load_asset(path);assert mat and mat.get_path_name()==path+'.'+path.rsplit('/',1)[1]
    assert mat.get_editor_property('material_domain')==unreal.MaterialDomain.MD_SURFACE
    assert mat.get_editor_property('blend_mode')==(unreal.BlendMode.BLEND_OPAQUE if kind.startswith('context') else unreal.BlendMode.BLEND_MASKED)
    nodes=list(EDIT.get_material_expressions(mat));assert not any(n.get_class().get_name()=='MaterialExpressionTime' for n in nodes)
    assert not EDIT.get_material_property_input_node(mat,unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    assert EDIT.get_material_property_input_node(mat,unreal.MaterialProperty.MP_FRONT_MATERIAL if kind.startswith('wet') else unreal.MaterialProperty.MP_BASE_COLOR)
    custom=[n for n in nodes if n.get_class().get_name()=='MaterialExpressionCustom']
    properties=[unreal.MaterialProperty.MP_FRONT_MATERIAL] if kind.startswith('wet') else [unreal.MaterialProperty.MP_BASE_COLOR,unreal.MaterialProperty.MP_NORMAL,unreal.MaterialProperty.MP_ROUGHNESS]
    pending=[EDIT.get_material_property_input_node(mat,p) for p in properties];reachable=set()
    while pending:
        node=pending.pop()
        if not node or node.get_path_name() in reachable:continue
        reachable.add(node.get_path_name());pending.extend(EDIT.get_inputs_for_material_expression(mat,node))
    assert len(reachable)<=len(nodes),'Unexpected out-of-material expression graph'
    # Canonical author_ground first constructs a residual pair, then replaces
    # outputs for urban variants. Exactly one abandoned pair is saved there;
    # exactly one pair must still reach the actual output properties.
    stored_residual=2 if kind.endswith('_urban') else 1
    node_counts={}
    for label,code,names,stored,active in [('known_role',KNOWN_HLSL,['Macro','ScanMean','SourceReference','Bounds','Enabled','Version'],2,2),('residual_color',COLOR_CODE,COLOR_INPUTS,stored_residual,1),('residual_normal',NORMAL_CODE,NORMAL_INPUTS,stored_residual,1)]:
        found=[n for n in custom if str(n.get_editor_property('code'))==code]
        live=[n for n in found if n.get_path_name() in reachable]
        assert len(found)==stored and len(live)==active,(kind,label,'stored',len(found),'expected',stored,'active',len(live),'expected',active)
        for n in found:
            assert [str(v.get_editor_property('input_name')) for v in n.get_editor_property('inputs')]==names
            assert all(EDIT.get_inputs_for_material_expression(mat,n))
        node_counts[label]={'stored':len(found),'active':len(live),'unconnected':len(found)-len(live)}
    scalar={str(n.get_editor_property('parameter_name')):float(n.get_editor_property('default_value')) for n in nodes if n.get_class().get_name()=='MaterialExpressionScalarParameter'}
    assert scalar['GroundAppearanceVersion']==2 and scalar['GroundAlbedoVersion']==1 and scalar['GroundAppearanceNormalization']==scalar['GroundAppearanceMicro']==0
    for role in ('Grass','Soil'):assert scalar['Ground'+role+'AlbedoEnabled']==0
    params={str(n.get_editor_property('parameter_name')) for n in nodes if n.get_class().get_name()=='MaterialExpressionTextureSampleParameter2D'};assert 'GroundAppearanceConfidenceMask' in params
    if kind.endswith('_urban'):
        from urban_ground_material import WEIGHT_INPUTS,WEIGHT_CODE,CHROMA_INPUTS,CHROMA_CODE,NORMAL_INPUTS as UNAMES,NORMAL_CODE as UCODE
        for code,names,count in [(WEIGHT_CODE,WEIGHT_INPUTS,1),(CHROMA_CODE,CHROMA_INPUTS,2),(UCODE,UNAMES,2)]:
            found=[n for n in custom if str(n.get_editor_property('code'))==code];assert len(found)==count
            for n in found:assert [str(v.get_editor_property('input_name')) for v in n.get_editor_property('inputs')]==names and all(EDIT.get_inputs_for_material_expression(mat,n))
        assert scalar['UrbanPavingVersion']==1 and scalar['UrbanPavingEnabled']==0
    f='Content/'+path.removeprefix('/Game/')+'.uasset';stats=EDIT.get_statistics(mat)
    return dict(path=mat.get_path_name(),file=f,sha256=sha(ROOT/f),bytes=(ROOT/f).stat().st_size,kind=kind,graph_readback=True,appearance_version=2,albedo_custom_nodes=2,residual_color_custom_nodes=1,residual_normal_custom_nodes=1,custom_node_counts=node_counts,actual_output_reachability_verified=True,class_distance_fade=False,extra_urban_pbr_texture_samples=6 if kind.endswith('_urban') else 0,extra_appearance_pbr_texture_samples=3,default_scalars=scalar,
        statistics={n:int(stats.get_editor_property(n)) for n in ('num_vertex_shader_instructions','num_pixel_shader_instructions','num_samplers','num_vertex_texture_samples','num_pixel_texture_samples')})
def protected_packages():
    out={}
    for proof in ('data/assets/surfaces/urban_materials_v1.json','data/assets/surfaces/ground_albedo_materials_v1.json'):
        assert (ROOT/proof).is_file();out[proof]=sha(ROOT/proof)
        for r in json.loads((ROOT/proof).read_bytes())['materials'].values():out[r['file']]=sha(ROOT/r['file'])
    for p in ASSETS.list_assets('/Game/Materials/Surfaces',recursive=False):
        f='Content/'+p.split('.')[0].removeprefix('/Game/')+'.uasset'
        if (ROOT/f).exists():out[f]=sha(ROOT/f)
    return out
def main():
    source={f:sha(ROOT/f) for f in SOURCE_FILES};prepared=json.loads((ROOT/'data/assets/surfaces/ground_appearance_scan_contracts_v2.json').read_bytes());assert prepared['schema_version']==2
    prior=prepared['prior'];contracts=prepared['roles'];protected=protected_packages()
    for role,c in contracts.items():
        assert c['scan_sha256']==sha(ROOT/c['scan_file'])==canonical.PALETTE['materials'][role]['files']['color']['sha256']
        assert c['mean_linear_rgb']==canonical.PALETTE_STATS['materials'][role]['mean_linear_rgb']
    for r in prior['textures'].values():assert sha(ROOT/r['file'])==r['sha256']
    if TARGET.exists():
        old=json.loads(TARGET.read_bytes());assert old['passed'] and old['source_sha256']==source and old['prior']==prior and old['scan_contracts']==contracts
        compare_materials({k:audit(p,k) for k,p in PATHS.items()},old['materials'])
    else:
        assert not any(ASSETS.does_asset_exist(p) for p in PATHS.values()),'Partial V2 namespace: preserve it and review a new version'
        author=extended_author(canonical,contracts,prior);image=ASSETS.load_asset('/Engine/EngineResources/WhiteSquareTexture');masks=[p for p in ASSETS.list_assets('/Game/Materials/Surfaces',recursive=False) if '/T_SurfaceMask_' in p];assert image and masks
        mask=ASSETS.load_asset(sorted(masks)[0]);assert mask and not mask.get_editor_property('srgb');extent=dict(west_m=-1000,east_m=1000,south_m=-1000,north_m=1000)
        for kind,p in PATHS.items():author(p,image,mask,extent,extent,context=kind.startswith('context'),wet_film=kind.startswith('wet'),urban_paving=kind.endswith('_urban'))
        unreal.TruthAuthoringLibrary.finish_authoring_compilation()
        proof=dict(version='truthtracks_ground_appearance_materials_v2',passed=True,materials={k:audit(p,k) for k,p in PATHS.items()},scan_contracts=contracts,prior=prior,source_sha256=source,protected_sha256=protected,scope='Generated residual appearance and unchanged V1 known-role math in separate parents. No semantic/physical mask changes, calibrated reflectance or performance acceptance.')
        TARGET.parent.mkdir(parents=True,exist_ok=True);TARGET.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    assert all(sha(ROOT/f)==h for f,h in protected.items()),'V1/source package changed'
    unreal.log('TRUTHTRACKS_GROUND_APPEARANCE_V2_AUTHOR_PASS')
if __name__=='__main__':main()
