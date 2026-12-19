"""Original MIT. Root-run author/audit of six NEW scan-anchored material parents.

No palette imports or accepted package rewrites. Existing proof is immutable;
changed source/package requires a new versioned namespace, never a refreshed SHA.
"""
import hashlib,json,sys
from pathlib import Path
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
import surface_materials as canonical
from ground_albedo_graph import PATHS,extended_author
from ground_albedo_material import HLSL
from urban_ground_material import WEIGHT_INPUTS,WEIGHT_CODE,CHROMA_INPUTS,CHROMA_CODE,NORMAL_INPUTS,NORMAL_CODE
EDIT=unreal.MaterialEditingLibrary;ASSETS=unreal.EditorAssetLibrary
TARGET=ROOT/'data/assets/surfaces/ground_albedo_materials_v1.json'
SOURCE_FILES=['tools/'+f for f in ('surface_materials.py','urban_ground_material.py','wet_surface_material.py','context_material_graph.py','ground_albedo_material.py','ground_albedo_graph.py','author_ground_albedo.py')]+['data/assets/surfaces/'+n for n in ('provenance.json','palette_stats.json','forest_provenance.json','humid_forest_provenance.json','ground_albedo_scan_contracts_v1.json')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(path,kind):
    mat=ASSETS.load_asset(path);assert mat and mat.get_editor_property('material_domain')==unreal.MaterialDomain.MD_SURFACE
    assert mat.get_editor_property('blend_mode')==(unreal.BlendMode.BLEND_OPAQUE if kind.startswith('context') else unreal.BlendMode.BLEND_MASKED)
    nodes=list(EDIT.get_material_expressions(mat));assert not any(n.get_class().get_name()=='MaterialExpressionTime' for n in nodes)
    assert not EDIT.get_material_property_input_node(mat,unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    assert EDIT.get_material_property_input_node(mat,unreal.MaterialProperty.MP_FRONT_MATERIAL if kind.startswith('wet') else unreal.MaterialProperty.MP_BASE_COLOR)
    custom=[n for n in nodes if n.get_class().get_name()=='MaterialExpressionCustom'];albedo=[n for n in custom if str(n.get_editor_property('code'))==HLSL];assert len(albedo)==2
    for n in albedo:
        assert [str(v.get_editor_property('input_name')) for v in n.get_editor_property('inputs')]==['Macro','ScanMean','SourceReference','Bounds','Enabled','Version']
        sources=EDIT.get_inputs_for_material_expression(mat,n);assert len(sources)==6 and all(sources)
    scalars={str(n.get_editor_property('parameter_name')):float(n.get_editor_property('default_value')) for n in nodes if n.get_class().get_name()=='MaterialExpressionScalarParameter'}
    assert scalars['GroundAlbedoVersion']==1
    for role in ('Grass','Soil'):
        assert scalars['Ground'+role+'AlbedoEnabled']==0 and scalars['Ground'+role+'AlbedoSourceLuma']>0
    urban=kind.endswith('_urban')
    if urban:
        for names,code,count in [(WEIGHT_INPUTS,WEIGHT_CODE,1),(CHROMA_INPUTS,CHROMA_CODE,2),(NORMAL_INPUTS,NORMAL_CODE,2)]:
            found=[n for n in custom if str(n.get_editor_property('code'))==code];assert len(found)==count
            for n in found:assert [str(v.get_editor_property('input_name')) for v in n.get_editor_property('inputs')]==names and all(EDIT.get_inputs_for_material_expression(mat,n))
        assert scalars['UrbanPavingVersion']==1 and scalars['UrbanPavingEnabled']==0 and abs(scalars['UrbanMacroChromaStrength']-.08)<1e-6
    file='Content/'+path.removeprefix('/Game/')+'.uasset';stats=EDIT.get_statistics(mat)
    return dict(path=mat.get_path_name(),file=file,sha256=sha(ROOT/file),bytes=(ROOT/file).stat().st_size,graph_readback=True,kind=kind,
        albedo_custom_nodes=2,albedo_code_sha256=hashlib.sha256(HLSL.encode()).hexdigest(),default_scalars=scalars,class_distance_fade=False,
        extra_urban_pbr_texture_samples=6 if urban else 0,normal_roughness_and_classification_unchanged=True,
        statistics={n:int(stats.get_editor_property(n)) for n in ('num_vertex_shader_instructions','num_pixel_shader_instructions','num_samplers','num_vertex_texture_samples','num_pixel_texture_samples')})

def main():
    source={p:sha(ROOT/p) for p in SOURCE_FILES};contracts=json.loads((ROOT/'data/assets/surfaces/ground_albedo_scan_contracts_v1.json').read_bytes())['roles']
    for role,c in contracts.items():
        assert sha(ROOT/c['scan_file'])==c['scan_sha256']==canonical.PALETTE['materials'][role]['files']['color']['sha256']
        assert c['mean_linear_rgb']==canonical.PALETTE_STATS['materials'][role]['mean_linear_rgb']
    # These accepted packages and proof stay byte-identical even when reusing.
    old=json.loads((ROOT/'data/assets/surfaces/urban_materials_v1.json').read_bytes());protected={p:sha(ROOT/p) for p in ['data/assets/surfaces/urban_materials_v1.json']+[r['file'] for r in old['materials'].values()]}
    if TARGET.exists():
        proof=json.loads(TARGET.read_bytes());assert proof['version']=='truthtracks_ground_albedo_materials_v1' and proof['passed'] and proof['source_sha256']==source and proof['scan_contracts']==contracts
        for kind,path in PATHS.items():assert audit(path,kind)==proof['materials'][kind]
        unreal.log('TRUTHTRACKS_GROUND_ALBEDO_MATERIALS_REUSED')
    else:
        assert not any(ASSETS.does_asset_exist(p) for p in PATHS.values()),'Partial namespace exists: preserve it and use a reviewed new namespace/version'
        author=extended_author(canonical,contracts);image=ASSETS.load_asset('/Engine/EngineResources/WhiteSquareTexture');assert image
        masks=[p for p in ASSETS.list_assets('/Game/Materials/Surfaces',recursive=False) if '/T_SurfaceMask_' in p];assert masks
        mask=ASSETS.load_asset(sorted(masks)[0]);assert mask and not mask.get_editor_property('srgb')
        extent=dict(west_m=-1000,east_m=1000,south_m=-1000,north_m=1000)
        for kind,path in PATHS.items():author(path,image,mask,extent,extent,context=kind.startswith('context'),wet_film=kind.startswith('wet'),urban_paving=kind.endswith('_urban'))
        unreal.TruthAuthoringLibrary.finish_authoring_compilation()
        proof=dict(version='truthtracks_ground_albedo_materials_v1',passed=True,materials={kind:audit(path,kind) for kind,path in PATHS.items()},scan_contracts=contracts,source_sha256=source,
            scope='New grass/soil-only macro prior; old masks, class weights, normals, roughness, non-target roles and unknown/paving branch retained. Graph/package audit, not GPU appearance, calibrated reflectance or performance acceptance.')
        TARGET.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8');unreal.log('TRUTHTRACKS_GROUND_ALBEDO_MATERIALS_AUTHORED')
    assert all(sha(ROOT/p)==h for p,h in protected.items()),'Accepted urban assets/proof changed'

if __name__=='__main__':main()
