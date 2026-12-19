"""Original MIT. Wall role/linear colour only; mapped geometry/layout unchanged."""
import argparse,copy,hashlib,json,math,os,re,sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
sys.path.insert(0,str(ROOT/'tools'))
from context_budget_v1 import HARD_CONTEXT_BYTES,HARD_RAW_OSM_BYTES
from building_archetypes import load_palette,colour,_use,_family,_pick,WALL_MATERIALS
ROLES=('brick','plaster','timber','metal','concrete','glass')
VERSION='wall_appearance_v1'

def need(ok,text):
    if not ok:raise ValueError(text)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def path(p):
    p=Path(os.path.abspath(p if Path(p).is_absolute() else ROOT/p));need(p.is_relative_to(ROOT),'Path leaves project');return p
def receipt(p,expected=None,limit=256*1024**2):
    p=path(p);need(0<p.stat().st_size<=limit,'Input exceeds byte budget');sha=digest(p);need(expected is None or sha==expected,'Input hash changed');return dict(file=p.relative_to(ROOT).as_posix(),sha256=sha)
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def appearance(identity,tags,height,area,palette=None):
    need(isinstance(tags,dict) and math.isfinite(height) and .1<=height<=1000 and math.isfinite(area) and .5<=area<=1e8,'Invalid wall inference inputs')
    palette=load_palette() if palette is None else palette;use=_use(tags,height,area);family=_family(use['value'],height,area);options=palette['profiles'][family]
    raw=str(tags.get('building:material','')).strip().lower();role=WALL_MATERIALS.get(raw) or _pick(identity,'wall_role',options['wall_roles'])
    mapped=colour(tags.get('building:colour'));albedo=mapped if mapped is not None else colour(_pick(identity,'wall_color_linear',options['wall_srgb']))
    return dict(schema_version=1,role=role,albedo_linear=albedo,role_source='mapped_building_material' if raw in WALL_MATERIALS else 'unsupported_tag_then_original_palette' if raw else 'original_palette_prior',colour_source='mapped_srgb_colour_to_linear' if mapped is not None else 'unsupported_tag_then_original_palette' if tags.get('building:colour') else 'original_palette_prior',family=family,use_evidence=use,
        mapped_tags={k:tags[k] for k in ('building','building:part','building:use','building:material','building:colour') if k in tags},scope='Material role/colour only. Missing attributes are unmeasured visual priors; legacy tint multipliers are never interpreted as target albedo.')

def _ring_area(ring):
    p=[x[:2] for x in ring];return abs(math.fsum(a[0]*b[1]-b[0]*a[1] for a,b in zip(p,p[1:]+p[:1])))*.5

def _bounded(value,low,high):
    # Mapped slivers (footprints under 0.5 m2, near-zero heights in dense old towns) only steer the material inference;
    # bound the inference input instead of failing the whole location. The geometry itself is never changed.
    value=float(value);return min(max(value,low),high) if math.isfinite(value) else value

def apply_rows(core,context,source_records,palette=None):
    """Pure transform: add one field; never change any prior key or geometry."""
    palette=load_palette() if palette is None else palette;out_core=copy.deepcopy(core);out_context=copy.deepcopy(context)
    for old,new in zip(core,out_core):
        need('facade_detail' in old,'Wall mode requires prepared core facade geometry')
        area=old.get('footprint_area_m2',_ring_area(old['footprint']));new['wall_appearance']=appearance(old['id'],old.get('tags',{}),_bounded(old['height_m'],.1,1000),_bounded(area,.5,1e8),palette)
    for old,new in zip(context,out_context):
        identity=old['id'].split('/island_',1)[0];record=source_records.get(identity)
        # Tiled acquisitions of very large collars can retain a building whose raw record the source parser drops (relation
        # member bookkeeping across tiles): infer its wall from geometry alone instead of failing the location.
        if record is None:record={'tags':{}};new['wall_appearance_source_missing']=True
        area=_ring_area(old['wall_rings'][0])-sum(_ring_area(ring) for ring in old['wall_rings'][1:]);new['wall_appearance']=appearance(identity,record['tags'],_bounded(old['height_m'],.1,1000),_bounded(area,.5,1e8),palette)
        new['wall_appearance']['source_record_id']=identity;new['wall_appearance']['parent_id']=old.get('parent_id')
    return out_core,out_context

def unchanged(before,after):
    need(len(before)==len(after),'Building count changed')
    for a,b in zip(before,after):
        stripped={k:v for k,v in b.items() if k!='wall_appearance'};need(a==stripped,'Existing building geometry/layout/attribute changed')

def prepare(scene_file,output_dir,*,catalog_file='data/assets/buildings/wall_appearance_materials_v1.json',publish_context=False):
    source=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes());need('building_wall_appearance' not in scene,'Wall mode already prepared')
    need('urban_canopy_generation' not in scene,'Prepare wall appearance before optional canopy so exact context/source receipts stay fresh')
    folder=path(output_dir);need(not folder.exists() and folder.resolve().is_relative_to(ROOT),'Fresh project output directory required')
    catalog_ref=receipt(catalog_file,limit=4*1024**2);catalog=json.loads(path(catalog_file).read_bytes());need(catalog['schema_version']==1 and catalog['model']==VERSION and catalog['passed'] is True and len(catalog['materials'])==6 and {r['role'] for r in catalog['materials']}==set(ROLES),'Audited six-role catalog required')
    need(not publish_context or catalog_ref['file']=='data/assets/buildings/wall_appearance_materials_v1.json','Publish the audited material catalog at its canonical path before native-ready scene preparation')
    spec=scene.get('surroundings',{}).get('features');context=None;context_ref=None;raw=None;lookup={}
    if spec is not None:
        # An absent feature layer is a supported core-only scene. A declared
        # feature layer must still pass the full original source/hash contract.
        context_ref=receipt(spec['file'],spec['sha256'],HARD_CONTEXT_BYTES);context=json.loads(path(spec['file']).read_bytes());raw_ref=context['source']['osm'];raw=receipt(raw_ref['file'],raw_ref['sha256'],HARD_RAW_OSM_BYTES)
        from context_features import buildings
        records,_=buildings(json.loads(path(raw['file']).read_bytes()),scene['origin']['latitude'],scene['origin']['longitude']);lookup={r['id']:r for r in records}
    core,far=apply_rows(scene['buildings'],context['buildings'] if context is not None else [],lookup);unchanged(scene['buildings'],core)
    if context is not None:unchanged(context['buildings'],far)
    scene['buildings']=core
    if context is not None:context['buildings']=far
    proof=dict(schema_version=1,model=VERSION,material_catalog=catalog_ref,source_scene=source,source_context=context_ref,mapped_context_source=raw,
        producer=receipt(__file__),palette=receipt('data/assets/buildings/archetype_palette_v1.json'),profile_source=receipt('tools/building_archetypes.py'),source_parser=receipt('tools/context_features.py'),
        core_buildings=len(core),context_buildings=len(far),context_present=context is not None,scope='Opt-in wall role and linear intended albedo only; all original fields and geometry/layout preserved. Mapped labels are retained evidence, not independent measurements.')
    proof['recipe_sha256']=hashlib.sha256(canonical(proof)).hexdigest()
    folder.mkdir(parents=True);staged_ref=None;intended=None
    if context is not None:
        context['building_wall_appearance']=proof;payload=canonical(context)+b'\n';need(len(payload)<=HARD_CONTEXT_BYTES,'Context feature budget exceeded');sha=hashlib.sha256(payload).hexdigest();intended='data/context_features/wall_appearance_'+sha[:20]+'.json'
        staged=folder/'context_features.json';staged.write_bytes(payload);staged_ref=receipt(staged)
        if publish_context:
            target=path(intended);need(not target.exists() or target.read_bytes()==payload,'Immutable context destination collision')
            if not target.exists():target.write_bytes(payload)
        scene['surroundings']['features']={**spec,'file':intended,'sha256':sha,'bytes':len(payload)}
    scene['building_wall_appearance']=proof
    scene_file=folder/'scene.json';scene_file.write_bytes(canonical(scene)+b'\n');report=dict(passed=True,native_ready=catalog_ref['file']=='data/assets/buildings/wall_appearance_materials_v1.json' and (context is None or bool(publish_context)),scene=receipt(scene_file),context_payload=staged_ref,context_destination=intended,proof=proof)
    (folder/'preparation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');need(receipt(source['file'])==source,'Parent changed during preparation');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('--output-dir',required=True);p.add_argument('--material-catalog',default='data/assets/buildings/wall_appearance_materials_v1.json');p.add_argument('--publish-context',action='store_true');a=p.parse_args();print(json.dumps(prepare(a.scene,a.output_dir,catalog_file=a.material_catalog,publish_context=a.publish_context)))
