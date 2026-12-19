"""Original MIT. Shared core/context roof material and intended colour only.

Mapped supported material/colour win independently. Untagged surfaces use an
explicit generic use/form prior, never a city/country/climate-style assertion.
All geometry and pre-existing scene fields remain untouched.
"""
import argparse,copy,hashlib,json,math,os
from pathlib import Path
from context_budget_v1 import HARD_CONTEXT_BYTES,HARD_RAW_OSM_BYTES
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
MODEL='shared_roof_surface_v1'
ROLES=('membrane','shingle','slate','metal','grass','glass')
MAPPED={'slate':'slate','metal':'metal','metal_sheet':'metal','steel':'metal','roofing_felt':'membrane','asphalt':'shingle','shingle':'shingle','glass':'glass','grass':'grass'}
PALETTES={'membrane':['#c7c5bc','#aaa99e','#626664','#444947'],'shingle':['#565953','#716255','#454a4d','#777770'],'slate':['#535b61','#65685f'],'metal':['#a9b0ac','#757d7d'],'grass':['#526441'],'glass':['#34434b']}
def need(ok,message):
    if not ok:raise ValueError(message)
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def path(name):
    p=Path(os.path.abspath(name if Path(name).is_absolute() else ROOT/name));need(p.is_relative_to(ROOT),'Roof path leaves project');return p
def receipt(name,expected=None,limit=256*1024**2):
    p=path(name);need(p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized roof input');b=p.read_bytes();h=hashlib.sha256(b).hexdigest();need(expected is None or h==expected,'Roof input SHA differs');return dict(file=p.relative_to(ROOT).as_posix(),sha256=h,bytes=len(b))
def appearance(identity,tags,shape):
    from building_archetypes import colour
    need(isinstance(identity,str) and identity and len(identity)<=512 and isinstance(tags,dict),'Invalid roof appearance identity/tags')
    raw=str(tags.get('roof:material','')).strip().lower();role=MAPPED.get(raw)
    if role is None:
        use=str(tags.get('building:use',tags.get('building',tags.get('building:part','yes')))).lower()
        role='metal' if use in {'industrial','warehouse','manufacture','factory','garage','garages','shed','outbuilding','barn','stable','roof','carport'} else 'shingle' if shape in {'gabled','hipped','pyramidal','half-hipped','gambrel','mansard','saltbox'} else 'membrane'
    mapped=colour(tags.get('roof:colour'));choices=PALETTES[role];index=int.from_bytes(hashlib.sha256((identity+'/shared_roof_surface_v1/colour').encode()).digest()[:8],'big')%len(choices)
    return dict(schema_version=1,model=MODEL,role=role,albedo_linear=mapped if mapped is not None else colour(choices[index]),role_source='mapped_roof_material' if raw in MAPPED else 'unsupported_tag_then_generic_use_form_prior' if raw else 'generic_use_form_prior',colour_source='mapped_srgb_colour_to_linear' if mapped is not None else 'unsupported_tag_then_generic_material_palette' if tags.get('roof:colour') else 'generic_material_palette',requested_material=tags.get('roof:material'),requested_colour=tags.get('roof:colour'),source_roof_shape=shape,mapped_tags={k:tags[k] for k in ('building','building:part','building:use','roof:shape','roof:material','roof:colour') if k in tags},scope='Roof material/colour appearance only. Unmapped choices are unmeasured global priors; an unsupported geometric roof fallback is not evidence of its real material. Metal is a generic coated-sheet surrogate; no measured reflectance or regional architecture claim.')
def apply_rows(core,context,source_records):
    near,far=copy.deepcopy(core),copy.deepcopy(context)
    for old,new in zip(core,near):
        need('roof_detail' in old and 'facade_detail' in old,'Core roof surface requires existing detailed metric roof geometry')
        new['roof_appearance']=appearance(old['id'],old.get('tags',{}),old['roof_detail']['shape'])
    for old,new in zip(context,far):
        identity=old['id'].split('/island_',1)[0]
        # as building_wall_appearance: a record dropped across tiles of a very large collar infers from geometry alone
        new['roof_appearance']=appearance(identity,source_records.get(identity,{'tags':{}})['tags'],old['roof_shape']);new['roof_appearance']['source_record_id']=identity
    for before,after in zip(core+context,near+far):need(before=={k:v for k,v in after.items() if k!='roof_appearance'},'Roof appearance changed previous fields')
    return near,far
def prepare(scene_file,output_dir,*,catalog_file='data/assets/buildings/roof_surface_materials_v1.json',publish_context=False):
    source=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes());need('building_roof_surface' not in scene,'Use a fresh roof parent');need(not any(k in scene for k in ('urban_canopy_generation','pedestrian_surfaces','ground_albedo')),'Prepare roofs before dependent canopy/footway/albedo final layers')
    catalog_ref=receipt(catalog_file,limit=4*1024**2);catalog=json.loads(path(catalog_file).read_bytes());need(catalog['schema_version']==1 and catalog['model']==MODEL and catalog['passed'] is True and len(catalog['materials'])==6 and {r['role'] for r in catalog['materials']}==set(ROLES),'Audited six-role roof material catalog required')
    need(not publish_context or catalog_ref['file']=='data/assets/buildings/roof_surface_materials_v1.json','Native-ready publication requires canonical audited roof catalog')
    folder=path(output_dir);need(not folder.exists(),'Fresh roof output directory required');spec=scene.get('surroundings',{}).get('features');context=None;context_ref=None;raw_ref=None;lookup={}
    if spec:
        context_ref=receipt(spec['file'],spec['sha256'],HARD_CONTEXT_BYTES);context=json.loads(path(spec['file']).read_bytes());r=context['source']['osm'];raw_ref=receipt(r['file'],r['sha256'],HARD_RAW_OSM_BYTES)
        from context_features import buildings
        records,_=buildings(json.loads(path(r['file']).read_bytes()),scene['origin']['latitude'],scene['origin']['longitude']);lookup={r['id']:r for r in records}
    scene['buildings'],far=apply_rows(scene['buildings'],context['buildings'] if context else [],lookup)
    proof=dict(schema_version=1,model=MODEL,source_scene=source,source_context=context_ref,mapped_context_source=raw_ref,material_catalog=catalog_ref,producer=receipt(__file__),colour_parser=receipt('tools/building_archetypes.py'),source_parser=receipt('tools/context_features.py'),core_buildings=len(scene['buildings']),context_buildings=len(far),geometry_and_existing_fields_unchanged=True,scope='Shared roof-surface roles/colour only; existing geometry/layout/equipment, wall appearance and mapped evidence preserved.')
    proof['recipe_sha256']=hashlib.sha256(canonical(proof)).hexdigest();folder.mkdir(parents=True)
    if context:
        context['buildings']=far;context['building_roof_surface']=proof;data=canonical(context)+b'\n';need(len(data)<=HARD_CONTEXT_BYTES,'Context roof payload exceeds the context feature budget');h=hashlib.sha256(data).hexdigest();logical='data/context_features/roof_surface_'+h[:20]+'.json';(folder/'context_features.json').write_bytes(data)
        if publish_context:
            target=path(logical);need(not target.exists() or target.read_bytes()==data,'Immutable context collision')
            if not target.exists():target.write_bytes(data)
        scene['surroundings']['features']={**spec,'file':logical,'sha256':h,'bytes':len(data)}
    scene['building_roof_surface']=proof;out=folder/'scene.json';out.write_bytes(canonical(scene)+b'\n');need(receipt(scene_file)==source,'Roof parent changed')
    result=dict(passed=True,native_ready=catalog_ref['file']=='data/assets/buildings/roof_surface_materials_v1.json' and (not context or publish_context),scene=receipt(out),context_payload=receipt(folder/'context_features.json') if context else None,proof=proof);(folder/'preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('--output-dir',required=True);p.add_argument('--publish-context',action='store_true');a=p.parse_args();print(json.dumps(prepare(a.scene,a.output_dir,publish_context=a.publish_context),indent=2))
