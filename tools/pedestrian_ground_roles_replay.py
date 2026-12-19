"""Original MIT. Saved retained-appearance input and actual texture-bind audit."""
import copy,hashlib,json,math
from pathlib import Path
from PIL import Image
import io
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
def need(ok,message):
    if not ok:raise ValueError(message)
def bound(root,name,sha,limit):
    need(isinstance(name,str) and name and not Path(name).is_absolute() and '\\' not in name and ':' not in name and '..' not in Path(name).parts,'Unsafe saved role path')
    p=(Path(root)/name).resolve();need(p.is_relative_to(Path(root).resolve()) and p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized saved role artifact');b=p.read_bytes();need(hashlib.sha256(b).hexdigest()==sha,'Saved role artifact SHA differs');return b
def clean(s):
    d=dict(s);d.pop('ground_albedo',None);d.pop('pedestrian_surfaces',None);d['ground_materials']=dict(d['ground_materials']);d['ground_materials'].pop('appearance_coverage',None);return d
def original_set(scene,context=False):
    if context:
        g=scene.get('surroundings',{}).get('features',{}).get('ground_materials');return None if g is None else dict(extent_m=g['extent_m'],masks=g['masks'])
    g=scene['ground_materials'];m={'base':dict(file=g['mask_file'],sha256=g['mask_sha256'],width=g['mask_width'],height=g['mask_height'])}
    for k,r,f in [('natural_surfaces','natural','mask_file'),('forest_floor','forest','file')]:
        if k in g:m[r]={**{x:g[k][x] for x in ('sha256','width','height')},'file':g[k][f]}
    return dict(extent_m=g['extent_m'],masks=m)
def validate(folder,root=ROOT):
    folder=Path(folder);scene=json.loads((folder/'scene.json').read_bytes());manifest=json.loads((folder/'manifest.json').read_bytes());spec=scene.get('ground_materials',{}).get('appearance_coverage');proof=manifest.get('pedestrian_ground_roles_runtime')
    need((spec is None)==(proof is None),'Appearance coverage lacks native readback')
    if spec is None:return dict(passed=True,applicable=False)
    need(scene.get('pedestrian_surfaces') and proof['version']=='truthtracks_pedestrian_ground_roles_runtime_v1','Invalid appearance/footway schema')
    files=proof['files'];need(isinstance(files,list) and 5<=len(files)<=10 and len({f['saved_file'] for f in files})==len(files),'Saved source/mask set incomplete/duplicated')
    lookup={f['saved_file']:f for f in files};inputs=[];total=0
    for i in range(4):
        ref=lookup['pedestrian_ground_roles/input_'+str(i)+'.json'];b=bound(folder,ref['saved_file'],ref['sha256'],128*1024**2);inputs.append(json.loads(b));total+=len(b)
    need(total<=320*1024**2,'Source aggregate exceeds bound');receipt,original,physical,old=inputs
    need(lookup['pedestrian_ground_roles/input_0.json']['sha256']==spec['sha256'] and receipt['model']==spec['model']=='retained_pre_footway_ground_roles_v1' and receipt['schema_version']==spec['schema_version']==1,'Saved appearance declaration differs')
    for i,key in ((1,'original_scene'),(2,'physical_parent'),(3,'previous_payload')):
        r=lookup['pedestrian_ground_roles/input_'+str(i)+'.json'];need({k:v for k,v in r.items() if k!='saved_file'}==receipt[key],'Saved input receipt differs')
    need(old['parent_scene']==receipt['physical_parent'] and old['geometry_source_scene']==receipt['original_scene'],'Historical input chain differs')
    need(clean(scene)==clean(physical),'Physical masks/geometry/cover changed')
    need(receipt['physical_exclusions']==physical['pedestrian_ground_exclusions'],'Conservative physical exclusions changed')
    for key in ('origin','terrain','terrain_bathymetry','inland_bathymetry','terrain_grading','buildings','roads','road_surfaces','vegetation','coast','inland_water','water_surfaces'):
        need(original.get(key)==physical.get(key),'Retained appearance belongs to different geometry: '+key)
    def context_geometry(value):
        if value is None:return None
        d=dict(value)
        if 'features' in d:
            d['features']=dict(d['features'])
            for key in ('ground_materials','understory','forest_grass'):d['features'].pop(key,None)
        return d
    need(context_geometry(original.get('surroundings'))==context_geometry(physical.get('surroundings')),'Retained appearance belongs to different context/source/tree rows')
    current=json.loads((folder/'pedestrian_surfaces/payload.json').read_bytes());need(current['ground_roles_composition']['proof']['sha256']==spec['sha256'] and all(current[k]==old[k] for k in ('meshes','materials','support','vegetation_regeneration')),'Actual path/support/cover changed')
    expected_files={'pedestrian_ground_roles/input_'+str(i)+'.json' for i in range(4)};dimensions={}
    for owner,flag in (('core',False),('context',True)):
        expected=original_set(original,flag);need(receipt.get(owner)==expected,'Appearance masks differ from actual original')
        if expected:
            physical_set=original_set(physical,flag);need(expected['extent_m']==physical_set['extent_m'],'Appearance domain differs')
            for role,r in expected['masks'].items():
                name='pedestrian_ground_roles/'+owner+'_'+role+'.png';expected_files.add(name);saved=lookup[name];need({k:v for k,v in saved.items() if k!='saved_file'}==r,'Saved retained mask differs')
                b=bound(folder,name,r['sha256'],32*1024**2);im=Image.open(io.BytesIO(b));need(im.size==(r['width'],r['height']),'Actual retained mask dimensions differ');dimensions[(owner,role)]=im.size
    need(set(lookup)==expected_files,'Unexpected saved appearance inputs')
    rows=proof['bindings'];need(rows and len({r['consumer'] for r in rows})==len(rows),'Duplicate/missing bindings');owners={r['owner'] for r in rows};need(owners==({'core','context'} if receipt.get('context') else {'core'}),'Consumer families incomplete')
    terrain=manifest['pedestrian_surface_runtime']['actual_terrain_mode'];expected_core=1 if terrain=='runtime' else manifest['pedestrian_surface_runtime']['native_lod_lease']['components'];core=[r for r in rows if r['owner']=='core'];need(len(core)>=expected_core and (terrain!='runtime' or len(core)==1),'Core terrain bindings incomplete')
    if receipt.get('context'):need({r['consumer'] for r in rows if r['owner']=='context'}=={'context_runtime','context_seabed_runtime'},'Context bindings incomplete')
    for r in rows:
        want=receipt[r['owner']]['masks'];need(r['passed'] is True and r['material_instance'] and len(r['textures'])==len(want) and {x['role'] for x in r['textures']}==set(want),'Texture role readback incomplete')
        for t in r['textures']:need(t['identity_linear_clamped_bilinear'] is True and t['actual_texture'] and (t['width'],t['height'])==dimensions[r['owner'],t['role']] and t['parameter']=={'base':'SurfaceMask','natural':'NaturalSurfaceMask','forest':'ForestFloorMask'}[t['role']],'Actual texture identity/filter/size/parameter differs')
    need(proof['exact_original_parent_and_ribbon_compared'] is True and proof['physical_masks_and_vegetation_untouched'] is True,'Native source comparison missing')
    names={'Source/TruthTracks/'+n for n in ('TruthGroundRoleCoverage.h','TruthGroundRoleCoverage.cpp','TruthTerrain.cpp','TruthSurroundings.cpp','TruthPedestrianSurfaces.cpp')};need(set(proof['native_source_sha256'])==names,'Native source map differs');drift=[]
    for name,sha in proof['native_source_sha256'].items():
        try:bound(root,name,sha,2*1024**2)
        except (OSError,ValueError):drift.append(name)
    return dict(passed=True,applicable=True,bindings=len(rows),retained_masks=len(dimensions),unchanged_physical_fields=True,exact_ribbon_equal=True,current_workspace_source_drift=sorted(drift),scope='Preserved exact original/physical source bytes and masks, actual static texture identity/filter/dimension readbacks. No GPU material-ID, optical calibration or new ground-class truth claim.')
