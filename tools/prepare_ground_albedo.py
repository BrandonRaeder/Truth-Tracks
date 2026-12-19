"""Original MIT. Optional source-bound grass/soil appearance profile, no class edits.

Run after physical mask/context preparation and before final pedestrian binding.
One fixed core cohort drives core/context/collar; it is an appearance prior,
not measured reflectance. Only runtime terrain is initially admitted.
"""
import argparse,copy,hashlib,json,math,os
from pathlib import Path
from context_budget_v1 import HARD_CONTEXT_BYTES
from ground_albedo import ROOT,ROLES,checked,scan_contracts,source_references

MODEL='scan_anchored_macro_albedo_v1'
SOURCES=('tools/ground_albedo.py','tools/ground_albedo_material.py','tools/prepare_ground_albedo.py')

def need(ok,message):
    if not ok:raise ValueError(message)

def path(name):
    p=Path(os.path.abspath(name if Path(name).is_absolute() else ROOT/name))
    need(p.is_relative_to(ROOT),'Path leaves project');return p

def receipt(file,expected=None,limit=256*1024**2):
    p=path(file);need(p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized input')
    h=hashlib.sha256(p.read_bytes()).hexdigest();need(expected is None or h==expected,'Input SHA changed: '+str(file))
    return dict(file=p.relative_to(ROOT).as_posix(),sha256=h,bytes=p.stat().st_size)

def scene_inputs(scene):
    # Exact JSON identity checks, excluding unrelated time/actor/profile fields.
    t=scene['terrain'];s=scene.get('surroundings');result={'origin':scene['origin'],'buildings':[{k:b[k] for k in ('id','footprint','footprint_holes') if k in b} for b in scene.get('buildings',[])],'ground_materials':scene['ground_materials'],
        'terrain':{k:t[k] for k in ('imagery_file','imagery_source','imagery_extent_m','west_m','east_m','south_m','north_m') if k in t}}
    if s is not None:result['surroundings']={k:s[k] for k in ('features','meshes','imagery_file','imagery_sha256','imagery_extent_m') if k in s}
    return copy.deepcopy(result)

def dependencies(scene):
    result=[]
    def add(file,h,limit=256*1024**2):result.append(receipt(file,h,limit))
    t=scene['terrain'];add(t['imagery_file'],t['imagery_source']['sha256']);g=scene['ground_materials'];add(g['mask_file'],g['mask_sha256'],32*1024**2)
    for key,filekey in [('natural_surfaces','mask_file'),('forest_floor','file')]:
        if key in g:add(g[key][filekey],g[key]['sha256'],32*1024**2)
    s=scene.get('surroundings',{})
    if s:
        add(s['imagery_file'],s['imagery_sha256']);f=s.get('features')
        if f:
            add(f['file'],f['sha256'],HARD_CONTEXT_BYTES)
            add(s['meshes']['land']['file'],s['meshes']['land']['sha256'],48*1024**2)
            if 'collar_imagery_file' in f:add(f['collar_imagery_file'],f['collar_imagery_sha256'])
            cg=f.get('ground_materials',{})
            for mask in cg.get('masks',{}).values():add(mask['file'],mask['sha256'],32*1024**2)
    from pedestrian_ground_roles import dependencies as appearance_dependencies
    result.extend(appearance_dependencies(scene))
    # Source palette metadata and both exact CC0 scan colour inputs.
    for name in ('provenance.json','palette_stats.json'):result.append(receipt('data/assets/surfaces/'+name))
    for c in scan_contracts().values():add(c['scan_file'],c['scan_sha256'])
    return list({r['file']:r for r in result}.values())

def prepare(scene_file,output,*,source_files=None):
    src=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes())
    need('ground_albedo' not in scene,'Already prepared: preserve prior profile')
    need('pedestrian_surfaces' not in scene,'Prepare albedo before final pedestrian surfaces; do not invalidate exact parent binding')
    contracts=scan_contracts();roles=source_references(scene,contracts)
    need(all(set(roles[r])>=set(contracts[r]) for r in ROLES),'Incomplete scan contract')
    profile={'schema_version':1,'model':MODEL,'terrain_mode':'runtime','source_scene':src,'scene_inputs':scene_inputs(scene),'dependencies':dependencies(scene),
        'roles':roles,'source_sha256':source_files or {name:receipt(name)['sha256'] for name in SOURCES},
        'scope':'Core-derived fixed role cohort shared by all core/context/collar materials. Grass/soil only, unchanged classification; authored CC0 scan prior, not measured reflectance or complete imagery de-lighting. Held roles retain the original graph exactly.'}
    data=(json.dumps(profile,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();h=hashlib.sha256(data).hexdigest()
    out=path(output);out.parent.mkdir(parents=True,exist_ok=True);folder=out.parent/'profiles';folder.mkdir(exist_ok=True);p=folder/(h+'.json')
    if p.exists():need(p.read_bytes()==data,'Immutable profile collision')
    else:p.write_bytes(data)
    child=copy.deepcopy(scene);child['ground_albedo']={'schema_version':1,'model':MODEL,'terrain_mode':'runtime','file':p.relative_to(ROOT).as_posix(),'sha256':h}
    need(not out.exists(),'Do not overwrite prepared scene');out.write_bytes((json.dumps(child,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
    return dict(passed=True,scene=receipt(out),profile=receipt(p),roles={r:{k:roles[r][k] for k in ('enabled','reference_luminance','cohort_samples','hold_reason')} for r in ROLES},classification_changed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True);p.add_argument('--output',required=True);p.add_argument('--report');a=p.parse_args();r=prepare(a.scene,a.output);text=json.dumps(r,indent=2)+'\n'
    if a.report:path(a.report).write_text(text,encoding='utf-8')
    print(text)
