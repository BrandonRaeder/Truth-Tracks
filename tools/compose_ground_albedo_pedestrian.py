"""Original MIT. Explicit new final parent/payload after final-mask albedo profiling.

Preserve existing path geometry and all physical/classification inputs. The old
scene/payload/producer stay immutable evidence; publish a truthful new parent,
new finalizer receipt and new payload SHA. Never weaken native parent equality.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from grade_roads import render_terrain
from prepare_ground_albedo import ROOT,prepare,receipt,path,need
from hashlib import sha256

def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def compose(scene_file,folder,*,source_files=None,artifact_overlay=None):
    folder=path(folder);folder.mkdir(parents=True,exist_ok=False);scene=json.loads(path(scene_file).read_bytes());old_spec=scene['pedestrian_surfaces'];payload=json.loads(path(old_spec['file']).read_bytes())
    need(receipt(old_spec['file'])['sha256']==old_spec['sha256'],'Original payload SHA differs');ref=payload['parent_scene'];need(receipt(ref['file'])==ref,'Original final parent differs')
    parent=json.loads(path(ref['file']).read_bytes());need({k:v for k,v in scene.items() if k!='pedestrian_surfaces'}==parent,'Original exact additive parent binding is invalid')
    need('ground_albedo' not in parent,'Existing albedo profile must remain immutable')
    t=render_terrain(parent);grid=(np.asarray(t['heights_m'],dtype=np.float64)*100).astype('<f4').tobytes();need(sha256(grid).hexdigest()==payload['support']['grid_sha256'],'Existing runtime support differs')
    # Profile derives from the actual FINAL regenerated mask parent, not its
    # earlier original/proposal scene. The parent receipt is original evidence.
    profile_result=prepare(ref['file'],folder/'albedo_parent.json',source_files=source_files)
    need(profile_result['scene']['bytes']<=128*1024**2,'New final parent exceeds strict native 128MiB payload-parent bound')
    new_parent=json.loads(path(profile_result['scene']['file']).read_bytes());need({k:v for k,v in new_parent.items() if k!='ground_albedo'}==parent,'Albedo preparation changed physical/classification/cover inputs')
    fresh=copy.deepcopy(payload);fresh['previous_final_payload']=receipt(old_spec['file']);fresh['previous_final_producer']=fresh.get('final_producer');fresh['parent_scene']=profile_result['scene'];fresh['final_producer']=receipt(__file__)
    fresh['albedo_composition']={'schema_version':1,'profile':profile_result['profile'],'previous_scene':receipt(scene_file),'previous_parent_scene':ref,
        'physical_classification_and_cover_inputs_equal':True,'runtime_grid_sha256':sha256(grid).hexdigest(),
        'scope':'New final parent differs only by the derived final-mask albedo profile. Existing exact path vertices/indices/material/vegetation regeneration receipts remain unchanged; this finalizer does not claim to re-execute their historical producers.'}
    data=canonical(fresh);h=sha256(data).hexdigest();logical='data/pedestrian_surfaces/'+h[:24]+'.json';out=(path(artifact_overlay) if artifact_overlay else ROOT)/logical;out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():need(out.read_bytes()==data,'Immutable payload collision')
    else:out.write_bytes(data)
    new_ref=dict(file=logical,sha256=h,bytes=len(data))
    child=copy.deepcopy(new_parent);child['pedestrian_surfaces']={**old_spec,**new_ref}
    output=folder/'scene.json';output.write_bytes(canonical(child))
    result={'passed':True,'scene':receipt(output),'parent':profile_result['scene'],'payload':new_ref,'staged_payload':receipt(out),'previous_payload':receipt(old_spec['file']),'profile':profile_result['profile'],
        'physical_classification_and_cover_inputs_equal':True,'path_geometry_equal':fresh['meshes']==payload['meshes'],'historical_inputs_mutated':False}
    (folder/'composition.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--artifact-overlay');a=p.parse_args();print(json.dumps(compose(a.scene,a.output_dir,artifact_overlay=a.artifact_overlay),indent=2))
