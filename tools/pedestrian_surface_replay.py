"""Original MIT. Saved optional pedestrian geometry/admission readback checker.

Checks preserved source/payload/parent/exclusions and actual native CPU counts,
materials and support error. Does not infer visibility or calibrated geometry.
"""
import argparse,hashlib,json,math,re
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())


def need(ok,message):
    if not ok:raise ValueError(message)


def bound(root,name,sha,limit):
    need(isinstance(name,str) and name and not Path(name).is_absolute() and '\\' not in name,'Unsafe relative artifact')
    base=Path(root).resolve();p=(base/name).resolve();need(p.is_relative_to(base) and p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized artifact '+name)
    data=p.read_bytes();need(re.fullmatch('[0-9a-f]{64}',str(sha)) and hashlib.sha256(data).hexdigest()==sha,'Artifact SHA mismatch '+name);return data



def native_support(folder,proof,payload,root):
    import numpy as np
    row=proof['native_landscape_readback'];binding=payload['support']['native_landscape'];reference=row['source_proof']
    need(reference==binding['proof'],'Actual native source proof differs')
    need(row['saved_proof_file']=='pedestrian_surfaces/native_support/proof.json','Unexpected saved native proof path')
    actual=json.loads(bound(folder,row['saved_proof_file'],reference['sha256'],2*1024**2))
    need(actual['schema_version']==1 and actual['model']=='native_landscape_mip0_footway_support_v1' and actual['actual_mip0_readback'] is True and actual['non_nanite'] is True,'Native editor readback missing')
    w,h=actual['width'],actual['height'];support=payload['support'];need(w==h==support['grid_width']==support['grid_height'] and 64<=w<=2017 and (w-1)%63==0,'Native dimensions differ')
    files={}
    for value in row['files']:
        name=Path(value['saved_file']).stem;need(name in ('height_u16','grid_f32_cm','visibility_u8') and name not in files,'Native saved support set differs')
        need(value['saved_file']=='pedestrian_surfaces/native_support/'+name+'.bin' and {k:v for k,v in value.items() if k!='saved_file'}==actual[name],'Native binary receipt differs')
        unit={'height_u16':2,'grid_f32_cm':4,'visibility_u8':1}[name];data=bound(folder,value['saved_file'],value['sha256'],17*1024**2);need(len(data)==w*h*unit,'Native binary dimensions');files[name]=data
    need(set(files)=={'height_u16','grid_f32_cm','visibility_u8'},'Native saved support incomplete')
    encoded=np.frombuffer(files['height_u16'],dtype='<u2').astype('float64');cm=((encoded-32768)*actual['scale'][2]/128).astype('<f4').tobytes()
    need(cm==files['grid_f32_cm'] and hashlib.sha256(cm).hexdigest()==support['grid_sha256']==proof['actual_grid_sha256'],'Native actual encoded/CPU grid differs')
    need(sum(b>0 for b in files['visibility_u8'])==actual['hidden_nodes'],'Native visibility readback differs')
    need(row['actual_packages_verified']==actual['packages'] and row['actual_component_transforms_and_texture_identity_verified'] is True,'Native package/component readback missing')
    lease=proof['native_lod_lease'];need(lease['held'] is True and lease['actual_max_lod']==0 and lease['components']==len(actual['components'])==((w-1)//63)**2 and len(lease['component_lods'])==lease['components'] and all(v['actual_forced_lod']==0 for v in lease['component_lods']),'Native LOD0 lease differs')
    need(lease['heightmap_residency'] and all(v['resident_mips']==v['total_mips'] and v['resident_mips']>0 for v in lease['heightmap_residency']),'Native heightmap mip0 not resident')
    drift=[]
    for asset in actual['packages']:
        try:bound(root,asset['file'],asset['sha256'],512*1024**2)
        except (OSError,ValueError):drift.append(asset['file'])
    return drift


def validate(folder,root=ROOT):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_bytes());scene=json.loads((folder/'scene.json').read_bytes());spec=scene.get('pedestrian_surfaces');proof=manifest.get('pedestrian_surface_runtime')
    need((spec is None)==(proof is None),'Declared pedestrian appearance lacks actual native proof')
    if spec is None:
        from pedestrian_ground_roles_replay import validate as role_validate
        return dict(passed=True,applicable=False,appearance_coverage=role_validate(folder,root))
    need(spec['schema_version']==proof['schema_version']==1 and spec['model']==proof['model']=='mapped_linear_footways_v1','Unsupported pedestrian schema')
    mode=spec['terrain_mode'];need(mode in ('runtime','native') and proof['actual_terrain_mode']==mode,'Wrong actual terrain mode')
    values={}
    for role,limit in [('payload',48*1024**2),('parent_scene',128*1024**2),('source',32*1024**2),('exclusion',4*1024**2)]:
        data=bound(folder,proof[role+'_file'],proof[role+'_sha256'],limit);values[role]=data if role=='source' else json.loads(data)
    payload,parent,exclusion=values['payload'],values['parent_scene'],values['exclusion'];need(proof['payload_sha256']==spec['sha256'],'Scene/payload SHA differs')
    need({k:v for k,v in scene.items() if k!='pedestrian_surfaces'}==parent,'Preserved parent differs from actual scene')
    need(proof['parent_scene_sha256']==payload['parent_scene']['sha256'] and proof['source_sha256']==payload['source']['sha256'],'Native source/parent identity differs')
    need(proof['actual_grid_sha256']==payload['support']['grid_sha256'],'Actual rendered grid differs')
    error=proof['max_support_readback_error_m'];need(isinstance(error,(int,float)) and math.isfinite(error) and 0<=error<=.002,'Actual support readback failed')
    regeneration=payload['vegetation_regeneration'];need(regeneration['mask_exclusions']==scene['pedestrian_ground_exclusions'],'Final mask dependency differs')
    need(proof['regenerated_physical_mask_contract_present'] is True and regeneration['mapped_and_unknown_tree_rows_preserved'] is True and regeneration['physical_support_and_obstacle_inputs_compared_unchanged'] is True,'Final regeneration proof absent')
    need(proof['exclusion_sha256']==regeneration['mask_exclusions']['sha256'] and exclusion['origin']==scene['origin'] and .55<=exclusion['vegetation_margin_m']<=4,'Exclusion receipt differs')
    removed=[r['id'] for r in scene['pedestrian_vegetation_rebuild']['removed']];need(removed==regeneration['pruned_inferred_understory_ids'] and len(removed)==len(set(removed)),'Inferred removal IDs differ')
    expected={role:len(mesh['triangles'])//3 for role,mesh in payload['meshes'].items() if mesh['triangles']};actual={};drift=[]
    for row in proof['bindings']:
        role=row['role'];need(role in expected and role not in actual,'Unexpected/duplicate material binding')
        material=payload['materials'][role];need(row['material']==material['path'] and row['material_package_sha256']==material['sha256'],'Actual material identity differs')
        count,components=row['actual_triangles'],row['components'];need(not isinstance(count,bool) and isinstance(count,(int,float)) and count==expected[role] and not isinstance(components,bool) and isinstance(components,(int,float)) and math.isfinite(components) and components==int(components) and components>0,'Actual native mesh count differs');actual[role]=count
        try:bound(root,material['file'],material['sha256'],8*1024**2)
        except (OSError,ValueError):drift.append(material['file'])
    need(actual==expected and sum(actual.values())==spec['triangles']==proof['triangles'] and len(payload['admitted_ways'])==spec['ways']==proof['ways'],'Total native geometry count differs')
    if mode=='native':drift.extend(native_support(folder,proof,payload,root))
    else:need('native_landscape_readback' not in proof and 'native_lod_lease' not in proof,'Runtime run claims native support')
    required=['TruthPedestrianSurfaces.cpp','TruthSimulation.cpp','TruthSimulation.h']
    if mode=='native':required+=['TruthFootwayLandscapeLease.h','TruthFootwayLandscapeLease.cpp','TruthGrass.cpp']
    sources=proof['native_source_sha256'];need(set(sources)=={'Source/TruthTracks/'+f for f in required},'Native source receipts incomplete')
    for file,sha in sources.items():
        try:bound(root,file,sha,2*1024**2)
        except (OSError,ValueError):drift.append(file)
    from pedestrian_ground_roles_replay import validate as role_validate
    appearance=role_validate(folder,root)
    return dict(passed=True,applicable=True,appearance_coverage=appearance,ways=spec['ways'],triangles=spec['triangles'],max_support_readback_error_m=error,inferred_understory_removed=len(removed),preserved_payload_sha256=spec['sha256'],current_workspace_drift=sorted(drift),scope='Preserved exact inputs and actual CPU material/count/selected-terrain support readbacks. Historical source/package drift is reported; no GPU visibility, complete cover validation, surveyed geometry or crowd-routing claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--report');a=p.parse_args();r=validate(a.run);s=json.dumps(r,indent=2)+'\n'
    if a.report:Path(a.report).write_text(s,encoding='utf-8')
    print(s)
