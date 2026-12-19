"""Original MIT. Saved shared roof role/material/parameter/triangle checks.

No per-pixel, calibrated albedo, regional architecture or glass optics claim.
Context vertex colours are declared source-normalized RGB quantized to8bits;
this checker does not pretend the per-building batched vertex RGB is exported.
"""
from collections import Counter
import argparse,hashlib,json,os
from pathlib import Path
from context_budget_v1 import HARD_CONTEXT_BYTES
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
ROLES=('membrane','shingle','slate','metal','grass','glass');MODEL='shared_roof_surface_v1'
def need(ok,message):
    if not ok:raise ValueError(message)
def path(file):
    p=Path(os.path.abspath(file if Path(file).is_absolute() else ROOT/file));need(p.is_relative_to(ROOT),'Roof path leaves project');return p
def sha(file):return hashlib.sha256(path(file).read_bytes()).hexdigest()
def read(file,expected=None,limit=128*1024**2):
    p=path(file);need(0<p.stat().st_size<=limit,'Roof payload exceeds size bound');b=p.read_bytes();need(expected is None or hashlib.sha256(b).hexdigest()==expected,'Roof payload SHA differs');return json.loads(b)
def material(role):return '/Game/Buildings/RoofSurfaceV1/M_Roof_'+role+'.M_Roof_'+role
def appearance(row):
    a=row['roof_appearance'];c=np.asarray(a['albedo_linear']);need(a['schema_version']==1 and a['model']==MODEL and a['role'] in ROLES and c.shape==(3,) and np.isfinite(c).all() and (c>=0).all() and (c<=1).all(),'Invalid source roof appearance');return a['role'],c
def triangle_counts(rows):
    accepted=Counter();skipped=Counter()
    for row in rows:
        role,_=appearance(row);v=np.asarray(row['roof_vertices'],dtype=np.float64);i=np.asarray(row['roof_triangles'],dtype=np.int64);under=np.asarray(row['underside_vertices'],dtype=np.float64).reshape(-1,3,3)
        faces=np.concatenate((v[i].reshape(-1,3,3),under))*[100.,-100.,100.]
        # Installed FVector<double>: reverse cross after ENU reflection;
        # GetSafeNormal squared tolerance is float UE_SMALL_NUMBER promoted
        # to double, then IsNearlyZero checks normalized components.
        x=faces[:,2]-faces[:,0];y=faces[:,1]-faces[:,0];cross=np.cross(x,y);sq=cross[:,0]*cross[:,0]+cross[:,1]*cross[:,1]+cross[:,2]*cross[:,2];need(np.isfinite(sq).all(),'Nonfinite source roof geometry')
        n=np.zeros_like(cross);unit=sq==1.;safe=(~unit)&(sq>=float(np.float32(1e-8)));n[unit]=cross[unit];n[safe]=cross[safe]/np.sqrt(sq[safe,None]);keep=~np.all(np.abs(n)<=float(np.float32(1e-4)),axis=1)
        accepted[role]+=int(keep.sum());skipped[role]+=int((~keep).sum())
    return dict(accepted),dict(skipped)
def validate(folder,source_scene=None):
    folder=path(folder);scene=read(folder/'scene.json');manifest=read(folder/'manifest.json');need(manifest['status']=='complete' and manifest['image_export']['status']=='complete','Incomplete native roof run')
    if source_scene is not None:need(sha(folder/'scene.json')==sha(source_scene),'Loaded scene differs from prepared source')
    declaration=scene.get('building_roof_surface');proof=manifest.get('building_roof_runtime')
    if declaration is None:
        need(proof is None,'Legacy scene has unexpected shared roof proof');return dict(passed=True,applicable=False)
    need(declaration['schema_version']==1 and declaration['model']==MODEL and proof and proof['model']==MODEL and proof['schema_version']==1 and proof['recipe_sha256']==declaration['recipe_sha256'],'Shared roof runtime declaration/recipe differs')
    need(proof['material_catalog_file']=='roof_surface_materials.json' and proof['material_catalog_sha256']==declaration['material_catalog']['sha256'],'Wrong saved roof catalog')
    catalog=read(folder/'roof_surface_materials.json',proof['material_catalog_sha256'],2*1024**2);need(catalog['passed'] is True and catalog['model']==MODEL and len(catalog['materials'])==6 and {r['role'] for r in catalog['materials']}==set(ROLES) and len(catalog['textures'])==12,'Incomplete saved roof material audit')
    for row in catalog['materials']:need(row['path']==material(row['role']) and sha(row['file'])==row['sha256'],'Roof parent package changed')
    for row in catalog['textures']:need(sha(row['file'])==row['sha256'],'Roof reused texture package changed')
    for file,h in {**catalog['source_sha256'],**catalog['audit_source_sha256']}.items():need(sha(file)==h,'Current saved roof material audit source drift')
    core={row['id']:row for row in scene['buildings']};need(len(core)==len(scene['buildings']),'Duplicate core roof IDs');core_actual={};context_actual=Counter();context_components=0
    for row in proof['bindings']:
        role=row['role'];need(role in ROLES and row['material']==material(role),'Actual roof material role differs')
        if row['consumer']=='core':
            identity=row['building'];need(identity in core and identity not in core_actual,'Duplicate/unknown actual core roof');expected,c=appearance(core[identity]);actual=np.asarray(row['actual_roof_albedo_linear']);need(role==expected and row['actual_roof_vertex_color']==0 and np.isfinite(actual).all() and np.array_equal(actual.astype(np.float32),c.astype(np.float32)),'Actual core roof role/albedo/scalar differs');core_actual[identity]=row
        else:
            need(row['consumer']=='context' and row['actual_roof_vertex_color']==1 and row['vertices']==3*row['triangles'] and row['triangles']>0,'Invalid context roof submission');need(row['coordinates'].startswith('UV0 metres in slope-aligned roof tangent plane.'),'Wrong roof UV units');context_actual[role]+=row['triangles'];context_components+=1
    need(set(core_actual)==set(core),'Missing actual core roof material bindings')
    spec=scene.get('surroundings',{}).get('features');rows=[]
    if spec:
        data=read(spec['file'],spec['sha256'],HARD_CONTEXT_BYTES);need(data['building_roof_surface']['recipe_sha256']==declaration['recipe_sha256'],'Core/context roof recipes differ');rows=data['buildings']
    expected,skipped=triangle_counts(rows);need(dict(+context_actual)=={k:v for k,v in expected.items() if v},'Actual context roof triangle totals differ')
    need(proof['core_buildings']==len(core) and proof['context_buildings']==len(rows) and proof['material_parameters_rechecked_at_record_start'] is True and proof['no_emission'] is True,'Incomplete native static roof proof')
    return dict(passed=True,applicable=True,core_buildings=len(core),context_buildings=len(rows),context_role_triangles=dict(context_actual),context_components=context_components,near_degenerate_triangles_skipped=skipped,current_package_and_audit_sources_match=True,scope='Actual native core MID role/albedo/scalar and context role/triangle/finite-UV binding totals against saved source/catalog. No per-building batched RGB export, per-pixel shading, calibrated reflectance or inferred global architecture validation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--source-scene');a=p.parse_args();print(json.dumps(validate(a.run,a.source_scene),indent=2))
