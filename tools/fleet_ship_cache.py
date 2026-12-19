"""Original MIT: fail-closed checks for immutable spectral ship-history reuse.

This is a composition gate, not a new force integration. Every ship is replanned
in the original serial RNG/occupied-corridor order; its current hull/loading,
warmup, sampler and cheap planar trajectory must match the saved physical clip.
"""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
VERSION='truthtracks_verified_ship_history_reuse_v1'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def compact(value):
    """Typed array fingerprints, never pickle or an external __dict__ loader."""
    if isinstance(value,np.ndarray):
        data=np.ascontiguousarray(value)
        return dict(array_dtype=data.dtype.str,shape=list(data.shape),sha256=hashlib.sha256(data.tobytes()).hexdigest())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [compact(v) for v in value]
    if value is None or type(value) in (bool,int,float,str):return value
    raise ValueError('Unsupported cache-plan value: '+type(value).__name__)


def bound_file(folder,relative,expected,limit):
    folder=Path(folder).resolve();path=(folder/relative).resolve()
    if not path.is_relative_to(folder) or not path.is_file() or not 0<path.stat().st_size<=limit:
        raise ValueError('Unsafe, missing or oversized cache parent file: '+str(relative))
    if digest(path)!=expected:raise ValueError('Cache parent checksum mismatch: '+str(relative))
    return path


def source_gate(recorded,required,root=ROOT):
    """Historical validity is insufficient for reuse under today's solver."""
    if set(recorded)!=set(required):raise ValueError('Ship force source set differs from the current dependency contract')
    for relative in required:
        bound_file(root,relative,recorded[relative],1024*1024)
    return dict(recorded)


def occupied_snapshot(occupied):
    return [dict(points_enu_m=[list(point) for point in line.coords],radius_m=float(radius)) for line,radius in occupied]


def validate_plan(context,actor,proof,states,times):
    """Match current physical inputs and every saved planar pose, no ocean run."""
    from spectral_seakeeping import restore_planned_hull
    from marine_dynamics import Vessel
    from ocean_fluid import depth_profile
    hull=restore_planned_hull(context)
    metadata=hull.metadata()
    for key,value in metadata.items():
        if key!='hull_file' and proof.get(key)!=value:raise ValueError('Current ship loading/hull differs: '+key)
    expected=dict(warmup_s=context['warmup'],integration_hz=context['hz'],ocean_forcing=context['forcing'])
    for key,value in expected.items():
        if proof.get(key)!=value:raise ValueError('Current ship integration input differs: '+key)
    for key,value in dict(speed_command_mps=context['speed'],clearance_disc_radius_m=context['radius'],
                          vertical_motion_reserve_m=context['reserve']).items():
        if actor.get(key)!=value:raise ValueError('Current ship route/control input differs: '+key)
    if context['proxy']:
        for key,value in dict(navigation_draft_m=context['navigation_draft'],transit_speed_bounds_mps=context['speed_bounds'],
                              transit_froude_limit_prior=context['froude_limit']).items():
            if actor.get(key)!=value:raise ValueError('Current ship visual/navigation input differs: '+key)
    maximum=min(100.,max(8.,hull.draft+context['reserve']*2+5))
    sampler=dict(context['forcing']);sampler={k:sampler[k] for k in ('grid','wind_u10_mps','fetch_m','wind_from_deg','seed')}
    sampler.update(depths_m=depth_profile(maximum,.075,1.35).tolist(),field_hz=30,pressure_only=True)
    if proof['fluid_sampler']!=sampler:raise ValueError('Current pressure sampler differs from saved integration')
    hz=context['hz'];warmup_ticks=round(context['warmup']*hz)
    block=hull.mass/(1025.*hull.length*hull.beam*hull.draft)
    vessel=Vessel(hull.length,hull.beam,hull.draft,context['start'],context['yaw'],context['speed'],block_coefficient=block)
    planar=[]
    for index in range(warmup_ticks+len(times)):
        if index:vessel.step(1/hz,context['yaw'],context['speed'])
        if index>=warmup_ticks:planar.append(vessel.state[:3].copy())
    planar=np.asarray(planar);rotation=Rotation.from_quat(states[:,6:10])
    cg=states[:,:3]+rotation.apply(np.tile(hull.cg,(len(states),1)))
    yaw=rotation.as_euler('ZYX')[:,0]
    xy_error=float(np.max(np.abs(cg[:,:2]-planar[:,:2])))
    yaw_error=float(np.max(np.abs(np.arctan2(np.sin(yaw-planar[:,2]),np.cos(yaw-planar[:,2])))))
    if xy_error>1e-8 or yaw_error>1e-10:raise ValueError('Current serial route/warmup/planar replay differs from cached ship history')
    return dict(maximum_CG_xy_error_m=xy_error,maximum_yaw_error_rad=yaw_error,planar_samples=len(planar),
                context=compact(context),context_sha256=hashlib.sha256(canonical(compact(context))).hexdigest())


def audit_parent(parent,scene_path):
    """Run all reuse gates. Does not mutate the parent or regenerate its ships."""
    started=time.monotonic()
    from fleet_assets import load_catalog,ship_fleet_selection,validate_ship_membership
    from fleet_replay import load
    from prepare_fleet import NavigableWater,water_levels,samples_from_poses,HZ
    from spectral_seakeeping import SOURCES,plan_vessel_context
    from validate_spectral_pressure import validate
    from ocean_fluid import provenance
    recheck_files=list(SOURCES)+['tools/fleet_ship_cache.py','tools/prepare_fleet.py','tools/fleet_assets.py',
        'tools/fleet_articulations.py','tools/prepare_scene.py','tools/grade_roads.py','tools/refine_terrain_surface.py',
        'tools/validate_spectral_pressure.py','tools/spectral_ocean_replay.py','tools/fleet_replay.py']
    recheck_sources={name:digest(ROOT/name) for name in recheck_files}
    parent=Path(parent).resolve();scene_path=Path(scene_path).resolve()
    manifest_file=parent/'manifest.json';manifest=json.loads(manifest_file.read_bytes())
    if manifest.get('schema_version')!=3 or manifest.get('seakeeping_mode')!='spectral_pressure':
        raise ValueError('Reuse currently requires an explicit schema3 spectral-pressure ship fleet')
    if manifest.get('ship_history_reuse') is not None:
        raise ValueError('Use the original force-integration parent, not an already composed child; recursive ancestry is not supported by reuse v1')
    if digest(scene_path)!=manifest['scene_sha256']:raise ValueError('Scene differs from cache parent')
    catalog,catalog_sha=load_catalog()
    catalog_file=parent/'fleet_visuals.json'
    if not catalog_file.exists():catalog_file=ROOT/manifest['visual_catalog_file']
    if digest(catalog_file)!=manifest['visual_catalog_sha256']:
        raise ValueError('Historical visual catalog bytes unavailable; no source-rebind waiver')
    old_catalog=json.loads(catalog_file.read_bytes());validate_ship_membership(manifest,old_catalog['models'])
    ship_actors=[actor for actor in manifest['actors'] if actor['class']=='ship']
    if not ship_actors:raise ValueError('No physical ship histories to reuse')
    if manifest['actors'][:len(ship_actors)]!=ship_actors:raise ValueError('Parent actor order is not the original ships-first preparation order')
    for actor in ship_actors:
        model=actor['visual_model']
        if old_catalog['models'][model]!=catalog['models'].get(model):raise ValueError('Selected ship catalog record changed: '+model)
        visual=catalog['models'][model]
        for part in visual['parts'].values():bound_file(ROOT,part['file'],part['sha256'],512*1024**2)
        if 'preparation_manifest' in visual:
            bound_file(ROOT,visual['preparation_manifest'],visual['preparation_sha256'],4*1024**2)
    for package in ('numpy','scipy','shapely'):
        if manifest['backend_provenance']['installed_versions'][package]!=importlib.metadata.version(package):
            raise ValueError('Ship preparation numerical runtime version changed: '+package)
    vendor=manifest['backend_provenance']['marine']
    if vendor!=json.loads((ROOT/'tools/vendor/marine/provenance.json').read_bytes()):raise ValueError('Marine vendor provenance changed')
    for row in vendor['files']:bound_file(ROOT,row['path'],row['sha256'],1024*1024)
    # This also verifies the actual DLL checksum and every declared build input.
    fluid_build=provenance()
    binary=Path(manifest['binary_file']);binary=binary if binary.is_absolute() else parent/binary
    if not binary.resolve().is_relative_to(parent):raise ValueError('Parent replay binary is not preserved beside its manifest')
    states,step=load(binary,manifest['binary_sha256'])
    # Match prepare_fleet's exact clock construction. Multiplying by1/HZ
    # differs by one ulp from division at some rows and breaks exact aircraft
    # wind-history clock acceptance, even though ship timestep tolerances pass.
    times=np.arange(len(states))/HZ
    if HZ!=manifest['sample_hz'] or step!=1/HZ or len(states)!=math.ceil((manifest['duration_s']+.05)*HZ)+1:
        raise ValueError('Parent duration/sample contract differs from current preparation')
    scene=json.loads(scene_path.read_bytes());levels=water_levels(scene,manifest['utc'],times,manifest['static_water'])
    radius=manifest.get('scenario_metadata',{}).get('placement_radius_m')
    water=NavigableWater(scene,float(levels.min()),radius);rng=np.random.default_rng(manifest['seed']&0xffffffff);occupied=[]
    selection=[item['model_id'] for item in manifest['ship_fleet']]
    choices=sorted(ship_fleet_selection(catalog,selection),key=lambda item:(-item['visual']['length_m'],-item['visual']['beam_m'],item['request_index']))
    files={'manifest.json':digest(manifest_file),binary.relative_to(parent).as_posix():digest(binary)}
    if catalog_file.parent.resolve()==parent:files[catalog_file.name]=manifest['visual_catalog_sha256']
    env=manifest['seakeeping_environment_file'];bound_file(parent,env,manifest['seakeeping_environment_sha256'],131072);files[env]=manifest['seakeeping_environment_sha256']
    reports=[]
    for index,choice in enumerate(choices):
        actor=ship_actors[index]
        if actor['id']!=f'ship_{index:04d}' or actor['visual_model']!=choice['model_id'] or actor['fleet_role']!=choice['role']:
            raise ValueError('Current serial ship selection/order differs from cached allocation')
        response=actor['spectral_response'];path=bound_file(parent,response['forcing_file'],response['forcing_sha256'],1024*1024);proof=json.loads(path.read_bytes())
        source_gate(proof['source_sha256'],SOURCES)
        for relative,h,limit in [(response['forcing_file'],response['forcing_sha256'],1024*1024),
            (response['hull_file'],response['hull_sha256'],1024*1024),(proof['force_history']['file'],proof['force_history']['sha256'],64*1024**2)]:
            bound_file(parent,relative,h,limit);files[relative]=h
        before=copy.deepcopy(rng.bit_generator.state);prior=occupied_snapshot(occupied)
        context=plan_vessel_context(water,times,choice['visual'],choice['model_id'],rng,occupied,HZ,manifest['ocean_forcing'])
        checked=validate_plan(context,actor,proof,states[:,index],times)
        # The child's saved state bytes must not silently inherit a changed
        # derivative convention from its newly generated aircraft.
        reconstructed=samples_from_poses(np.column_stack((states[:,index,:3],states[:,index,6:10])))
        error=float(np.max(np.abs(reconstructed-states[:,index])))
        if error>1e-10:raise ValueError('Current derivative convention differs from preserved ship stream')
        checked.update(actor_id=actor['id'],model_id=actor['visual_model'],request_index=choice['request_index'],
            rng_before=before,rng_after=copy.deepcopy(rng.bit_generator.state),occupied_before=prior,occupied_after=occupied_snapshot(occupied),
            maximum_state_derivative_reconstruction_error=error,force_sources_current=True)
        reports.append(checked)
    # Includes all saved rows, independent CG/quaternion/tide reconstruction,
    # force balance, actual-step finite differences, rotated visual geometry,
    # plus independent hull subdivision/quadrature at three times per ship.
    print('SHIP_CACHE_REPLAN_VERIFIED',len(reports),'PRESSURE_HISTORY_CHECK_START',flush=True)
    physical=validate(parent,pressure_probes=True)
    if not physical['passed']:raise ValueError('Parent independent pressure/history acceptance failed')
    for relative,h in files.items():bound_file(parent,relative,h,512*1024**2)
    if {name:digest(ROOT/name) for name in recheck_files}!=recheck_sources or provenance()!=fluid_build:
        raise ValueError('Ship revalidation source/library changed while cache gates were running')
    if digest(ROOT/'data/assets/vehicles/fleet_catalog.json')!=catalog_sha or digest(scene_path)!=manifest['scene_sha256']:
        raise ValueError('Scene or visual catalog changed during cache gates')
    for row in vendor['files']:bound_file(ROOT,row['path'],row['sha256'],1024*1024)
    return dict(parent=parent,manifest=manifest,states=states,times=times,rng=rng,catalog=catalog,catalog_sha=catalog_sha,
        parent_catalog_bytes=catalog_file.read_bytes(),files=files,report=dict(version=VERSION,passed=True,
            parent_manifest_sha256=files['manifest.json'],parent_files=files,scene_sha256=manifest['scene_sha256'],
            current_catalog_sha256=catalog_sha,source_catalog_sha256=manifest['visual_catalog_sha256'],
            fluid_build=fluid_build,reverification_source_sha256=recheck_sources,elapsed_s=time.monotonic()-started,plans=reports,independent_pressure_history=physical,
            rng_after_all_ship_plans=copy.deepcopy(rng.bit_generator.state),
            visual_scope='Exact selected catalog records, actual prepared FBX bytes, source preparation hashes, frame and native mesh bounds/material-slot records. Legacy parents do not establish historical GPU/material package byte identity; actual native components are validated separately when rendered.',
            scope='Current serial plan/hull/loading/sampler/planar reconstruction plus independent saved-history and pressure checks. Reuses immutable previously integrated ship histories; does not claim a fresh force integration or measured vessel response.'))
