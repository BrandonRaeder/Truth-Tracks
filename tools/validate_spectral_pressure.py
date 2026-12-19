"""Independent saved spectral-pressure clip checks, original MIT implementation.

No generator pose/pressure evaluator is called. The optional pressure probes use
an independently subdivided source hull and polygon clip/quadrature, but share
the separately verified OceanFluid sampler. They check hull integration against
the represented model, not accuracy against measured ship/ocean observations.
"""
import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from fleet_replay import load as load_clip
from spectral_ocean_replay import validate_ship_forcing

G=9.80665
RHO=1025.
ROOT=Path(__file__).resolve().parents[1]


def bound_bytes(directory,relative,digest,limit=1024*1024):
    root=Path(directory).resolve();path=(root/relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size>limit:raise ValueError('Unsafe or oversized preserved file')
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=digest:raise ValueError('Preserved file checksum mismatch: '+relative)
    return payload


def tide_levels(environment,spec,times):
    if spec['static_water']:return np.full(len(times),float(environment['coast']['water_surface_local_m']))
    samples=np.asarray(environment['coastal_tides']['samples'],float)
    if samples.ndim!=2 or samples.shape[1]!=2 or not np.isfinite(samples).all() or np.any(np.diff(samples[:,0])<=0):raise ValueError('Invalid preserved tide samples')
    start=dt.datetime.fromisoformat(spec['utc'].replace('Z','+00:00')).timestamp()
    if start<samples[0,0] or start+times[-1]>samples[-1,0]:raise ValueError('Tides do not cover the full force history')
    return np.interp(start+times,samples[:,0],samples[:,1])-float(environment['origin']['altitude_m'])


def current_source_audit(sources):
    """Historical records can survive code changes; report current equality."""
    result=[]
    if not isinstance(sources,dict) or not 1<=len(sources)<=64:raise ValueError('Invalid generator source records')
    for relative,digest in sources.items():
        path=(ROOT/relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(ROOT) or not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('Unsafe generator source path/hash')
        available=path.is_file() and path.stat().st_size<=1024*1024
        matches=available and hashlib.sha256(path.read_bytes()).hexdigest()==digest
        result.append(dict(file=relative,current_source_available=available,current_source_matches=matches))
    return dict(declared_files=len(result),all_current_sources_match=all(row['current_source_matches'] for row in result),files=result,
                scope='Current workspace equality is reported separately from historical saved-clip consistency; source bytes are identified by SHA256 but not all are bundled with the recording.')


def temporal_consistency(history,step):
    """Central differences at the actual saved step, including field knots."""
    q=history[:,1:4];v=history[:,4:7];a=history[:,7:10]
    if len(q)<5:raise ValueError('Need at least five integration samples')
    dq=(q[2:]-q[:-2])/(2*step)
    dv=(v[2:]-v[:-2])/(2*step)
    ddq=(q[2:]-2*q[1:-1]+q[:-2])/step**2
    velocity_error=np.max(np.abs(dq-v[1:-1]),axis=0)
    acceleration_error=np.max(np.abs(dv-a[1:-1]),axis=0)
    second_error=np.max(np.abs(ddq-a[1:-1]),axis=0)
    # Explicit midpoint is second order. These limits allow 1% acceleration
    # discrepancy across the 30 Hz piecewise-interpolated forcing knots and
    # 0.1% velocity discrepancy, with small SI floors for nearly calm cases.
    v_limit=np.maximum([1e-5,1e-6,1e-6],np.max(np.abs(v),axis=0)*.001)
    a_limit=np.maximum([.001,.0001,.0001],np.max(np.abs(a),axis=0)*.01)
    if np.any(velocity_error>v_limit) or np.any(acceleration_error>a_limit) or np.any(second_error>a_limit):raise ValueError('Integrated q/velocity/acceleration history is inconsistent at its actual step')
    return dict(step_s=step,interior_samples=len(dq),maximum_qdot_velocity_error=velocity_error.tolist(),
                maximum_velocity_derivative_acceleration_error=acceleration_error.tolist(),
                maximum_q_second_derivative_acceleration_error=second_error.tolist(),
                velocity_error_limits=v_limit.tolist(),acceleration_error_limits=a_limit.tolist())


def subdivide_hull(hull,spacing):
    source=np.asarray(hull['vertices_m'],float)[np.asarray(hull['triangles'],int)];active=source;done=[]
    while len(active):
        edges=np.roll(active,-1,axis=1)-active;split=np.max(np.linalg.norm(edges,axis=2),axis=1)>spacing
        done.append(active[~split]);a,b,c=active[split].transpose(1,0,2)
        if not len(a):break
        ab=(a+b)*.5;bc=(b+c)*.5;ca=(c+a)*.5
        active=np.concatenate([np.stack(x,axis=1) for x in [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]])
        if len(active)+sum(len(part) for part in done)>400000:raise ValueError('Independent pressure probe subdivision budget exceeded')
    return np.concatenate(done)


def fluid_sample(fluid,points):
    return np.concatenate([fluid.sample(points[start:start+100000]) for start in range(0,len(points),100000)])


def independent_pressure(triangles,cg,fluid=None):
    """Sutherland-Hodgman clipping plus seven-point degree-five quadrature."""
    points=triangles.reshape(-1,3).copy();points[:,2]=0
    eta=np.zeros(len(points)) if fluid is None else fluid_sample(fluid,points)[:,0]
    signed=triangles[:,:,2]-eta.reshape(-1,3);wet=[]
    for triangle,distances in zip(triangles,signed,strict=True):
        polygon=[]
        for index in range(3):
            a=triangle[index-1];b=triangle[index];da=distances[index-1];db=distances[index]
            if (da<=0)!=(db<=0):polygon.append(a+(b-a)*da/(da-db))
            if db<=0:polygon.append(b)
        for index in range(1,len(polygon)-1):wet.append([polygon[0],polygon[index],polygon[index+1]])
    if not wet:return np.zeros(3),np.zeros(3)
    wet=np.asarray(wet);area=.5*np.cross(wet[:,1]-wet[:,0],wet[:,2]-wet[:,0])
    bary=np.array([[1/3]*3,[.059715871789770,.470142064105115,.470142064105115],
        [.470142064105115,.059715871789770,.470142064105115],[.470142064105115,.470142064105115,.059715871789770],
        [.797426985353087,.101286507323456,.101286507323456],[.101286507323456,.797426985353087,.101286507323456],
        [.101286507323456,.101286507323456,.797426985353087]])
    weights=np.array([.225,.132394152788506,.132394152788506,.132394152788506,.125939180544827,.125939180544827,.125939180544827])
    points=np.einsum('qv,tvc->tqc',bary,wet);flat=points.reshape(-1,3)
    head=-flat[:,2]
    if fluid is not None:
        probes=flat.copy();probes[:,2]=0;surface=fluid_sample(fluid,probes)[:,0]
        probes[:,2]=np.clip(flat[:,2]-surface,fluid.depths[-1],0)
        head=head+fluid_sample(fluid,probes)[:,1]
    force=-RHO*G*np.maximum(head,0).reshape(len(wet),7,1)*area[:,None,:]*weights[None,:,None]
    return force.sum(axis=(0,1)),np.cross(points-cg,force).sum(axis=(0,1))


def pressure_checks(hull,proof,history,poses,water):
    from ocean_fluid import OceanFluid
    spacings=[float(proof['panel_spacing_m']),float(proof['panel_spacing_m'])*.5]
    meshes=[subdivide_hull(hull,spacing) for spacing in spacings]
    cg_local=np.asarray(proof['center_of_mass_m']);mass=proof['mass_kg'];results=[]
    static_force,static_moment=independent_pressure(meshes[-1],cg_local)
    static_error=np.r_[static_force-[0,0,mass*G],static_moment]
    static_scale=np.array([mass*G]*3+[mass*G*hull['beam_m']]*2+[mass*G*hull['length_m']])
    if np.max(np.abs(static_error)/static_scale)>1e-8:raise ValueError('Saved mass/CG differs from independent still-water hydrostatics')
    sampler=proof['fluid_sampler'];params={key:sampler[key] for key in ['grid','wind_u10_mps','fetch_m','wind_from_deg','seed','field_hz']}
    load_scale=mass*G*np.array([1,hull['beam_m'],hull['length_m']]);max_saved=0.;max_refinement=0.
    with OceanFluid(**params,depths=np.asarray(sampler['depths_m']),pressure_only=True) as fluid:
        for index in sorted(set([0,len(history)//2,len(history)-1])):
            rotation=Rotation.from_quat(poses[index,6:10]);matrix=rotation.as_matrix();origin=poses[index,:3]-[0,0,water[index]]
            cg=origin+matrix@cg_local;yaw=math.atan2(matrix[1,0],matrix[0,0]);pitch_axis=np.array([-math.sin(yaw),math.cos(yaw),0])
            fluid.advance(float(history[index,0]));loads=[]
            for mesh in meshes:
                transformed=np.einsum('ij,tvj->tvi',matrix,mesh)+origin
                force,moment=independent_pressure(transformed,cg,fluid)
                loads.append(np.array([force[2]-mass*G,moment@matrix[:,0],moment@pitch_axis]))
            recorded=history[index,10:13];scale=np.maximum(np.abs(recorded),load_scale*.01)
            saved=float(np.max(np.abs(loads[-1]-recorded)/scale));refinement=float(np.max(np.abs(loads[-1]-loads[0])/scale))
            max_saved=max(max_saved,saved);max_refinement=max(max_refinement,refinement)
            results.append(dict(time_s=float(history[index,0]),recorded_load=recorded.tolist(),independent_coarse_load=loads[0].tolist(),
                                independent_fine_load=loads[1].tolist(),fine_vs_recorded_relative=saved,coarse_vs_fine_relative=refinement))
    if max_saved>.05 or max_refinement>.025:raise ValueError('Saved pressure loads or independent hull quadrature do not meet the bounded probe tolerance')
    return dict(passed=True,samples=results,spacings_m=spacings,triangles=[len(mesh) for mesh in meshes],
                maximum_fine_vs_recorded_relative=max_saved,maximum_coarse_vs_fine_relative=max_refinement,
                normalization='Each DOF max(abs(recorded load), .01 * displacement weight * [1,beam,length]); max 5% saved-load /2.5% refinement discrepancy.',
                scope='Independent triangle subdivision, polygon clipping and degree-five pressure/moment quadrature; shares the separately NumPy-verified native fluid sampler. Not an independent ocean solution or vessel calibration.')


def validate(directory,manifest=None,pressure_probes=False):
    directory=Path(directory)
    if manifest is None:manifest=json.loads((directory/'manifest.json').read_bytes())
    spec=manifest.get('fleet_provenance',manifest)
    if spec.get('seakeeping_mode')!='spectral_pressure':raise ValueError('Not a spectral incident-pressure ship clip')
    proof=dict(spec['ocean_forcing'],version=2,ship_forcing_integrated=True)
    contract=validate_ship_forcing(proof,spec,directory)
    payload=bound_bytes(directory,spec['seakeeping_environment_file'],spec['seakeeping_environment_sha256'],131072);environment=json.loads(payload)
    binary=Path(spec['binary_file']);binary=binary if binary.is_absolute() else directory/binary
    if not binary.resolve().is_relative_to(directory.resolve()):raise ValueError('Replay binary must be preserved beside its proof')
    states,step=load_clip(binary,spec['binary_sha256']);times=np.arange(len(states))*step
    if len(spec['actors'])!=states.shape[1] or abs(times[-1]-spec['clip_duration_s'])>1e-10:raise ValueError('Replay shape/clock differs from preserved history')
    water=tide_levels(environment,spec,times);rows=[]
    if (directory/'fleet_visuals.json').is_file():catalog_payload=bound_bytes(directory,'fleet_visuals.json',spec['visual_catalog_sha256'],4*1024**2)
    else:
        if spec['visual_catalog_file']!='data/assets/vehicles/fleet_catalog.json':raise ValueError('Unexpected visual catalog path')
        catalog_payload=bound_bytes(ROOT,spec['visual_catalog_file'],spec['visual_catalog_sha256'],4*1024**2)
    catalog=json.loads(catalog_payload)
    for index,actor in enumerate(spec['actors']):
        if actor['class']!='ship':continue
        response=actor['spectral_response'];proof=json.loads(bound_bytes(directory,response['forcing_file'],response['forcing_sha256']))
        hull=json.loads(bound_bytes(directory,response['hull_file'],response['hull_sha256'],1024*1024))
        if hull['model_id']!=actor['visual_model'] or hull['source_fbx_sha256']!=proof['source_fbx_sha256']:raise ValueError('Saved hull differs from selected visual source')
        visual=catalog['models'][actor['visual_model']];part=visual['parts']['Body']
        if part['file']!=hull['source_fbx'] or part['sha256']!=hull['source_fbx_sha256']:raise ValueError('Hull and selected visual catalog FBX bindings differ')
        if any(abs(float(actor[key])-float(visual[key]))>1e-9 for key in ['length_m','beam_m','draft_m']):raise ValueError('Actor/selected visual SI dimensions differ')
        if hull.get('geometry_match')=='parametric_scenario_proxy':
            proxy=visual.get('hydrodynamic_hull',{})
            dimensions=[hull[key] for key in ['length_m','beam_m','draft_m']]
            cg_fraction=hull.get('scenario_loading',{}).get('cg_z_over_draft')
            if (type(cg_fraction) not in (int,float) or not math.isfinite(cg_fraction) or not -.9<=cg_fraction<=.5 or
                abs(float(proof['center_of_mass_m'][2])-cg_fraction*float(hull['draft_m']))>1e-12):
                raise ValueError('Proxy CG pivot differs from its bounded loading prior')
            if (proxy.get('geometry_match')!='parametric_scenario_proxy' or proxy.get('allow_scenario_proxy') is not True or
                proxy.get('operating_mode')!='surface_displacement' or proxy.get('sha256')!=response['hull_sha256'] or
                actor.get('geometry_match')!='parametric_scenario_proxy' or proof.get('geometry_match')!='parametric_scenario_proxy' or
                actor.get('hydrodynamic_dimensions_m')!=dimensions or proof.get('hydrodynamic_dimensions_m')!=dimensions or
                hull.get('scenario_loading')!=proof.get('scenario_loading') or hull.get('proxy_definition')!=proof.get('proxy_definition') or
                abs(float(actor['draft_m'])-float(hull['draft_m']))>1e-9):
                raise ValueError('Explicit scenario hull/visual envelope distinction is missing or inconsistent')
            speed=float(proxy.get('transit_speed_mps',-1));bounds=proxy.get('transit_speed_bounds_mps')
            froude=speed/math.sqrt(G*float(hull['length_m']));limit=proxy.get('maximum_froude_prior')
            if (not isinstance(bounds,list) or len(bounds)!=2 or not bounds[0]<=speed<=bounds[1] or
                not isinstance(limit,(int,float)) or not 0<froude<=limit or
                any(abs(float(record.get('speed_command_mps',-1))-speed)>1e-12 or record.get('transit_speed_bounds_mps')!=bounds or
                    abs(float(record.get('transit_froude_number',-1))-froude)>1e-12 or record.get('transit_froude_limit_prior')!=limit
                    for record in (actor,proof))):
                raise ValueError('Proxy transit speed/profile/Froude binding differs')
        elif any(abs(float(actor[key])-float(hull[key]))>1e-9 for key in ['length_m','beam_m','draft_m']):
            raise ValueError('Exact hull/selected visual SI dimensions differ')
        source_audit=current_source_audit(proof['source_sha256'])
        stream=proof['force_history'];history=np.frombuffer(bound_bytes(directory,stream['file'],stream['sha256'],64*1024**2),dtype='<f8').reshape(-1,13)
        if len(history)!=len(states) or np.max(np.abs(history[:,0]-times))>1e-10:raise ValueError('Force and pose timelines differ')
        samples=states[:,index];rotation=Rotation.from_quat(samples[:,6:10]);matrix=rotation.as_matrix();yaw,pitch,roll=rotation.as_euler('ZYX').T
        cg=np.asarray(proof['center_of_mass_m']);world_cg=samples[:,:3]+np.einsum('nij,j->ni',matrix,cg)
        recovered=np.column_stack([world_cg[:,2]-water-cg[2],roll,pitch]);pose_error=np.max(np.abs(recovered-history[:,1:4]),axis=0)
        if pose_error[0]>1e-8 or np.max(pose_error[1:])>1e-9:raise ValueError('Recorded pose, tide datum or CG pivot differs from integrated response')
        temporal=temporal_consistency(history,step)
        velocity_error=float(np.max(np.abs((samples[2:,:3]-samples[:-2,:3])/(2*step)-samples[1:-1,3:6])))
        derivative=(matrix[2:]-matrix[:-2])/(2*step);omega=derivative@matrix[1:-1].transpose(0,2,1)
        angular=np.column_stack([omega[:,2,1]-omega[:,1,2],omega[:,0,2]-omega[:,2,0],omega[:,1,0]-omega[:,0,1]])*.5
        angular_error=float(np.max(np.abs(angular-samples[1:-1,10:13])))
        if velocity_error>1e-8 or angular_error>max(1e-6,float(np.max(np.abs(samples[:,10:13])))*.001):raise ValueError('Saved linear/angular velocities do not match pose derivatives')
        vertices=np.asarray(hull['vertices_m']);navigation_draft=float(actor['draft_m'])
        if hull.get('geometry_match')=='parametric_scenario_proxy':
            corners=[]
            for part in visual['parts'].values():
                origin=np.asarray(part['bounds_origin_cm'],float);extent=np.asarray(part['bounds_extent_cm'],float)
                for signs in itertools.product((-1,1),repeat=3):
                    corners.append((origin+extent*np.asarray(signs))*[.01,-.01,.01]+np.asarray(part['position_flu_m']))
            vertices=np.asarray(corners);navigation_draft=max(float(hull['draft_m']),float(-vertices[:,2].min()))
            if (actor.get('clearance_geometry_match')!='conservative_visual_mesh_boxes' or
                abs(actor.get('navigation_draft_m',-1)-navigation_draft)>1e-9):raise ValueError('Visual appendage clearance binding differs')
        bottom=np.min(np.einsum('nij,vj->nvi',matrix,vertices)[:,:,2]+samples[:,2,None],axis=1)
        consumed=max(0.,float(np.max(water-navigation_draft-bottom)))
        if consumed>actor['vertical_motion_reserve_m']+1e-9 or abs(consumed-actor['maximum_underkeel_reserve_consumed_m'])>1e-8:raise ValueError('Recorded clearance reserve differs from actual rotated source hull')
        row=dict(id=actor['id'],model=actor['visual_model'],samples=len(history),maximum_CG_heave_attitude_error=pose_error.tolist(),
                 temporal_consistency=temporal,maximum_pose_velocity_error_mps=velocity_error,maximum_matrix_angular_velocity_error_rad_s=angular_error,
                 underkeel_reserve_consumed_m=consumed,selected_visual_fbx_binding_verified=True,
                 geometry_match=hull.get('geometry_match','exact_prepared_source'),generator_sources=source_audit)
        if pressure_probes:row['independent_pressure_probes']=pressure_checks(hull,proof,history,samples,water)
        rows.append(row)
    if not rows:raise ValueError('No ships checked')
    return dict(passed=True,ships=rows,provenance=contract,pressure_probes_requested=pressure_probes,
                scope='Saved immutable records, force balance, actual-step finite differences, independent quaternion/CG/tide reconstruction and rotated-hull clearance. Optional independent hull quadrature shares the separately verified fluid sampler. No measured ship or photorealism acceptance.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--pressure-probes',action='store_true');parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    try:result=validate(args.directory,pressure_probes=args.pressure_probes)
    except (AssertionError,ValueError,KeyError,OSError) as error:result=dict(passed=False,error=str(error) or type(error).__name__)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
