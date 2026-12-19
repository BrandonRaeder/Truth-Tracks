"""Experimental steady linear wave response, separate from the legacy oscillator.

Slow coefficients are computed/cached outside Unreal. This deliberately refuses
cases whose resolved/converged BEM mesh exceeds its offline resource budget.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from hydrodynamic_hull import ROOT, load_hull, digest

WAVES=((.12,24.,(.8,-.6),0.),(.035,9.,(-.28,-.96),1.3))

def coefficient_response(item):
    pairs=np.asarray(item['response_per_unit_wave_amplitude'])
    return pairs[:,0]+1j*pairs[:,1]

def coefficients(model_id, direction, wavelength, speed=3.):
    from solve_vessel_seakeeping import solve
    hull=load_hull(model_id)
    direction=math.atan2(math.sin(direction),math.cos(direction))
    source_hashes={n:digest(ROOT/'tools'/n) for n in ('hydrodynamic_hull.py','solve_vessel_seakeeping.py')}
    key=dict(model_id=model_id,hull_sha256=hull['hull_sha256'],wave_direction_body_rad=direction,
             wavelength_m=wavelength,speed_mps=speed,generator_sources=source_hashes,
             convergence_policy='relative_5pct_or_absolute_1mm_edge_per_unit_wave_v1')
    key_hash=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
    folder=ROOT/'Saved/Cache/VesselSeakeeping';folder.mkdir(parents=True,exist_ok=True)
    target=folder/(key_hash+'.json')
    if target.is_file():
        cached=json.loads(target.read_bytes())
        if cached.get('request')==key and cached.get('convergence',{}).get('passed') is True:
            cached['convergence']['absolute_change_per_unit_wave_m']=cached['convergence']['history'][-1]['response_absolute_change_per_unit_wave_m']
            if 'convergence_reference_coefficients' not in cached:
                trial=ROOT/'Saved/Diagnostics/seakeeping_trials'/(key_hash+'.json')
                if trial.is_file():
                    attempts=json.loads(trial.read_bytes())['attempts']
                    cached['convergence_reference_coefficients']=attempts[-2]
            if 'convergence_reference_coefficients' in cached:return cached
    k=2*math.pi/wavelength;omega=math.sqrt(9.80665*k)
    encounter=omega-k*speed*math.cos(direction)
    if encounter<.05:
        raise ValueError('Unsupported near-zero encounter frequency')
    encounter_length=2*math.pi*9.80665/encounter**2
    # <=1/8 wavelength panel-radius rule, followed by an actual refinement
    # check. These are numerical checks, not validation against measured hulls.
    fine_spacing=min(2.4,hull['draft_m']*.8,min(wavelength,encounter_length)/9.)
    prior=None; history=[];attempts=[]
    diagnostics=ROOT/'Saved/Diagnostics/seakeeping_trials';diagnostics.mkdir(parents=True,exist_ok=True)
    trial_file=diagnostics/(key_hash+'.json')
    scale=np.array([1.,hull['beam_m']/2,hull['length_m']/2])
    for spacing in (fine_spacing*1.35,fine_spacing,fine_spacing*.75,fine_spacing*.5625):
        print(f'BEM_START model={model_id} wavelength={wavelength:.3f} direction={direction:.6f} spacing={spacing:.6f}',flush=True)
        result=solve(model_id,spacing,direction,wavelength,speed)
        q=coefficient_response(result)*scale
        change=None if prior is None else float(np.linalg.norm(q-prior)/max(1e-8,np.linalg.norm(q)))
        absolute_change=None if prior is None else float(np.linalg.norm(q-prior))
        history.append(dict(spacing_m=spacing,wet_panels=result['wet_panels'],lid_panels=result['lid_panels'],
                            recommended_resolution=result['recommended_wavelength_resolution_passed'],
                            response_relative_change=change,response_absolute_change_per_unit_wave_m=absolute_change,solver_seconds=result['solver_seconds']))
        attempts.append(result)
        trial_file.write_text(json.dumps(dict(request=key,history=history,attempts=attempts),indent=2)+'\n')
        print('BEM_DONE '+json.dumps(history[-1]),flush=True)
        # Avoid a misleading relative error when the physical response tends
        # to zero. 1 mm edge-displacement change per unit incident amplitude
        # is at most 0.12 mm for the larger rendered wave.
        if prior is not None and (change<.05 or absolute_change<.001) and result['recommended_wavelength_resolution_passed']:
            result=dict(request=key,coefficients=result,convergence_reference_coefficients=attempts[-2],convergence=dict(passed=True,relative_change=change,
                        absolute_change_per_unit_wave_m=absolute_change,
                        tolerance=.05,absolute_tolerance_per_unit_wave_m=.001,
                        metric='L2 complex response, heave and roll/pitch converted to half-beam/half-length edge displacement; relative 5% or absolute 1 mm per unit wave',history=history))
            # Small coefficient records only. No Earth-scale or solver-matrix
            # cache; stop caching new entries after 256 requests (~few MiB).
            if len(list(folder.glob('*.json')))<256:
                target.write_text(json.dumps(result,indent=2)+'\n')
            return result
        prior=q
    raise ValueError('Linear seakeeping response failed mesh-refinement acceptance')

def evaluate_response(records,east,north,heading,time):
    """Return CG heave/roll/pitch for the same sin-phase waves as UE water."""
    result=np.zeros(3)
    for (amplitude,length,direction,phase),record in zip(WAVES,records,strict=True):
        omega=math.sqrt(9.80665*2*math.pi/length)
        value=2*math.pi/length*(east*direction[0]+north*direction[1])-omega*time+phase
        # Incident sin rather than cos: Im(Q * exp(i phase)) supplies both
        # amplitude and the hydrodynamic phase lag without reversing rotation.
        result+=amplitude*np.imag(coefficient_response(record['coefficients'])*np.exp(1j*value))
    return result

def root_pose(east,north,heading,water_z,response,center_of_mass):
    heave,roll,pitch=response
    yaw_rotation=Rotation.from_euler('Z',heading)
    wave_rotation=Rotation.from_euler('YX',[pitch,roll])
    # The authored mesh reference is at waterline, whereas moments/rotations
    # are about CG. Preserve CG position exactly while rotating the mesh.
    cg=np.asarray(center_of_mass)
    delta=yaw_rotation.apply(cg-wave_rotation.apply(cg))
    position=np.array([east,north,water_z+heave])+delta
    return position,(yaw_rotation*wave_rotation).as_quat()

def vessel_states(scene,water,levels,times,visual,model_id,rng,occupied,hz):
    from marine_dynamics import Vessel
    length,beam,draft=(visual[k] for k in ('length_m','beam_m','draft_m'))
    motion_reserve=1.
    start,yaw,speed,radius=water.route(length,beam,draft,times[-1],rng,occupied,motion_reserve=motion_reserve)
    records=[]
    for _,wavelength,direction,_ in WAVES:
        records.append(coefficients(model_id,math.atan2(direction[1],direction[0])-yaw,wavelength,speed))
    first=records[0]['coefficients'];cb=first['displacement_volume_m3']/(length*beam*draft)
    vessel=Vessel(length,beam,draft,start,yaw,speed,block_coefficient=cb)
    hull=np.asarray(load_hull(model_id)['vertices_m']);states=[];responses=[];reserve=0.
    for i,time in enumerate(times):
        if i:vessel.step(1/hz,yaw,speed)
        east,north,heading,u,v,r=vessel.state
        if abs(u-speed)>.03 or abs(v)>.03 or abs(heading-yaw)>1e-4:
            raise ValueError('Motion no longer matches constant-speed/heading BEM response')
        response=evaluate_response(records,east,north,heading,time)
        if abs(response[0])>.3 or abs(response[1:]).max()>.1:
            raise ValueError('Outside small-response seakeeping envelope')
        position,q=root_pose(east,north,heading,levels[i]-scene['origin']['altitude_m'],response,first['center_of_mass_m'])
        minimum=(Rotation.from_quat(q).apply(hull)[:,2]+position[2]).min()
        reserve=max(reserve,levels[i]-scene['origin']['altitude_m']-draft-minimum)
        states.append([*position,*q]);responses.append(response)
    states=np.asarray(states)
    if reserve>motion_reserve or not water.safe(states[:,:2],radius).all():
        raise ValueError('Seakeeping exceeds verified hull-clearance reserve/corridor')
    return states,dict(length_m=length,beam_m=beam,draft_m=draft,speed_command_mps=speed,clearance_disc_radius_m=radius,
        model='Clarke83 generic planar motion + Capytaine linear steady heave/roll/pitch',visual='selected_prepared_asset',
        seakeeping_mode='bem_linear',seakeeping_records=records,maximum_underkeel_reserve_consumed_m=float(reserve),
        vertical_motion_reserve_m=motion_reserve,
        displacement_block_coefficient=float(cb),planar_mass_kg=vessel.mass,
        maximum_absolute_response=np.abs(responses).max(axis=0).tolist(),
        limitations=['Experimental linear steady response, not fully coupled nonlinear 6DOF or measured manufacturer dynamics.',
                     'Clarke83 planar approximation retains its own reference/empirical yaw inertia. Wave-induced surge/sway/yaw are constrained.',
                     'CG, inertias and viscous roll damping are scenario priors. Deep-water approximation may fail near shore.',
                     'Only numerically resolved/converged constant-heading/speed cases within the offline panel budget are accepted.'])
