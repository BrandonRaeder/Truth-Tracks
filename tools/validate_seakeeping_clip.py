"""Independent force balance, refinement, phase, CG pivot and keel checks.

Reads preserved coefficients and hull geometry; does not call the pose generator
or its response evaluator. A successful check proves this bounded calculation,
not accuracy against a real vessel or fully coupled nonlinear fluid mechanics.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fleet_replay import load

ROOT=Path(__file__).resolve().parents[1]
DOFS=['Heave','Roll','Pitch']
WAVES=[(.12,24.,(.8,-.6),0.),(.035,9.,(-.28,-.96),1.3)]

def pairs(value,shape):
    a=np.asarray(value,dtype=float)
    if a.shape!=(*shape,2) or not np.isfinite(a).all():raise ValueError('Invalid complex hydrodynamic coefficient')
    return a[...,0]+1j*a[...,1]

def response(item):
    matrices=[]
    for field in ['rigid_inertia','added_mass','hydrostatic_stiffness','radiation_damping','viscous_damping_prior']:
        matrix=np.asarray(item[field],float)
        if matrix.shape!=(3,3) or not np.isfinite(matrix).all():raise ValueError('Invalid hydrodynamic matrix')
        matrices.append(matrix)
    M,A,C,B,D=matrices;w=item['encounter_omega_rad_s']
    if not math.isfinite(w) or w<.05 or np.linalg.eigvalsh(M).min()<=0 or np.linalg.eigvalsh(C).min()<=0:raise ValueError('Invalid inertia/stiffness/encounter frequency')
    F=pairs(item['excitation_force_complex'],(3,));Q=pairs(item['response_per_unit_wave_amplitude'],(3,))
    H=C-w*w*(M+A)-1j*w*(B+D)
    error=float(np.linalg.norm(H@Q-F)/max(1,np.linalg.norm(F)))
    if error>1e-10:raise ValueError('Hydrodynamic force balance mismatch')
    return np.linalg.solve(H,F),error

def validate(directory,scene_path,manifest=None):
    directory=Path(directory);scene_bytes=Path(scene_path).read_bytes();scene=json.loads(scene_bytes)
    if manifest is None:manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8-sig'))
    spec=manifest.get('fleet_provenance',manifest)
    if spec.get('seakeeping_mode')!='bem_linear':raise ValueError('Not a linear seakeeping recording')
    if scene.get('kind')=='truthtracks_seakeeping_environment_v1':
        if scene.get('scene_sha256')!=spec['scene_sha256'] or hashlib.sha256(scene_bytes).hexdigest()!=spec.get('seakeeping_environment_sha256'):raise ValueError('Seakeeping environment checksum/binding mismatch')
    elif hashlib.sha256(scene_bytes).hexdigest()!=spec['scene_sha256']:raise ValueError('Seakeeping scene checksum mismatch')
    binary=directory/spec['binary_file'];states,step=load(binary,spec['binary_sha256'])
    times=np.arange(len(states))*step
    # Independent interpolation of the source tide snapshot at simulation UTC.
    import datetime
    if spec['static_water']:
        water=np.full(len(times),scene['coast']['water_surface_local_m'])
    else:
        stamp=datetime.datetime.fromisoformat(spec['utc'].replace('Z','+00:00')).timestamp()
        samples=np.asarray(scene['coastal_tides']['samples'],float)
        if stamp<samples[0,0] or stamp+times[-1]>samples[-1,0]:raise ValueError('Tide coverage mismatch')
        water=np.interp(stamp+times,samples[:,0],samples[:,1])-scene['origin']['altitude_m']
    rows=[]
    for index,actor in enumerate(spec['actors']):
        if actor['class']!='ship':continue
        if actor.get('seakeeping_mode')!='bem_linear' or len(actor.get('seakeeping_records',[]))!=2:raise ValueError('Missing ship wave-force records')
        samples=states[:,index];rotation=Rotation.from_quat(samples[:,6:10]);yaw,pitch,roll=rotation.as_euler('ZYX').T
        records=actor['seakeeping_records'];first=records[0]['coefficients'];cg=np.asarray(first['center_of_mass_m'])
        delta=Rotation.from_euler('Z',yaw[:,None]).apply(np.tile(cg,(len(times),1)))-rotation.apply(np.tile(cg,(len(times),1)))
        base=samples[:,:3]-delta;actual=np.column_stack((base[:,2]-water,roll,pitch));expected=np.zeros_like(actual)
        scaled=np.array([1.,actor['beam_m']/2,actor['length_m']/2]);force_errors=[];changes=[]
        hull_path=None
        for record,(amplitude,wavelength,direction,phase) in zip(records,WAVES,strict=True):
            item=record['coefficients'];request=record['request'];reference=record['convergence_reference_coefficients']
            if item['model_id']!=actor['visual_model'] or request['model_id']!=actor['visual_model']:raise ValueError('Hull/model binding mismatch')
            sha=item['hull_sha256'];relative='hydrodynamic_hulls/'+sha+'.json'
            if item['hull_file']!=relative or reference['hull_sha256']!=sha or request['hull_sha256']!=sha:raise ValueError('Unsafe/mismatched hull snapshot')
            hull_path=directory/relative;payload=hull_path.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=sha:raise ValueError('Hull snapshot checksum mismatch')
            hull=json.loads(payload)
            if hull['model_id']!=actor['visual_model'] or hull['source_fbx_sha256']!=item['source_fbx_sha256']:raise ValueError('Source FBX/hull binding mismatch')
            if item['dofs']!=DOFS or item['wavelength_m']!=wavelength or item['water_depth']!='infinite' or item['rho_kg_m3']!=1025. or item['g_m_s2']!=9.80665:raise ValueError('Wave convention/environment mismatch')
            body_direction=np.arctan2(direction[1],direction[0])-yaw
            angle=np.arctan2(np.sin(body_direction-item['wave_direction_body_rad']),np.cos(body_direction-item['wave_direction_body_rad']))
            if abs(angle).max()>1e-4:raise ValueError('Heading differs from constant-heading wave-force solve')
            k=2*math.pi/wavelength;omega=math.sqrt(9.80665*k)
            encounter=omega-k*item['speed_mps']*math.cos(item['wave_direction_body_rad'])
            if abs(encounter-item['encounter_omega_rad_s'])>1e-10:raise ValueError('Encounter frequency mismatch')
            if item['maximum_panel_radius_m']*8>=min(wavelength,2*math.pi*9.80665/encounter**2):raise ValueError('Wave field underresolved by hull mesh')
            Q,error=response(item);old,_=response(reference);force_errors.append(error)
            absolute=float(np.linalg.norm((Q-old)*scaled));relative_error=absolute/max(1e-8,float(np.linalg.norm(Q*scaled)))
            if not (relative_error<.05 or absolute<.001):raise ValueError('Hull response not converged under refinement')
            if abs(record['convergence']['relative_change']-relative_error)>1e-10 or abs(record['convergence']['absolute_change_per_unit_wave_m']-absolute)>1e-10:raise ValueError('Refinement evidence mismatch')
            if reference['wet_panels']>=item['wet_panels'] or reference['spacing_m']<=item['spacing_m']:raise ValueError('Refinement did not increase hull resolution')
            changes.append(relative_error)
            field_phase=k*(base[:,0]*direction[0]+base[:,1]*direction[1])-omega*times+phase
            expected+=amplitude*np.imag(np.exp(1j*field_phase[:,None])*Q)
        error=np.abs(actual-expected)
        if error[:,0].max()>1e-8 or error[:,1:].max()>1e-10:raise ValueError('Recorded CG heave/attitude differs from wave-force response')
        vertices=np.asarray(json.loads(hull_path.read_bytes())['vertices_m'])
        bottom=np.min(np.einsum('nij,vj->nvi',rotation.as_matrix(),vertices)[:,:,2]+samples[:,2,None],axis=1)
        consumed=float(np.max(water-actor['draft_m']-bottom))
        if consumed>actor['vertical_motion_reserve_m'] or abs(consumed-actor['maximum_underkeel_reserve_consumed_m'])>1e-8:raise ValueError('Rotated hull exceeds recorded vertical clearance reserve')
        if abs(actor['planar_mass_kg']-first['mass_kg'])>first['mass_kg']*1e-12:raise ValueError('Planar and seakeeping displacement masses differ')
        rows.append(dict(id=actor['id'],model=actor['visual_model'],samples=len(times),maximum_CG_heave_error_m=float(error[:,0].max()),
                         maximum_attitude_error_rad=float(error[:,1:].max()),force_balance_residual=max(force_errors),
                         refinement_relative_changes=changes,underkeel_reserve_consumed_m=consumed))
    if not rows:raise ValueError('No ship response checked')
    return dict(passed=True,ships=rows,scope='Preserved linear force balance, mesh refinement, wave-phase/CG-pivot and sampled keel-clearance consistency; no measured vessel validation')

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--scene',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    result=validate(a.directory,a.scene);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
