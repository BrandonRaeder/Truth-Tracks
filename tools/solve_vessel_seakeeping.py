"""Bounded external Capytaine 3 linear seakeeping for a verified authored hull.

Heave/roll/pitch, constant forward speed, deep water. Forces and moments use
Capytaine's exp(-i omega t) convention; amplitudes below refer to unit amplitude
incident elevation, independently checked against the upstream Airy evaluator.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time
import numpy as np
import capytaine as cpt
from capytaine.bem.airy_waves import airy_waves_free_surface_elevation, froude_krylov_force
from hydrodynamic_hull import ROOT, load_hull, make_body, digest

DOFS = ['Heave','Roll','Pitch']
G = 9.80665

def complex_pairs(value):
    a = np.asarray(value,complex)
    return np.stack((a.real,a.imag),axis=-1).tolist()

def solve(model_id, spacing, wave_direction, wavelength, speed=3., n_threads=8):
    if cpt.__version__ != '3.0.0':
        raise ValueError('Use pinned Apache-2.0 Capytaine 3.0.0')
    if type(n_threads) is not int or not 1<=n_threads<=16:raise ValueError('Use 1-16 solver threads')
    if not all(math.isfinite(x) for x in (wave_direction,wavelength,speed)) or not 9<=wavelength<=500 or not 0<=speed<=3:
        raise ValueError('Outside bounded seakeeping calculation parameters')
    data = load_hull(model_id); body = make_body(data,spacing)
    if body.mesh.nb_faces+body.lid_mesh.nb_faces > 20000:
        raise ValueError('Hull panel count exceeds bounded offline solver budget')
    kwargs = dict(body=body, wavelength=wavelength, wave_direction=wave_direction,
                  forward_speed=speed, rho=1025., g=G)
    diffraction = cpt.DiffractionProblem(**kwargs)
    omega = diffraction.encounter_omega
    if omega < .05:
        raise ValueError('Encounter frequency too close to zero for this acceptance scope')
    incident = airy_waves_free_surface_elevation([[0,0],[1.25,-.75]],diffraction)
    expected = np.exp(1j*diffraction.wavenumber*(np.array([0,1.25])*math.cos(wave_direction)+np.array([0,-.75])*math.sin(wave_direction)))
    np.testing.assert_allclose(incident,expected,atol=1e-12,rtol=1e-12)
    cache=ROOT/'Saved/Cache/Capytaine';cache.mkdir(parents=True,exist_ok=True)
    solver = cpt.BEMSolver(green_function=cpt.Delhommeau(tabulation_cache_dir=str(cache))); started=time.monotonic()
    problems = [cpt.RadiationProblem(radiating_dof=dof,**kwargs) for dof in DOFS]+[diffraction]
    results = solver.solve_all(problems,n_threads=n_threads,progress_bar=False)
    if any(type(result).__name__.startswith('Failed') for result in results):
        raise RuntimeError('Capytaine returned a failed boundary-element result; inspect solver log')
    A=np.array([[results[j].added_mass[dof] for j in range(3)] for dof in DOFS])
    B=np.array([[results[j].radiation_damping[dof] for j in range(3)] for dof in DOFS])
    fk=froude_krylov_force(diffraction)
    excitation=np.array([results[3].forces[dof]+fk[dof] for dof in DOFS])
    C=body.compute_hydrostatic_stiffness(rho=1025.,g=G).sel(influenced_dof=DOFS,radiating_dof=DOFS).values
    # Unmeasured loading/inertia priors, recorded rather than inferred from
    # surface geometry as though the cargo/structure density were known.
    mass=body.mass; gyration=np.array([.35*data['beam_m'],.25*data['length_m']])
    M=np.diag([mass,*(mass*gyration**2)])
    # Linear viscous roll prior supplies damping absent from inviscid potential
    # flow. 8% critical based on hydrostatic stiffness and rigid inertia only.
    viscous=np.zeros((3,3));viscous[1,1]=2*.08*math.sqrt(M[1,1]*C[1,1])
    H=C-omega**2*(M+A)-1j*omega*(B+viscous)
    response=np.linalg.solve(H,excitation)
    residual=np.linalg.norm(H@response-excitation)/max(1,np.linalg.norm(excitation))
    values=np.r_[A.ravel(),B.ravel(),C.ravel(),response.real,response.imag]
    if not np.isfinite(values).all() or np.linalg.eigvalsh(C).min()<=0 or residual>1e-10:
        raise ValueError('Non-finite/unstable hydrostatics or response solve failed')
    return dict(schema_version=1, model_id=model_id, backend='Capytaine 3.0.0 Apache-2.0, external offline solver',
        source_fbx_sha256=data['source_fbx_sha256'],hull_file=data['hull_file'],hull_sha256=data['hull_sha256'],
        spacing_m=spacing,wet_panels=body.mesh.nb_faces,lid_panels=body.lid_mesh.nb_faces,
        maximum_hull_panel_radius_m=float(body.mesh.faces_radiuses.max()),maximum_lid_panel_radius_m=float(body.lid_mesh.faces_radiuses.max()),
        maximum_panel_radius_m=float(max(body.mesh.faces_radiuses.max(),body.lid_mesh.faces_radiuses.max())),
        recommended_wavelength_resolution_passed=bool(8*max(body.mesh.faces_radiuses.max(),body.lid_mesh.faces_radiuses.max())<min(wavelength,diffraction.encounter_wavelength)),
        wavelength_m=wavelength,absolute_omega_rad_s=diffraction.omega,encounter_omega_rad_s=omega,
        wave_direction_body_rad=wave_direction,speed_mps=speed,water_depth='infinite',rho_kg_m3=1025.,g_m_s2=G,
        dofs=DOFS,displacement_volume_m3=body.volume,mass_kg=mass,center_of_buoyancy_m=body.center_of_buoyancy.tolist(),
        center_of_mass_m=body.center_of_mass.tolist(),rigid_inertia=M.tolist(),hydrostatic_stiffness=C.tolist(),
        added_mass=A.tolist(),radiation_damping=B.tolist(),viscous_damping_prior=viscous.tolist(),
        excitation_force_complex=complex_pairs(excitation),response_per_unit_wave_amplitude=complex_pairs(response),
        normalized_force_balance_residual=float(residual),solver_seconds=time.monotonic()-started,
        priors=dict(CG='buoyancy-centre X/Y, 0.1 draft above still water',roll_gyration_m=float(gyration[0]),
                    pitch_gyration_m=float(gyration[1]),roll_viscous_damping_ratio=.08),
        conventions='FLU; Heave at CG in m, Roll about +X and Pitch about +Y in rad; incident exp(i k x - i omega t); unit incident elevation amplitude 1 m',
        generator_sources={n:digest(ROOT/'tools'/n) for n in ['hydrodynamic_hull.py','solve_vessel_seakeeping.py']},
        limitations=['Linear small-wave response of original generic hull, not manufacturer validation.',
                     'Constrained surge/sway/yaw for this wave-force solve. No coupling to manoeuvring, nonlinear slamming or structural deformation.',
                     'Unmeasured loading, centre of gravity, inertias and viscous roll damping.',
                     'Uniform deep water, constant speed/heading; no coastline, shallow-water, current or historical wake coupling.'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['Workboat','CargoShip'],required=True)
    p.add_argument('--spacing',type=float,required=True);p.add_argument('--direction-deg',type=float,default=90)
    p.add_argument('--wavelength',type=float,default=24);p.add_argument('--speed',type=float,default=3)
    p.add_argument('--threads',type=int,default=8);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=solve(a.model,a.spacing,math.radians(a.direction_deg),a.wavelength,a.speed,a.threads)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['model_id','wet_panels','solver_seconds','mass_kg','response_per_unit_wave_amplitude','normalized_force_balance_residual']}))

if __name__=='__main__':main()
