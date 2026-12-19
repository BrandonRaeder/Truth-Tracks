"""Original deep-water Airy fields in a steadily translating body frame.

Unit incident elevation. Complex solver fields use positive encounter frequency;
negative encounter branches conjugate the world travelling-wave representation.
The physical absolute frequency remains positive in the dispersion relation.
"""
import math
import numpy as np


def fields(points,omega,direction,speed=0.,rho=1025.,gravity=9.80665):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or np.any(p[:,2]>1e-12):raise ValueError('Use finite deep-water points at/below the mean surface')
    if not all(math.isfinite(v) for v in [omega,direction,speed,rho,gravity]) or omega<=0 or not 0<=speed<=3 or rho<=0 or gravity<=0:raise ValueError('Invalid moving Airy parameters')
    k=omega*omega/gravity;d=np.array([math.cos(direction),math.sin(direction)]);signed=omega-speed*k*d[0];sign=1 if signed>=0 else -1
    surface=np.exp(1j*sign*k*(p[:,:2]@d));wave=surface*np.exp(k*p[:,2])
    potential=(-1j*sign*gravity/omega)*wave
    velocity=np.column_stack([omega*d[0]*wave,omega*d[1]*wave,-1j*sign*omega*wave])
    return dict(surface_elevation=surface,potential=potential,velocity=velocity,pressure=rho*gravity*wave,
                signed_encounter_omega=signed,solver_encounter_omega=abs(signed),phase_sign=sign,wavenumber=k,
                wavevector_solver=sign*k*d)


def physical_response(solver_response,signed_encounter_omega):
    response=np.asarray(solver_response,complex)
    return response.conjugate() if signed_encounter_omega<0 else response.copy()
