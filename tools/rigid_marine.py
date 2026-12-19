"""Original six-DOF body-frame marine integration, SI/ENU/FLU.

Constant symmetric total inertia uses its full coadjoint momentum terms.
Mass/damping/force identification remains the caller's responsibility.
State: CG world position, xyzw body-to-world quaternion, body v and omega.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.transform import Rotation


class RigidMarine:
    def __init__(self,mass_matrix,damping=None):
        self.mass=np.asarray(mass_matrix,float)
        self.damping=np.zeros((6,6)) if damping is None else np.asarray(damping,float)
        for name,matrix in [('inertia',self.mass),('damping',self.damping)]:
            if matrix.shape!=(6,6) or not np.isfinite(matrix).all() or np.max(np.abs(matrix-matrix.T))>1e-10*max(1,np.max(np.abs(matrix))):raise ValueError('Invalid symmetric '+name)
        if np.linalg.eigvalsh(self.mass).min()<=0 or np.linalg.eigvalsh(self.damping).min()<-1e-10:raise ValueError('Inertia must be positive definite and damping passive')
        self.factor=cho_factor(self.mass,lower=True)

    def derivative(self,state,force_body):
        s=np.asarray(state,float);force=np.asarray(force_body,float)
        if s.shape!=(13,) or force.shape!=(6,) or not np.isfinite(s).all() or not np.isfinite(force).all() or np.linalg.norm(s[3:7])<1e-8:raise ValueError('Invalid marine state/load')
        q=s[3:7]/np.linalg.norm(s[3:7]);r=Rotation.from_quat(q).as_matrix();v=s[7:10];omega=s[10:13];nu=s[7:13]
        momentum=self.mass@nu;p=momentum[:3];angular=momentum[3:]
        convective=np.r_[np.cross(omega,p),np.cross(v,p)+np.cross(omega,angular)]
        qdot=.5*np.r_[q[3]*omega+np.cross(q[:3],omega),-q[:3]@omega]
        acceleration=cho_solve(self.factor,force-convective-self.damping@nu)
        return np.r_[r@v,qdot,acceleration]

    def step(self,state,time,dt,force_function):
        if not np.isfinite([time,dt]).all() or not 0<dt<=.05:raise ValueError('Use bounded marine integration step')
        s=np.asarray(state,float)
        def rhs(value,t):return self.derivative(value,force_function(value,t))
        a=rhs(s,time);b=rhs(s+a*dt/2,time+dt/2);c=rhs(s+b*dt/2,time+dt/2);d=rhs(s+c*dt,time+dt)
        result=s+dt*(a+2*b+2*c+d)/6;result[3:7]/=np.linalg.norm(result[3:7])
        if not np.isfinite(result).all():raise ValueError('Marine integration diverged')
        return result

    def energy(self,state):return .5*np.asarray(state)[7:13]@self.mass@np.asarray(state)[7:13]
