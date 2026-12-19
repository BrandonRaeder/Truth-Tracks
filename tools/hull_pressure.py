"""Original hull pressure integration in world ENU, SI units.

Surface triangles keep their authored outward orientation. Flat-water
hydrostatics uses exact linear pressure and degree-two moment quadrature.
This module supplies forces, not calibrated vessel dynamics.
"""
import numpy as np

RHO=1025.
G=9.80665
BARYCENTRIC=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])


def validate_mesh(vertices,triangles):
    v=np.asarray(vertices,float);f=np.asarray(triangles)
    if v.ndim!=2 or v.shape[1]!=3 or not 4<=len(v)<=200000 or not np.isfinite(v).all():raise ValueError('Invalid hull vertices')
    if f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not 4<=len(f)<=400000 or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid hull triangles')
    p=v[f];area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    if np.any(area<1e-12):raise ValueError('Degenerate hull triangles')
    directed=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);edges=np.sort(directed,axis=1)
    _,inverse,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    balance=np.bincount(inverse,weights=np.where(directed[:,0]<directed[:,1],1.,-1.))
    if np.any(counts!=2) or np.any(balance!=0):raise ValueError('Hull must be closed, manifold and consistently oriented')
    volume=np.einsum('ij,ij->i',p[:,0],np.cross(p[:,1],p[:,2])).sum()/6
    if volume<=0:raise ValueError('Hull must have positive outward volume')
    return v,f.astype(np.int64),float(volume)


def clip_surface(triangles,depths):
    """Clip each oriented triangle at its interpolated zero-depth contour.

    Positive depth means submerged. For a flat plane this is exact. Passing
    varying vertex depths approximates a curved waterline piecewise linearly.
    Returned triangles omit a free-surface cap, where gauge pressure is zero.
    """
    p=np.asarray(triangles,float);d=np.asarray(depths,float)
    if p.ndim!=3 or p.shape[1:]!=(3,3) or d.shape!=p.shape[:2] or not np.isfinite(p).all() or not np.isfinite(d).all():raise ValueError('Invalid pressure clipping inputs')
    wet=d>=0;counts=wet.sum(axis=1);parts=[p[counts==3]]
    for count in [1,2]:
        ids=np.nonzero(counts==count)[0]
        if not len(ids):continue
        q=p[ids];h=d[ids];a=np.argmax(wet[ids] if count==1 else ~wet[ids],axis=1);b=(a+1)%3;c=(a+2)%3;rows=np.arange(len(ids))
        pa,pb,pc=q[rows,a],q[rows,b],q[rows,c];ha,hb,hc=h[rows,a],h[rows,b],h[rows,c]
        ab=pa+(pb-pa)*(ha/(ha-hb))[:,None];ac=pa+(pc-pa)*(ha/(ha-hc))[:,None]
        if count==1:parts.append(np.stack([pa,ab,ac],axis=1))
        else:
            parts.append(np.stack([ab,pb,pc],axis=1));parts.append(np.stack([ab,pc,ac],axis=1))
    result=np.concatenate(parts,axis=0)
    areas=np.linalg.norm(np.cross(result[:,1]-result[:,0],result[:,2]-result[:,0]),axis=1)
    return result[areas>1e-12]


def quadrature(triangles):
    p=np.asarray(triangles,float)
    if p.ndim!=3 or p.shape[1:]!=(3,3):raise ValueError('Invalid pressure triangles')
    return np.einsum('qa,tac->tqc',BARYCENTRIC,p),.5*np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])


def integrate_pressure(triangles,pressure_pa,center_of_mass_world):
    points,area_vectors=quadrature(triangles);pressure=np.asarray(pressure_pa,float);cg=np.asarray(center_of_mass_world,float)
    if pressure.shape!=points.shape[:2] or cg.shape!=(3,) or not np.isfinite(pressure).all() or not np.isfinite(cg).all():raise ValueError('Invalid pressure or moment reference')
    forces=-pressure[:,:,None]*area_vectors[:,None,:]/3
    force=forces.sum(axis=(0,1));moment=np.cross(points-cg,forces).sum(axis=(0,1))
    return np.r_[force,moment]


class HullPressure:
    def __init__(self,vertices,triangles,center_of_mass_body,mass_kg,rho=RHO,gravity=G):
        self.vertices,self.triangles,self.closed_volume=validate_mesh(vertices,triangles)
        self.cg=np.asarray(center_of_mass_body,float)
        if self.cg.shape!=(3,) or not np.isfinite(self.cg).all() or not np.isfinite([mass_kg,rho,gravity]).all() or min(mass_kg,rho,gravity)<=0:raise ValueError('Invalid hull loading')
        self.mass=float(mass_kg);self.rho=float(rho);self.gravity=float(gravity)

    def world_vertices(self,cg_world,rotation):
        p=np.asarray(cg_world,float);r=np.asarray(rotation,float)
        if p.shape!=(3,) or r.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(r).all() or np.max(np.abs(r.T@r-np.eye(3)))>1e-8 or abs(np.linalg.det(r)-1)>1e-8:raise ValueError('Invalid rigid hull pose')
        return (self.vertices-self.cg)@r.T+p

    def hydrostatic(self,cg_world,rotation,water_level=0.,include_weight=True):
        if not np.isfinite(water_level):raise ValueError('Invalid water level')
        vertices=self.world_vertices(cg_world,rotation);p=vertices[self.triangles]
        clipped=clip_surface(p,water_level-p[:,:,2]);points,_=quadrature(clipped)
        pressure=self.rho*self.gravity*(water_level-points[:,:,2]);load=integrate_pressure(clipped,pressure,cg_world)
        if include_weight:load[2]-=self.mass*self.gravity
        return load

    def potential(self,cg_world,rotation,water_level=0.):
        if not np.isfinite(water_level):raise ValueError('Invalid water level')
        vertices=self.world_vertices(cg_world,rotation);p=vertices[self.triangles]
        clipped=clip_surface(p,water_level-p[:,:,2]);points,areas=quadrature(clipped)
        # Divergence theorem: integral(z dV)=1/2 integral(z^2 n_z dA).
        # The omitted cap is at relative z=0, so contributes exactly zero.
        first_z=.5*np.sum(areas[:,2]*np.mean((points[:,:,2]-water_level)**2,axis=1))
        return self.mass*self.gravity*(np.asarray(cg_world)[2]-water_level)-self.rho*self.gravity*first_z

    def stiffness(self,step_m=1e-4,step_rad=1e-5):
        from scipy.spatial.transform import Rotation
        if not 0<step_m<.01 or not 0<step_rad<.01:raise ValueError('Invalid stiffness perturbation')
        columns=[]
        for dof,step in enumerate([step_m,step_rad,step_rad]):
            loads=[]
            for sign in [-1,1]:
                p=self.cg.copy();r=np.eye(3)
                if dof==0:p[2]+=sign*step
                else:
                    vector=np.zeros(3);vector[dof-1]=sign*step;r=Rotation.from_rotvec(vector).as_matrix()
                loads.append(self.hydrostatic(p,r)[[2,3,4]])
            columns.append(-(loads[1]-loads[0])/(2*step))
        return np.column_stack(columns)
