"""Rigid diagnostic ground datum from explicitly selected tyre geometry."""
from math import sin, cos
import numpy as np


def ground_support_pose(points, selected, groups):
    if (len(groups)!=2 or any(not g for g in groups)
            or len({n for g in groups for n in g})!=sum(map(len,groups))
            or not {n for g in groups for n in g}<=set(selected)):
        raise ValueError('Two nonoverlapping explicit fore/aft tyre groups required')
    for name in selected:
        p=np.asarray(points[name],dtype=float)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
            raise ValueError('Finite face-referenced 3D tyre and airframe points required')
    first=np.concatenate([points[n] for n in groups[0]])
    second=np.concatenate([points[n] for n in groups[1]])
    def z(p, angle): return -p[:,0]*sin(angle)+p[:,2]*cos(angle)
    def difference(angle): return float(z(first,angle).min()-z(second,angle).min())
    lo,hi=np.radians([-25.,25.]);flo=difference(lo);fhi=difference(hi)
    if flo*fhi>=0:
        return dict(passed=False,reason='No bracketed common tyre-contact attitude within 25 degrees',groups=groups)
    for _ in range(60):
        mid=(lo+hi)/2;fm=difference(mid)
        if fm*flo>0:lo=mid;flo=fm
        else:hi=mid
    angle=(lo+hi)/2;rotation=np.array([[cos(angle),0,sin(angle)],[0,1,0],[-sin(angle),0,cos(angle)]])
    p=np.concatenate([points[n] for n in selected])@rotation.T
    contacts=[float(z(points[n],angle).min()) for g in groups for n in g]
    spread=max(contacts)-min(contacts)
    return dict(passed=spread<.002,groups=groups,angle_source_y_deg=float(np.degrees(angle)),
                dimensions=np.ptp(p,axis=0).tolist(),tyre_contact_spread_source_units=spread,
                basis='Actual face-referenced tyre meshes support a common horizontal plane after a proper rigid pitch rotation. Diagnostic ground datum only; no gear deflection, tyre loading or manufacturer ground attitude calibration.')
