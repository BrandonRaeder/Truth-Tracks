"""Swept geometry about an explicitly supplied axis; no mechanical inference."""
import numpy as np


def swept_bounds(points, axis, origin):
    p = np.asarray(points, dtype=float)
    a = np.asarray(axis, dtype=float)
    o = np.asarray(origin, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or a.shape != (3,) or o.shape != (3,):
        raise ValueError('Finite 3D points,axis and origin required')
    if not all(np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6 for v in (p, a, o)):
        raise ValueError('Geometry outside finite diagnostic bounds')
    norm = float(np.linalg.norm(a))
    if norm < 1e-12:
        raise ValueError('Nonzero explicit rotation axis required')
    a = a / norm
    relative = p-o
    axial = relative @ a
    radial = relative-axial[:, None]*a
    radii = np.linalg.norm(radial, axis=1)
    radius = float(radii.max())
    if radius < 1e-8:
        raise ValueError('No resolved geometry outside the axis')
    centres = o + axial[:, None]*a
    excursions = radii[:, None]*np.sqrt(np.maximum(0., 1.-a*a))
    low, high = (centres-excursions).min(0), (centres+excursions).max(0)
    return dict(axis=a.tolist(), axis_reference_point=o.tolist(), maximum_radius=radius,
                swept_diameter=2*radius, swept_bounds=[low.tolist(), high.tolist()],
                swept_dimensions=(high-low).tolist(), static_dimensions=np.ptp(p, axis=0).tolist(),
                scope='Exact full-turn envelope of supplied vertices around a supplied geometric axis,in input units. No SI,mechanical axis,handedness,RPM,CG or aerodynamic calibration inference.')
