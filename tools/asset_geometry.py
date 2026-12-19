"""Right-handed source -> forward/left/up SI geometry normalization."""
import math
import numpy as np
AXES={sign+axis:np.eye(3)[i]*(1 if sign=='+' else -1) for i,axis in enumerate('XYZ') for sign in '+-'}

def normalization(points,spec,reference_points=None):
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all():raise ValueError('Finite 3D geometry required')
    forward=AXES.get(spec.get('forward_axis'));up=AXES.get(spec.get('up_axis'))
    if forward is None or up is None or np.dot(forward,up)!=0:raise ValueError('Orthogonal explicit source axes required')
    rotation=np.stack([forward,np.cross(up,forward),up]);assert np.linalg.det(rotation)>0
    oriented=p@rotation.T;low=oriented.min(axis=0);high=oriented.max(axis=0);extent=high-low
    if np.any(extent<=1e-8):raise ValueError('Degenerate geometry envelope')
    reference=None
    if reference_points is not None:
        reference=np.asarray(reference_points,dtype=float)
        if reference.ndim!=2 or reference.shape[1]!=3 or len(reference)<3 or not np.isfinite(reference).all():raise ValueError('Finite 3D reference geometry required')
        reference_oriented=reference@rotation.T;reference_extent=np.ptp(reference_oriented,axis=0)
        if np.any(reference_extent<=1e-8):raise ValueError('Degenerate reference geometry envelope')
    else:reference_extent=extent
    targets=spec.get('target_dimensions_m',{});anchor=spec.get('scale_anchor','length')
    axes={'length':0,'width':1,'height':2}
    if anchor not in axes or anchor not in targets:raise ValueError('Explicit scale anchor and target dimension required')
    if any(k not in axes or type(v) not in (int,float) or not math.isfinite(v) or not .001<=v<=10000 for k,v in targets.items()):raise ValueError('Invalid target dimensions')
    scale=targets[anchor]/reference_extent[axes[anchor]];tolerance=spec.get('dimension_tolerance_fraction',.05)
    if type(tolerance) not in (int,float) or not math.isfinite(tolerance) or not 0<tolerance<=.1:raise ValueError('Dimension tolerance must be >0 and <=10%')
    errors={k:float(abs(reference_extent[axes[k]]*scale-v)/v) for k,v in targets.items()}
    if any(v>tolerance for v in errors.values()):raise ValueError('Uniform scale fails reference proportions; hold for geometry/variant review: '+str(errors))
    origin=spec.get('origin','bounds_center')
    if origin=='bounds_center':centre=(low+high)*.5
    elif origin=='ground_center':centre=np.array([(low[0]+high[0])*.5,(low[1]+high[1])*.5,low[2]])
    elif origin=='explicit_source':
        source_origin=np.asarray(spec.get('origin_source'),dtype=float)
        if source_origin.shape!=(3,) or not np.isfinite(source_origin).all():raise ValueError('Explicit source reference requires a finite three-vector')
        centre=rotation@source_origin
    else:raise ValueError('Unknown geometric origin; measured CG requires a separate reviewed recipe')
    matrix=np.eye(4);matrix[:3,:3]=rotation*scale;matrix[:3,3]=-centre*scale
    result=p@matrix[:3,:3].T+matrix[:3,3]
    geometry=dict(uniform_scale=float(scale),bounds_flu_m=[result.min(axis=0).tolist(),result.max(axis=0).tolist()],
                       dimensions_flu_m=np.ptp(result,axis=0).tolist(),relative_reference_errors=errors,
                       dimension_basis=spec.get('dimension_basis','unresolved'),origin=origin,
                       origin_scope='Explicit scenario reference, not a measured centre of gravity' if origin=='explicit_source' else 'Geometric reference, not a measured centre of gravity')
    if origin=='explicit_source':geometry['origin_source']=source_origin.tolist()
    if reference is not None:
        transformed=reference@matrix[:3,:3].T+matrix[:3,3]
        geometry.update(reference_dimensions_flu_m=np.ptp(transformed,axis=0).tolist(),reference_bounds_flu_m=[transformed.min(0).tolist(),transformed.max(0).tolist()],
            reference_scope='Explicit selected reference parts only; full mesh envelope remains in dimensions_flu_m for runtime placement.')
    return matrix,geometry
