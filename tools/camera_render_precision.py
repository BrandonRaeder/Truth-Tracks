"""MIT. Separate camera pose checks from coordinate-scaled view translation.

Installed UE5.8 FInverseRotationMatrix<double> uses float UE_PI when converting
Euler degrees to radians. UE TQuat::Slerp also uses normalized linear quaternion
interpolation at abs(dot)>=.9999, unlike the ideal SLERP camera-path reference.
Model that documented branch explicitly, retain its measured delta from the
requested path, and keep origin and t=-R*origin checks independent.
"""
import math
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

MATRIX_DECIMAL_HALF_STEP = .5e-12  # native CSV %.12f
ORIGIN_DECIMAL_HALF_STEP_M = .5e-9  # native CSV %.9f metres
DOUBLE_EPSILON = np.finfo(np.float64).eps
FLOAT_PI_RELATIVE_ERROR = abs(float(np.float32(math.pi))/math.pi-1.)
TIME_DECIMAL_HALF_STEP_S = .5e-12  # native sample time CSV %.12f


def _view_euler(rotation):
    body_enu = np.column_stack((rotation[2], -rotation[0], -rotation[1]))
    flip = np.diag([1., -1., 1.])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return Rotation.from_matrix(flip@body_enu@flip).as_euler('ZYX')


def renderer_rotation_reference(rotation):
    """Return predicted UE float-pi view axes and a conservative angle bound."""
    flip = np.diag([1., -1., 1.])
    angles = _view_euler(rotation)
    # Euler products are Lipschitz with each element's derivative <=1 per angle.
    # Normalized yaw/roll are <=pi, pitch<=pi/2; use that global bound at gimbal lock.
    angle_sum = 2.5*math.pi if abs(math.cos(angles[1])) < 1.e-6 else float(np.abs(angles).sum())
    angle_bound = angle_sum*FLOAT_PI_RELATIVE_ERROR
    native_body = flip@Rotation.from_euler('ZYX', angles*(float(np.float32(math.pi))/math.pi)).as_matrix()@flip
    return np.array([-native_body[:, 1], -native_body[:, 2], native_body[:, 0]]), angle_bound


def native_path_rotation_reference(path,time_s):
    """Installed UE5.8.3 UnrealMath.cpp TQuat<double>::Slerp_NotNormalized.

    Inputs are saved normalized endpoints, not fitted renderer samples. Match
    the shortest-arc sign, exact .9999 branch and final normalization; report a
    separate time-CSV rounding sensitivity. This does not change the ideal
    camera_path evaluator or any native pose.
    """
    duration=float(path['duration_s']);assert math.isfinite(duration) and duration>0
    a=np.asarray(path['start']['orientation_xyzw_enu'],float);b=np.asarray(path['end']['orientation_xyzw_enu'],float)
    assert a.shape==b.shape==(4,) and np.isfinite(a).all() and np.isfinite(b).all()
    a=a/math.sqrt(sum(float(v)*float(v)for v in a));b=b/math.sqrt(sum(float(v)*float(v)for v in b))
    raw=sum(float(a[i])*float(b[i])for i in range(4));sign=1. if raw>=0 else -1.;cosine=min(1.,abs(raw))
    t=float(np.clip(time_s/duration,0.,1.)) if path.get('enabled',True) else 0.
    nlerp=cosine>=.9999;scale0=1.-t;scale1=t*sign
    if not nlerp:
        omega=math.acos(cosine);inverse_sine=1./math.sin(omega)
        scale0=math.sin(scale0*omega)*inverse_sine;scale1=math.sin(scale1*omega)*inverse_sine
    q=scale0*a+scale1*b;q=q/math.sqrt(sum(float(v)*float(v)for v in q))
    body=Rotation.from_quat(q).as_matrix();view=np.array([-body[:,1],-body[:,2],body[:,0]])
    # For NLERP, |dq/dt| <= |b-a|/min|lerp|; rotation-element
    # sensitivity <=2|dq/dt|. Factor4 also bounds the float-pi conversion.
    rate=(4*math.sqrt(max(0.,2-2*cosine))/math.sqrt((1+cosine)/2) if nlerp else 4*math.acos(cosine))/duration
    if not path.get('enabled',True):rate=0.
    gamma8=8*DOUBLE_EPSILON/(1-8*DOUBLE_EPSILON)
    time_uncertainty=TIME_DECIMAL_HALF_STEP_S+gamma8*max(abs(float(time_s)),duration)
    return view,nlerp,rate*time_uncertainty


def validate_transform(expected_position, expected_extrinsics, actual_origin, actual_extrinsics,*,camera_path=None,time_s=None):
    position=np.asarray(expected_position,dtype=float);expected=np.asarray(expected_extrinsics,dtype=float)
    origin=np.asarray(actual_origin,dtype=float);actual=np.asarray(actual_extrinsics,dtype=float)
    assert position.shape==origin.shape==(3,) and expected.shape==actual.shape==(3,4)
    assert np.isfinite(position).all() and np.isfinite(origin).all() and np.isfinite(expected).all() and np.isfinite(actual).all()
    rotation=actual[:,:3];q=MATRIX_DECIMAL_HALF_STEP
    origin_error=float(np.linalg.norm(origin-position))
    assert origin_error<.0001,('camera_origin_error_m',origin_error)
    predicted_rotation,angle_bound=renderer_rotation_reference(expected[:,:3])
    rotation_error=float(np.max(np.abs(rotation-expected[:,:3])))
    rotation_limit=angle_bound+2*q+64*DOUBLE_EPSILON
    interpolation_delta=0.;model_limit=0.;nlerp=False
    if camera_path is not None:
        assert time_s is not None and math.isfinite(time_s)
        native_ideal,nlerp,time_rounding=native_path_rotation_reference(camera_path,time_s)
        interpolation_delta=float(np.max(np.abs(native_ideal-expected[:,:3])))
        predicted_rotation,_=renderer_rotation_reference(native_ideal)
        angles=_view_euler(native_ideal)
        # Source operation budget: <=64 quaternion normalize/interpolate ops,
        # <=64 quaternion/Euler conversion ops, <=224 two4x4 matrix-product
        # ops, <=64 view-axis conversion ops, plus trig/evaluation roundings.
        # gamma512 bounds these unit-scale float64 roundings; Euler inversion
        # propagates with sec(pitch). CSV quantization is a separate half-step.
        gamma512=512*DOUBLE_EPSILON/(1-512*DOUBLE_EPSILON)
        condition=1.+1./max(abs(math.cos(float(angles[1]))),1.e-6)
        model_limit=q+gamma512*condition+time_rounding*condition
        residual=float(np.max(np.abs(rotation-predicted_rotation)))
        assert residual<=model_limit,('camera_renderer_rotation_model_error',residual,model_limit)
        # Only the actual documented native pipeline delta buys a departure
        # from idealSLERP. The tight residual check independently rejects any
        # extra rotation, even if its maximum component fits this scalar bound.
        rotation_limit=float(np.max(np.abs(predicted_rotation-expected[:,:3])))+model_limit
    assert rotation_error<=rotation_limit,('camera_rotation_error',rotation_error,rotation_limit)
    orthogonality_error=float(np.max(np.abs(rotation@rotation.T-np.eye(3))))
    orthogonality_limit=6*q+3*q*q+64*DOUBLE_EPSILON
    assert orthogonality_error<=orthogonality_limit and np.linalg.det(rotation)>0,('camera_rotation_not_rigid',orthogonality_error)
    # Log rounding of R and origin plus 8 float64 multiply/add/unit-conversion
    # roundings. This scales with coordinate magnitude, unlike a flat t tolerance.
    gamma8=8*DOUBLE_EPSILON/(1-8*DOUBLE_EPSILON)
    consistency_limits=(q+q*np.abs(origin).sum()+ORIGIN_DECIMAL_HALF_STEP_M*np.abs(rotation).sum(axis=1)
                        +3*q*ORIGIN_DECIMAL_HALF_STEP_M+gamma8*(np.abs(rotation)@np.abs(origin)))
    consistency=np.abs(actual[:,3]+rotation@origin)
    assert np.all(consistency<=consistency_limits),('camera_view_translation_inconsistent_m',consistency.tolist(),consistency_limits.tolist())
    # Independent comparison to the requested pose, with the measured accepted
    # angular difference propagated through t=-R*p. A corrupted t or origin still
    # fails the separate checks above; angular error cannot buy arbitrary drift.
    translation_limits=(np.abs(rotation-expected[:,:3])@np.abs(position)
                        +np.abs(rotation)@np.abs(origin-position)+consistency_limits)
    translation_errors=np.abs(actual[:,3]-expected[:,3])
    assert np.all(translation_errors<=translation_limits+gamma8*(np.abs(expected[:,:3])@np.abs(position))),('camera_translation_error_m',translation_errors.tolist(),translation_limits.tolist())
    ulps=np.abs(np.spacing(expected[:,:3].astype(np.float32)).astype(float))
    ulps=np.maximum(ulps,np.finfo(np.float32).eps)  # one unit-scale matrix ULP, stable at exact zero
    return dict(origin_error_m=origin_error,rotation_max_abs_error=rotation_error,rotation_max_abs_limit=rotation_limit,
                rotation_unit_float32_ulps=float(np.max(np.abs(rotation-expected[:,:3])/ulps)),
                native_path_nlerp_branch=float(nlerp),native_path_interpolation_max_abs_delta=interpolation_delta,
                float_pi_model_max_abs_error=float(np.max(np.abs(rotation-predicted_rotation))),
                renderer_model_rounding_max_abs_limit=model_limit,
                view_translation_consistency_error_m=float(consistency.max()),
                view_translation_consistency_limit_m=float(consistency_limits.max()),
                translation_max_abs_error_m=float(translation_errors.max()),
                translation_max_abs_limit_m=float(translation_limits.max()),
                orthogonality_max_abs_error=orthogonality_error)
