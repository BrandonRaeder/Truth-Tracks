"""Explicit proper-rigid source poses, applied before SI normalization.

These operations place reviewed mesh assemblies; they do not identify a hinge,
flight configuration, rotor speed, measured shaft, or aerodynamic datum.
"""
import math
import numpy as np


def vector(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e9 for v in value)):
        raise ValueError('Finite explicit 3D '+label+' required')
    return np.asarray(value, dtype=float)


def source_poses(recipe, selected):
    """Return world-space source transforms, with no implicit hierarchy/chains."""
    operations = recipe.get('source_poses', [])
    if not isinstance(operations, list) or len(operations) > 64:
        raise ValueError('At most64 explicit source poses allowed')
    selected = set(selected)
    transforms, receipts = {}, []
    allowed = {'objects', 'pivot_source', 'axis_source', 'angle_deg', 'translation_source', 'basis'}
    for op in operations:
        if not isinstance(op, dict) or set(op)-allowed:
            raise ValueError('Unknown source pose fields; scale,reflection and shear are not allowed')
        names = op.get('objects')
        if (not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names)
                or len(set(names)) != len(names) or not set(names) <= selected or set(names) & transforms.keys()):
            raise ValueError('Pose objects must be selected,unique and assigned only once')
        if not isinstance(op.get('basis'), str) or not 5 <= len(op['basis']) <= 1000:
            raise ValueError('Explicit reviewed pose basis required')
        angle = op.get('angle_deg')
        if type(angle) not in (int, float) or not math.isfinite(angle) or not -180 <= angle <= 180:
            raise ValueError('Explicit finite angle in[-180,180] degrees required')
        pivot = vector(op.get('pivot_source'), 'pivot')
        axis = vector(op.get('axis_source'), 'axis')
        length = np.linalg.norm(axis)
        if length < 1e-12:
            raise ValueError('Nonzero source rotation axis required')
        axis /= length
        translation = vector(op.get('translation_source', [0, 0, 0]), 'translation')
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        radians = math.radians(angle)
        rotation = np.eye(3)+math.sin(radians)*skew+(1-math.cos(radians))*(skew@skew)
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = pivot-rotation@pivot+translation
        if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-12) or not np.isclose(np.linalg.det(rotation), 1):
            raise ValueError('Pose must preserve lengths and handedness')
        for name in names:
            transforms[name] = matrix.copy()
        receipts.append(dict(objects=names,basis=op['basis'],transform_source=matrix.tolist(),
                             angle_deg=angle,pivot_source=pivot.tolist(),axis_source=axis.tolist(),
                             translation_source=translation.tolist()))
    return transforms, receipts


def component_frame(component, poses):
    """Move an assembly's explicit pivot and reviewed source shaft together."""
    names = component['objects']
    touched = any(n in poses for n in names)
    pivot = vector(component['pivot_source'], 'component pivot') if 'pivot_source' in component else None
    if not touched:
        return pivot, None
    rotor = component.get('motion', 'static') == 'rotor'
    if not rotor and pivot is None:
        return None, None
    matrices = [poses.get(n, np.eye(4)) for n in names]
    if (rotor and not all(n in poses for n in names)) or not all(np.array_equal(m, matrices[0]) for m in matrices):
        raise ValueError('A posed rotor or explicit component pivot requires one complete rigid assembly pose')
    if pivot is None:
        raise ValueError('Posed rotor requires its explicit source pivot')
    matrix = matrices[0]
    moved = matrix[:3, :3]@pivot+matrix[:3, 3]
    if not rotor:
        return moved, None
    axis = vector(component.get('axis_source'), 'posed rotor source axis')
    length = np.linalg.norm(axis)
    if length < 1e-12:
        raise ValueError('Posed rotor source axis must be nonzero')
    return moved, matrix[:3, :3]@(axis/length)
