"""Bounded rigid rotor declarations in right-handed forward/left/up coordinates.

RPM is signed about axis_flu, phase is the initial rotation from the prepared
mesh pose. These are visual priors, not a propulsion or rotorcraft flight model.
Legacy Propeller records omit axis/phase and mean +X/zero respectively.
"""
import math
import re

MAX_ROTORS = 16


def articulation_id(actor, part):
    return actor + ('_propeller' if part == 'Propeller' else '_' + part)


def rotor_parameters(part, legacy=False):
    axis = part.get('axis_flu', [1, 0, 0] if legacy else None)
    rpm = part.get('spin_rpm')
    phase = part.get('phase_rad', 0)
    if not isinstance(axis, list) or len(axis) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) for v in axis) or abs(sum(v*v for v in axis)-1) > 1e-6:
        raise ValueError('Rotor axis must be a finite unit FLU vector')
    if type(rpm) not in (int, float) or not math.isfinite(rpm) or not 0 < abs(rpm) <= 10000:
        raise ValueError('Invalid signed rotor RPM')
    if type(phase) not in (int, float) or not math.isfinite(phase) or abs(phase) > math.tau:
        raise ValueError('Invalid rotor phase')
    return axis, rpm, phase


def validate_parts(parts, aircraft):
    if not isinstance(parts, dict) or 'Body' not in parts or not 1 <= len(parts) <= MAX_ROTORS+1 or (not aircraft and len(parts) != 1):
        raise ValueError('Unsupported fleet part layout')
    if len({n.lower() for n in parts}) != len(parts):
        raise ValueError('Fleet part names must be case-insensitively unique')
    for name, part in parts.items():
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}', name) or not isinstance(part, dict):
            raise ValueError('Invalid fleet part')
        if name == 'Body':
            if part.get('motion', 'static') != 'static':
                raise ValueError('Body must be static relative to the aircraft')
        else:
            if name.lower() in ('body', 'propeller') and name != 'Propeller':
                raise ValueError('Reserved fleet part name')
            if part.get('motion', 'rotor' if name == 'Propeller' else None) != 'rotor':
                raise ValueError('Non-body fleet parts must declare rotor motion')
            rotor_parameters(part, legacy=name == 'Propeller')
