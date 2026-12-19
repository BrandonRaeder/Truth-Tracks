"""Bounded TTM1 motor trajectories and analytic shutter-time evaluation."""
import hashlib
import math
import struct
from pathlib import Path

import numpy as np
from motor_dynamics import advance


def write(path, values, laws, step=1/120):
    values = np.asarray(values, dtype='<f8'); laws = np.asarray(laws, dtype='<f8')
    if values.ndim != 3 or values.shape[2] != 3 or laws.shape != (values.shape[1], 3): raise ValueError('Motor stream shape')
    ticks, count, _ = values.shape
    if 24+count*24+ticks*count*24 > 512*1024**2: raise ValueError('Motor stream exceeds512MiB; reduce duration/count')
    path = Path(path); path.write_bytes(struct.pack('<4sIIId', b'TTM1', 1, count, ticks, step)+laws.tobytes()+values.tobytes())
    load(path)
    return dict(binary_file=path.name, binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), tracks=count, ticks=ticks, step_s=step)


def load(path, expected_hash=None):
    path = Path(path)
    if not 24 <= path.stat().st_size <= 512*1024**2: raise ValueError('Motor stream size')
    raw = path.read_bytes()
    if expected_hash is not None and hashlib.sha256(raw).hexdigest() != expected_hash: raise ValueError('Motor stream checksum mismatch')
    magic, version, count, ticks, step = struct.unpack('<4sIIId', raw[:24])
    if magic != b'TTM1' or version != 1 or not 1 <= count <= 128 or not 2 <= ticks <= 432122 or not math.isfinite(step) or abs(step-1/120) > 1e-14 or len(raw) != 24+24*count*(ticks+1): raise ValueError('Invalid motor stream header/length')
    laws = np.frombuffer(raw, dtype='<f8', count=count*3, offset=24).reshape(count, 3)
    values = np.frombuffer(raw, dtype='<f8', offset=24+count*24).reshape(ticks, count, 3)
    if not np.isfinite(laws).all() or np.any(laws[:, 0] < .005) or np.any(laws[:, 0] > .5) or np.any(laws[:, 1] < 100) or np.any(laws[:, 1] > 50000) or np.any(abs(laws[:, 2]) != 1): raise ValueError('Invalid motor laws')
    if not np.isfinite(values).all() or abs(values[:, :, 0]).max() > 1e7 or abs(values[:, :, 1:]).max() > 1047 or np.min(values[:, :, 1:]*laws[None, :, 2, None]) < 0: raise ValueError('Invalid motor angle/speed/sign')
    for track, (tau, acceleration, _) in enumerate(laws):
        for i in range(ticks-1):
            a, w = advance(*values[i, track], tau, acceleration, step)
            if abs(a-values[i+1, track, 0]) > 1e-7 or abs(w-values[i+1, track, 1]) > 1e-8: raise ValueError('Motor trajectory violates declared dynamics')
    return values, laws, step


def at(values, laws, step, track, time):
    if type(track) is not int or not 0 <= track < values.shape[1] or not math.isfinite(time) or not 0 <= time <= (len(values)-1)*step+1e-9: raise ValueError('Outside motor replay interval')
    f = min(time/step, len(values)-1); i = min(int(f), len(values)-2)
    return advance(*values[i, track], *laws[track, :2], (f-i)*step)


def load_manifest(folder, spec):
    stream = spec.get('motor_stream')
    if stream is None:
        if any(a.get('flight_profile',{}).get('integration') == 'multirotor_powered_v1' for a in spec['actors']): raise ValueError('Missing physical motor stream')
        return None
    if stream.get('binary_file') != 'motors.bin': raise ValueError('Motor stream snapshot path')
    values, laws, step = load(Path(folder)/'motors.bin', stream['binary_sha256'])
    tracks = stream['bindings']; expected = {}
    for actor in spec['actors']:
        profile = actor.get('flight_profile', {})
        if profile.get('integration') != 'multirotor_powered_v1': continue
        for motor in profile['motors']:
            expected[(actor['id'], motor['part_name'])] = [profile['motor_tau_s'], profile['motor_acceleration_rad_s2'], motor['spin']]
    if stream.get('tracks') != len(tracks) or len(tracks) != values.shape[1] or stream.get('ticks') != len(values) or stream.get('step_s') != step: raise ValueError('Motor stream dimension binding')
    actual = set(); indices = set()
    for binding in tracks:
        key = (binding['actor_id'], binding['part_name']); index = binding['track_index']
        if key in actual or key not in expected or type(index) is not int or index in indices or not 0 <= index < len(tracks) or list(laws[index]) != expected[key]: raise ValueError('Motor profile/part/law binding mismatch')
        actual.add(key); indices.add(index)
    if actual != set(expected): raise ValueError('Missing or extra motor tracks')
    return values, laws, step


def articulation_angle(articulation, time, replay=None):
    if articulation.get('motion_source') == 'motor_stream':
        if replay is None: raise ValueError('Dynamic articulation without motor stream')
        return at(*replay, articulation['motor_track_index'], time)[0]+articulation.get('phase_rad', 0.)
    if articulation.get('motion_source', 'constant_rpm') != 'constant_rpm': raise ValueError('Unknown rotor motion source')
    return time*articulation['rpm']*math.tau/60+articulation.get('phase_rad', 0.)
