"""Read-only independent shape/hash/limb/contact checks for human clip v1.

This checks preserved numeric landmarks, not engine rendering or biomechanics.
It is deliberately outside the frozen clip's generator dependencies.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ['ankle_left', 'ankle_right', 'elbow_left', 'elbow_right', 'hand_left', 'hand_right', 'head',
          'hip_left', 'hip_right', 'knee_left', 'knee_right', 'neck', 'pelvis', 'shoulder_left', 'shoulder_right']


def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(data, root=ROOT, strict_current_sources=False):
    root = Path(root).resolve()
    def bound(relative):
        p = (root / relative).resolve()
        if not p.is_relative_to(root) or not p.is_file(): raise ValueError('Missing/unsafe human provenance file: ' + str(relative))
        return p
    if data.get('schema_version') != 1 or data.get('format') != 'truthtracks_human_clip_v1' or data.get('joint_names') != JOINTS:
        raise ValueError('Invalid human clip schema/joint order')
    for role in ('asset', 'scene', 'route'):
        if file_hash(bound(data[role + '_file'])) != data[role + '_sha256']: raise ValueError('Human ' + role + ' hash mismatch')
    drift = [name for name, digest in data['source_sha256'].items() if file_hash(bound(name)) != digest]
    if drift and strict_current_sources: raise ValueError('Human current generator source hash drift')
    actors = data['actors']; frames = data['frames']; hz = data['sample_hz']; duration = data['duration_s']
    if not 1 <= len(actors) <= 64 or len({a['id'] for a in actors}) != len(actors): raise ValueError('Invalid human actors')
    if hz not in (30, 60, 120) or not math.isfinite(duration) or not 0 < duration <= 120 or len(frames) != round(duration * hz) + 1:
        raise ValueError('Invalid human clip clock/coverage')
    maximum_limb_error = 0.; maximum_plant_glide = 0.
    previous = {}
    def point(p):
        if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in p): raise ValueError('Invalid human joint/contact coordinate')
        return p
    for i, row in enumerate(frames):
        if abs(row['time_s'] - i / hz) > 1e-12 or len(row['actors']) != len(actors): raise ValueError('Human frame clock/actor count changed')
        for index, (header, actor) in enumerate(zip(actors, row['actors'])):
            scale = header['stature_m'] / 1.75
            if not 1.4 <= header['stature_m'] <= 2.05 or actor['state'] not in {'walk', 'idle'}: raise ValueError('Invalid human body/state')
            if len(actor['joints']) != len(JOINTS) or len(actor['feet']) != 2 or not math.isfinite(actor['yaw_rad']): raise ValueError('Invalid human pose layout')
            joints = dict(zip(JOINTS, map(point, actor['joints'])))
            for side in ('left', 'right'):
                for a, b, nominal in (('hip', 'knee', .46), ('knee', 'ankle', .46), ('shoulder', 'elbow', .30), ('elbow', 'hand', .28)):
                    error = abs(math.dist(joints[a + '_' + side], joints[b + '_' + side]) - nominal * scale)
                    maximum_limb_error = max(error, maximum_limb_error)
                    if error > 1e-7: raise ValueError('Human limb length changed')
            for side, foot in enumerate(actor['feet']):
                sole = point(foot['sole_enu_m'])
                if not isinstance(foot['stance'], bool) or not math.isfinite(foot['yaw_rad']): raise ValueError('Invalid human foot state')
                ankle = joints['ankle_' + ('left' if side == 0 else 'right')]
                if math.dist(ankle, (sole[0], sole[1], sole[2] + .08 * scale)) > 1e-7: raise ValueError('Human sole/ankle contact binding changed')
                key = index, side
                if key in previous and previous[key]['stance'] and foot['stance']:
                    glide = math.dist(sole, previous[key]['sole_enu_m']); maximum_plant_glide = max(glide, maximum_plant_glide)
                    if glide > 1e-7: raise ValueError('Planted human foot moved')
                previous[key] = foot
    return {'passed': True, 'actors': len(actors), 'frames': len(frames), 'duration_s': duration, 'sample_hz': hz,
            'maximum_limb_length_error_m': maximum_limb_error, 'maximum_consecutive_stance_glide_m': maximum_plant_glide,
            'current_source_drift': drift, 'scope': 'Exact preserved clip clock, bounded provenance paths/hashes, independent Euclidean limb lengths and consecutive stance stability. No native/GPU/shutter interpolation, obstacle or biomechanical validation.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('clip', type=Path); p.add_argument('--report', type=Path); p.add_argument('--strict-current-sources', action='store_true'); a = p.parse_args()
    result = validate(json.loads(a.clip.read_text()), strict_current_sources=a.strict_current_sources)
    result.update(clip=str(a.clip.resolve()), clip_sha256=file_hash(a.clip))
    if a.report: a.report.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
