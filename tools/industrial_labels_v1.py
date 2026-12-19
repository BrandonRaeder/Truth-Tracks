"""MIT. Industrial v1 parked lot vehicles as identified stationary vehicles (docs/INDUSTRIAL_V1.md).

The runtime draws parked lot cars (scene key industrial_v1, objects kind 'parked_vehicle') as instanced meshes labelled
`car` (tt_label tag); their wheels join the body instance through the labels_v1 'attach=car' rule. These helpers give
them stable identities:

  assign_parked(static, scene, class_ids)  tools/labels_v1.py: every static `car` / `van` piece without a native group
                                           takes the id of the parked vehicle at its position (<= 1.5 m), so it gets an
                                           instance id == track id `parked_<n>` stable over the clip (and across clips
                                           of the same scene preparation).
  stationary_tracks(run_dir, duration)     tools/track_export_v1.py (opt-in, env TT_EXPORT_STATIONARY=1): one constant
                                           track per parked vehicle (zero velocity, heading = parked yaw), source
                                           'stationary_parked', for STANAG / MISB / MOT exports that want static targets.
"""
import json
import math
from pathlib import Path

import numpy as np


def parked(scene):
    """[(track_id, cls, x, y, yaw_rad, model)] of the scene's parked lot vehicles (deterministic order)."""
    out = []
    for o in (scene.get('industrial_v1') or {}).get('objects') or []:
        if o.get('kind') == 'parked_vehicle':
            tid = 'parked_' + o['id'].split('/', 1)[-1].replace('/', '_').replace(':', '_')
            out.append((tid, o['cls'], float(o['xy'][0]), float(o['xy'][1]), math.radians(float(o['yaw'])), o.get('model')))
    return out


def assign_parked(static, scene, class_ids):
    if not static or 'cls' not in static:
        return 0
    cars = parked(scene)
    if not cars:
        return 0
    want = {class_ids.get('car'), class_ids.get('van')} - {None}
    xy = np.array([[c[2], c[3]] for c in cars])
    from scipy.spatial import cKDTree
    tree = cKDTree(xy); n = 0
    for i in range(len(static['cls'])):
        if static['cls'][i] not in want or static['group'][i]:
            continue
        # bodies sit on their parked position; wheels ~1.4-1.7 m from it (the next stall's car is >= 2.3 m away)
        d, j = tree.query(static['c'][i][:2])
        if d <= (1.5 if float(np.max(static['h'][i])) >= 1.2 else 2.1):
            static['group'][i] = cars[j][0]; n += 1
    return n


def stationary_tracks(run_dir, duration_s):
    """[(track_id, cls, times[2], states[2x6], yaw[2x2], attrs)] for track_export_v1 (constant, zero velocity)."""
    run_dir = Path(run_dir)
    p = run_dir / 'scene.json'
    if not p.exists():
        return []
    scene = json.loads(p.read_text(encoding='utf-8-sig'))
    cars = parked(scene)
    if not cars:
        return []
    t = scene.get('terrain') or {}
    if t.get('heights_m'):
        from refine_terrain_surface import terrain_heights
        z = terrain_heights(t, np.array([[c[2], c[3]] for c in cars], float))
    else:
        z = np.zeros(len(cars))
    out = []
    times = np.array([0., max(float(duration_s or 0.), 1e-3)])
    for (tid, cls, x, y, yaw, model), zz in zip(cars, z):
        st = np.array([[x, y, float(zz), 0., 0., 0.]] * 2)
        out.append((tid, cls, times, st, np.array([[math.cos(yaw), math.sin(yaw)]] * 2), {'model': model, 'parked': 'true'}))
    return out
