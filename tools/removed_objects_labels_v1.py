"""MIT. Removed-object re-population (scene key removed_objects_3d_v1, tools/place_removed_objects_v1.py) as identified
static targets.

  assign_static(static, scene, class_ids)  tools/labels_v1.py: every static piece of class car / van / truck / bus /
                                           aircraft / boat / train without a native group whose centre lies inside a placed
                                           object's footprint (+0.6 m) takes that object's id (static_<hash>), so wheels,
                                           propellers and the body share one instance id == track id, stable over the clip
                                           and across clips of the same scene preparation. Rail cars of one removed train
                                           share the train's group id.
  stationary_tracks(run_dir, duration)     tools/track_export_v1.py (opt-in, env TT_EXPORT_STATIONARY=1): one constant
                                           track per placed object (zero velocity, heading = yaw), source 'stationary_static'.
"""
import json
import math
from pathlib import Path

import numpy as np

CLASSES = ('car', 'van', 'truck', 'bus', 'aircraft', 'boat', 'train')


def placed(scene):
    return ((scene.get('removed_objects_3d_v1') or {}).get('objects')) or []


def assign_static(static, scene, class_ids):
    if not static or 'cls' not in static:
        return 0
    objs = placed(scene)
    if not objs:
        return 0
    want = {class_ids.get(c) for c in CLASSES} - {None}
    C = np.array([o['xy'] for o in objs], float)
    yaw = np.radians([o['yaw'] for o in objs])
    hl = np.array([o['length_m'] / 2 + .6 for o in objs]); hw = np.array([o['width_m'] / 2 + .6 for o in objs])
    ids = [o.get('group') or o['id'] for o in objs]
    from scipy.spatial import cKDTree
    tree = cKDTree(C); rmax = float(np.max(np.hypot(hl, hw)))
    n = 0
    for i in range(len(static['cls'])):
        if static['cls'][i] not in want or static['group'][i]:
            continue
        p = static['c'][i][:2]
        for j in tree.query_ball_point(p, rmax):
            d = p - C[j]; u = d[0] * math.cos(yaw[j]) + d[1] * math.sin(yaw[j]); v = -d[0] * math.sin(yaw[j]) + d[1] * math.cos(yaw[j])
            if abs(u) <= hl[j] and abs(v) <= hw[j]:
                static['group'][i] = ids[j]; n += 1
                break
    return n


def stationary_tracks(run_dir, duration_s):
    p = Path(run_dir) / 'scene.json'
    if not p.exists():
        return []
    scene = json.loads(p.read_text(encoding='utf-8-sig'))
    objs = placed(scene)
    if not objs:
        return []
    t = scene.get('terrain') or {}
    xy = np.array([o['xy'] for o in objs], float)
    if t.get('heights_m'):
        from refine_terrain_surface import terrain_heights
        z = terrain_heights(t, xy)
    else:
        z = np.zeros(len(objs))
    times = np.array([0., max(float(duration_s or 0.), 1e-3)])
    out, seen = [], set()
    for o, zz in zip(objs, z):
        tid = o.get('group') or o['id']
        if tid in seen:
            continue
        seen.add(tid)
        zz = float(o['z']) if o.get('sup') == 'abs' else float(zz)
        st = np.array([[o['xy'][0], o['xy'][1], zz, 0., 0., 0.]] * 2)
        a = math.radians(o['yaw'])
        out.append((tid, o['cls'], times, st, np.array([[math.cos(a), math.sin(a)]] * 2),
                    {'model': o.get('model'), 'static': 'true', 'source': 'removed_objects_3d_v1'}))
    return out
