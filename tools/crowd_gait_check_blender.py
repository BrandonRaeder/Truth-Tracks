"""MIT. Mesh-level gait check (Blender, CPU, no export): skins the MakeHuman CC0 bodies of the crowd bake with the crowd rig, poses
every locomotion cycle of tools/crowd_gait.py and measures what a viewer sees - not just the landmarks:
  * feet: lateral position of each foot's sole vertices relative to the pelvis midline (step width = left - right centroid),
    the innermost sole vertex of each foot (crossing = a left-foot vertex right of the midline or vice versa);
  * legs: inner-surface gap between the left and right shank/thigh at equal heights (negative = the meshes interpenetrate);
  * hands: innermost hand vertex relative to the midline (hands crossing in front of the body) and the forward/back excursion;
  * pelvis yaw / lateral sway / vertical bob from the landmarks; shoulder flexion/extension and knee flexion ranges.

Run: "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
         --python tools/crowd_gait_check_blender.py -- [--bodies fa,ma] [--out reports/crowd/gait_check_v5.json]
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import crowd_gait  # noqa: E402
import makehuman_macro as mh  # noqa: E402
import bake_crowd_v2_blender as v2  # noqa: E402


def body_object(body):
    keep = [f for f, g in zip(body.faces, body.groups) if g == 'body']
    used = sorted({i for f in keep for i in f}); idx = {i: n for n, i in enumerate(used)}
    me = bpy.data.meshes.new('chk_' + body.key); me.from_pydata([tuple(body.P[i]) for i in used], [], [[idx[i] for i in f] for f in keep]); me.update()
    obj = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(obj)
    groups = {}
    for n, i in enumerate(used):
        for b, w in body.W[i].items():
            if b not in groups: groups[b] = obj.vertex_groups.new(name=b)
            groups[b].add([n], w, 'REPLACE')
    dom = np.array([body.dom[i] for i in used])
    return obj, dom


def evaluate(obj):
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    P = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', P); ev.to_mesh_clear()
    return P.reshape(-1, 3)


def measure(P, dom, pose, rest):
    j = pose['joints_enu_m']; mid = j['pelvis'][1]; out = {}
    for side, s in (('left', 1), ('right', -1)):
        sole = P[(dom == 'foot_' + side)]
        sole = sole[sole[:, 2] < sole[:, 2].min() + .04]
        out['foot_' + side] = float(sole[:, 1].mean() - mid); out['foot_inner_' + side] = float(s * (sole[:, 1] * s).min() - mid) if len(sole) else 0.
        hand = P[dom == 'hand_' + side]
        out['hand_inner_' + side] = float(s * ((hand[:, 1] - mid) * s).min()); out['hand_x_' + side] = float(hand[:, 0].mean() - j['pelvis'][0])
    # inner-surface gap between the legs in 4 cm height slices from the ankle to the crotch (only where the legs overlap in x).
    gap = 9.
    L = P[np.isin(dom, ['thigh_left', 'shin_left'])]; R = P[np.isin(dom, ['thigh_right', 'shin_right'])]
    for z in np.arange(.12, rest['hip_z'] - .12, .04):
        a = L[np.abs(L[:, 2] - z) < .02]; b = R[np.abs(R[:, 2] - z) < .02]
        if len(a) < 4 or len(b) < 4: continue
        if a[:, 0].max() < b[:, 0].min() - .02 or b[:, 0].max() < a[:, 0].min() - .02: continue  # legs apart along x: no crossing possible
        gap = min(gap, float(a[:, 1].min() - b[:, 1].max()))
    out['leg_gap'] = gap
    return out


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    bodies = ['fa', 'ma']; out_path = ROOT / 'reports/crowd/gait_check_v5.json'; modes = None
    for i, k in enumerate(argv):
        if k == '--bodies': bodies = argv[i + 1].split(',')
        if k == '--out': out_path = ROOT / argv[i + 1]
        if k == '--modes': modes = argv[i + 1].split(',')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    V0, faces, groups = mh.base(); v2.WEIGHTS = mh.crowd_weights(len(V0)); v2.BODY_MASK = np.zeros(len(V0), bool)
    for f, g in zip(faces, groups):
        if g == 'body': v2.BODY_MASK[f] = True
    report = dict(tool='tools/crowd_gait_check_blender.py', gait=dict(file='tools/crowd_gait.py'), bodies={})
    for bkey in bodies:
        spec = v2.BODIES[bkey]; body = v2.Body(bkey, spec); g_, a_, m_, _ = spec['macro']
        heavy = v2.Body(bkey, dict(spec, macro=(g_, a_, m_, 1.))) if spec['age'] != 'child' else None
        rig = v2.make_rig(body); obj, dom = body_object(body)
        mod = obj.modifiers.new('Armature', 'ARMATURE'); mod.object = rig; obj.parent = rig
        res = {}
        # Body shape: the runtime adds w x (heavy - average) with w up to 3 (BMI ~32); the heavy body is posed with the shape-1 pose
        # (crowd_gait: wider stance / arm clearance), exactly like the bake's heavy VAT.
        hv = None
        if heavy is not None:
            used = sorted({i for f, g in zip(body.faces, body.groups) if g == 'body' for i in f}); hv = (np.array(body.P[used]), np.array(heavy.P[used]))
        def posed(pose, shape):
            if shape and hv is not None: obj.data.vertices.foreach_set('co', hv[1].ravel()); obj.data.update()
            v2.set_pose(rig, body, pose); P = evaluate(obj)
            if shape and hv is not None: obj.data.vertices.foreach_set('co', hv[0].ravel()); obj.data.update()
            return P
        for mode, L, n, fn in crowd_gait.locomotion_cycles(body.rest, body.k):
            if modes and mode not in modes: continue
            rows = []; lm = []; heavy_rows = []
            for i in range(n):
                pose = fn(i / n); A = posed(pose, 0); rows.append(measure(A, dom, pose, body.rest)); lm.append(crowd_gait.pose_kinematics(pose))
                if hv is not None:
                    H = posed(fn(i / n, 1.), 1)
                    heavy_rows.append({w: measure(A + w * (H - A), dom, pose, body.rest) for w in (1., 3.)})
            agg = lambda k, f: round(float(f([r[k] for r in rows])), 4)
            res[mode] = dict(stride_m=round(L, 4), phases=n, cycle_contact_slide_cm=round(100 * crowd_gait.cycle_contact_slide(fn, L, body.rest), 2),
                             step_width_m=dict(mean=round(float(np.mean([r['foot_left'] - r['foot_right'] for r in rows])), 4)),
                             foot_lateral_m=dict(left_min=agg('foot_left', min), right_max=agg('foot_right', max)),
                             foot_inner_m=dict(left_min=agg('foot_inner_left', min), right_max=agg('foot_inner_right', max)),
                             hand_inner_m=dict(left_min=agg('hand_inner_left', min), right_max=agg('hand_inner_right', max)),
                             hand_fore_aft_m=dict(right_min=agg('hand_x_right', min), right_max=agg('hand_x_right', max)),
                             leg_gap_min_m=agg('leg_gap', min),
                             kinematics={k: [round(min(x[k] for x in lm), 2), round(max(x[k] for x in lm), 2)] for k in lm[0]})
            if heavy_rows:
                res[mode]['morph'] = {f'w{int(w)}': dict(leg_gap_min_m=round(min(r[w]['leg_gap'] for r in heavy_rows), 4),
                                                          step_width_m=round(float(np.mean([r[w]['foot_left'] - r[w]['foot_right'] for r in heavy_rows])), 4),
                                                          hand_inner_min_m=round(min(min(r[w]['hand_inner_left'], -r[w]['hand_inner_right']) for r in heavy_rows), 4))
                                      for w in (1., 3.)}
            print('GAITCHECK', bkey, mode, json.dumps(res[mode]), flush=True)
        report['bodies'][bkey] = res
        bpy.data.objects.remove(obj); bpy.data.objects.remove(rig)
    out_path.parent.mkdir(parents=True, exist_ok=True); out_path.write_text(json.dumps(report, indent=1) + '\n')
    print('GAITCHECK_DONE', out_path)


if __name__ == '__main__':
    main()
