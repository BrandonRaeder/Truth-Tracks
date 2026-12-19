"""MIT. Editor-GUI half of tools/asset_sandbox_v1.py views: opens AssetSandboxV1 and saves review stills.

Camera actors (transient, not saved) for an overview and each district (oblique from the -Y street side) plus close-ups;
one warm-up pass over every pose (shader compile / Nanite + texture streaming), a long settle, then the capture pass with
HighResShot. PNGs go to Saved/AssetReview/asset_sandbox_v1/views/. Quits the editor when done.
"""
import json
import math
import os
import time
import traceback

import unreal

OUT = os.environ['TT_SANDBOX_OUT']
VIEWS = os.path.join(OUT, 'views')
os.makedirs(VIEWS, exist_ok=True)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
W, H = int(os.environ.get('TT_SANDBOX_W', 1920)), int(os.environ.get('TT_SANDBOX_H', 1080))


def look(cam, tgt):
    dx, dy, dz = (tgt[i] - cam[i] for i in range(3))
    return unreal.Rotator(roll=0, pitch=math.degrees(math.atan2(dz, math.hypot(dx, dy))), yaw=math.degrees(math.atan2(dy, dx)))


def poses():
    lay = json.load(open(os.path.join(OUT, 'layout.json')))
    ds = lay['districts']
    out = []
    W_ = max(d['x0_m'] + d['w_m'] for d in ds); D_ = max(d['y0_m'] + d['d_m'] for d in ds)
    c = (W_ / 2, D_ / 2, 0)
    out.append(('00_overview', (c[0] - .15 * W_, -0.55 * D_, .55 * max(W_, D_) * .55), c))
    for i, d in enumerate(ds):
        cx, cy = d['x0_m'] + d['w_m'] / 2, d['y0_m'] + d['d_m'] / 2
        size = max(d['w_m'], d['d_m'])
        tz = d.get('lift_m', 0)
        out.append((f"{i + 1:02d}_{d['key']}", (cx - .25 * d['w_m'], d['y0_m'] - .55 * size, .45 * size + tz), (cx, cy, tz)))
        # close-up of the first rows (eye-ish height, 3/4 from the street side)
        near = min(60.0, .25 * d['w_m'])
        fx, fy = d['x0_m'] + near * 1.2, d['y0_m'] + 25 + near * .5
        out.append((f"{i + 1:02d}_{d['key']}_close", (fx - near * .6, fy - near * 1.1, 8 + near * .35 + tz), (fx + near * .2, fy, tz + 1.5)))
    return out


STATE = dict(i=0, phase='warm', t=time.time(), cams=[], handle=None)


def tick(dt):
    try:
        s = STATE
        now = time.time()
        if s['phase'] == 'warm' and s['i'] == 0 and now - s['t'] < 60:
            return
        if s['phase'] in ('warm', 'shoot') and s['i'] < len(s['cams']):
            name, cam, wait = s['cams'][s['i']]
            if s.get('cur') != (s['phase'], s['i']):
                ues.set_level_viewport_camera_info(cam.get_actor_location(), cam.get_actor_rotation())
                s['cur'] = (s['phase'], s['i']); s['t'] = now
                if s['phase'] == 'shoot':
                    unreal.AutomationLibrary.take_high_res_screenshot(W, H, os.path.join(VIEWS, name + '.png'), cam, False, False,
                                                                     unreal.ComparisonTolerance.LOW, '', 6.0)
                return
            if now - s['t'] < (wait if s['phase'] == 'warm' else 14):
                return
            s['i'] += 1
            return
        if s['phase'] == 'warm':
            s['phase'], s['i'], s['t'] = 'settle', 0, now
            return
        if s['phase'] == 'settle':
            if now - s['t'] > 240:
                s['phase'], s['i'] = 'shoot', 0
            return
        unreal.log(f'TT_SANDBOX_VIEWS_DONE views={len(s["cams"])} dir={VIEWS}')
        unreal.unregister_slate_post_tick_callback(s['handle'])
        unreal.SystemLibrary.quit_editor()
    except Exception:
        unreal.log_error('TT_SANDBOX_VIEWS_FAILED ' + traceback.format_exc())
        unreal.unregister_slate_post_tick_callback(STATE['handle'])
        unreal.SystemLibrary.quit_editor()


def main():
    for name, cam, tgt in poses():
        a = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(*(v * 100 for v in cam)), look(cam, tgt), transient=True)
        cc = a.camera_component
        cc.set_editor_property('field_of_view', 60.0)
        STATE['cams'].append((name, a, 20))
    unreal.log(f'TT_SANDBOX views planned {len(STATE["cams"])}')
    STATE['handle'] = unreal.register_slate_post_tick_callback(tick)


main()
