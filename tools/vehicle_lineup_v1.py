"""MIT. Native Unreal model line-up of every road vehicle, two-wheeler and airport aircraft in use (review only).

    .venv/Scripts/python.exe tools/vehicle_lineup_v1.py plan  [--tag before]        # writes Saved/AssetReview/vehicle_lineup_v1/<tag>/plan.json
    .venv/Scripts/python.exe tools/ue_lock.py --label vehicles -- .venv/Scripts/python.exe tools/vehicle_lineup_v1.py build  --tag before
    .venv/Scripts/python.exe tools/ue_lock.py --label vehicles -- .venv/Scripts/python.exe tools/vehicle_lineup_v1.py render --tag before
    .venv/Scripts/python.exe tools/vehicle_lineup_v1.py sheet --tag before          # $TT_WORK_ROOT/Saved/Runs/_previews/vehicle_lineup_v1_<tag>_*.jpg

Every catalogued model is staged unchanged (unit actor scale, source / imported materials, wheels at their recorded
centres, aircraft parts at their recorded offsets) on a neutral 18 % grey deck 1000 m above the Alki scene, in a single
row along +East (vehicles nose east). One dataset export renders all of them: a version-2 camera path holds one pose
for two frames per model and view (side from the right, 3/4 front-right, top), the first frame of each pair is
discarded (temporal history after a camera cut). Material parameters are the asset defaults, not the per-vehicle
runtime randomiser, so the sheet shows mesh / material / glass / tyre / lamp fidelity of the assets themselves.
The map /Game/Maps/AssetReview/VehicleLineupV1 is a review fixture only (never a scene).
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Saved/AssetReview/vehicle_lineup_v1'
PREVIEWS = Path(str(WORK_ROOT / 'Saved/Runs/_previews'))
EDITOR = str(UE_EDITOR_CMD)
MAP = '/Game/Maps/AssetReview/VehicleLineupV1'
DECK_U = 1000.0
FOCAL_MM, SENSOR_MM = 35.0, 23.76          # UE cine default filmback width; the run manifest records the actual one
W, H, FPS = 1280, 720, 2
VIEWS = ('side', 'front34', 'top')


def catalog_rows(path):
    rows = json.loads((ROOT / path).read_text(encoding='utf-8'))['models']
    out = []
    for k in sorted(rows):
        r = rows[k]
        if not r.get('runtime_ready') or not r.get('traffic_eligible'):
            continue
        if r.get('era') in ('military', 'special') and not r.get('regional_mix_eligible'):
            continue
        parts = [dict(role='Body', mesh=r['mesh_path'], pos=[0, 0, 0], scale=[1, 1, 1])]
        for i, w in enumerate(r.get('wheels') or []):
            parts.append(dict(role=f'Wheel{i}', mesh=w['mesh_path'], pos=w['centre_m'], scale=[1, -1 if w['mirror'] else 1, 1]))
        lo, hi = r['bounds_m']
        out.append(dict(id=k, kind='ground', body_type=r.get('body_type'), rig=r.get('rig') or 'legacy_combined',
                        mix=bool(r.get('regional_mix_eligible')), dims=r['dimensions_m'], z0=-lo[2], parts=parts,
                        credit=(r.get('credits') or {}).get('author')))
    return out


def aircraft_rows():
    ops = json.loads((ROOT / 'data/airport_ops/airport_ops_v1.json').read_text())
    fleet = json.loads((ROOT / 'data/assets/vehicles/fleet_catalog.json').read_text())['models']
    gear_file = ROOT / 'data/assets/vehicles/aircraft_gear_v1.json'
    gear = json.loads(gear_file.read_text())['models'] if gear_file.exists() else {}
    out = []
    for cat, c in ops['categories'].items():
        for mid in c['models']:
            r = fleet[mid]; g = r['geometry_reference']; lo, hi = g['bounds_flu_m']
            parts = [dict(role=role, mesh=p['path'], pos=[p['position_flu_m'][0], -p['position_flu_m'][1], p['position_flu_m'][2]], scale=[1, 1, 1])
                     for role, p in r['parts'].items()]
            for i, gp in enumerate((gear.get(mid) or {}).get('primitives', [])):   # aircraft gear v1 (as TruthFleet.cpp adds it natively)
                gc = gp['centre']
                parts.append(dict(role=f'Gear{i}', cyl=gp['kind'], pos=[gc[0], -gc[1], gc[2]], axis=gp['axis'], scale=[gp['diameter'], gp['diameter'], gp['length']]))
            out.append(dict(id=mid, kind='aircraft', body_type=cat, rig='fleet', mix=True, dims=g['dimensions_flu_m'],
                            z0=-lo[2] + c.get('gear_clearance_m', 0), parts=parts, credit=(r.get('credits') or {}).get('author')))
    return out


def rot_quat_enu(look):
    """ENU look direction -> orientation_xyzw_enu (UE FRotator yaw/pitch, roll 0, converted like TruthCameraPath)."""
    de, dn, du = look
    yaw = math.atan2(-dn, de); pitch = math.atan2(du, math.hypot(de, dn))
    if math.hypot(de, dn) < 1e-6:
        yaw = -math.pi / 2   # straight down: image right = east, image up = north
    sp, cp, sy, cy = math.sin(pitch / 2), math.cos(pitch / 2), math.sin(yaw / 2), math.cos(yaw / 2)
    x, y, z, w = sp * sy * 1.0 * 1.0, -sp * cy, cp * sy, cp * cy   # CR=1, SR=0
    return [-x, y, -z, w]


def plan(tag, catalog):
    entries = catalog_rows(catalog) + aircraft_rows()
    x = 0.0; prev = None
    for e in entries:
        L = e['dims'][0]
        if prev is not None:
            gap = 30.0 if 'aircraft' in (prev['kind'], e['kind']) and prev['kind'] != e['kind'] else (25.0 if e['kind'] == 'aircraft' else max(10.0, .8 * L))
            x += prev['dims'][0] / 2 + gap + L / 2
        e['east_m'] = x; prev = e
    hfov = 2 * math.atan(SENSOR_MM / 2 / FOCAL_MM); vfov = 2 * math.atan(SENSOR_MM * H / W / 2 / FOCAL_MM)
    poses = []
    for e in entries:
        L, Wd, Hh = e['dims']
        c = [e['east_m'], 0.0, DECK_U + e['z0'] + Hh / 2 - (Hh / 2 if e['kind'] == 'aircraft' else 0)]
        if e['kind'] == 'aircraft':
            c[2] = DECK_U + e['z0'] - 0  # parts are about the bounds centre
        for v in VIEWS:
            if v == 'side':
                d = max(1.15 * L / 2 / math.tan(hfov / 2), 1.3 * Hh / 2 / math.tan(vfov / 2))
                cam = [c[0], -d, c[2] + .05 * d]
            elif v == 'front34':
                size = math.hypot(L * math.cos(math.radians(35)), Wd)
                d = max(1.2 * size / 2 / math.tan(hfov / 2), 1.6 * Hh / 2 / math.tan(vfov / 2))
                cam = [c[0] + d * math.cos(math.radians(35)) * math.cos(math.radians(14)), -d * math.sin(math.radians(35)) * math.cos(math.radians(14)),
                       c[2] + d * math.sin(math.radians(14))]
            else:
                d = max(1.15 * L / 2 / math.tan(hfov / 2), 1.2 * Wd / 2 / math.tan(vfov / 2))
                cam = [c[0], 0.0, c[2] + d]
            look = [c[i] - cam[i] for i in range(3)]
            poses.append(dict(id=e['id'], view=v, position_enu_m=cam, look_at_enu_m=c, orientation_xyzw_enu=rot_quat_enu(look)))
    keys = []
    for j, p in enumerate(poses):
        for t in ((2 * j - .3) / FPS, (2 * j + 1.6) / FPS):
            keys.append(dict(t_s=round(max(t, 0.0) if j else (0.0 if t < .01 else t), 6), position_enu_m=p['position_enu_m'], orientation_xyzw_enu=p['orientation_xyzw_enu']))
    keys[0]['t_s'] = 0.0
    folder = OUT / tag; folder.mkdir(parents=True, exist_ok=True)
    (folder / 'camera_path.json').write_text(json.dumps(dict(version=2, keys=keys)))
    data = dict(schema='truthtracks_vehicle_lineup_v1', tag=tag, catalog=catalog, map=MAP if tag == 'before' else MAP + '_' + tag, deck_up_m=DECK_U, focal_mm=FOCAL_MM, fps=FPS,
                width=W, height=H, views=list(VIEWS), entries=entries, poses=poses, duration_s=len(poses) * 2 / FPS)
    (folder / 'plan.json').write_text(json.dumps(data, indent=1))
    print(f'plan {tag}: {len(entries)} models ({sum(e["kind"] == "aircraft" for e in entries)} aircraft), {len(poses)} poses, {data["duration_s"]} s')
    return data


def build(tag):
    plan_path = OUT / tag / 'plan.json'
    log = OUT / tag / 'build.log'
    cmd = [EDITOR, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + (ROOT / 'tools/vehicle_lineup_v1_unreal.py').as_posix(),
           '-unattended', '-nosound', '-nosplash', '-noxgeshadercompile', '-abslog=' + log.as_posix()]
    env = dict(__import__('os').environ, TT_LINEUP_PLAN=str(plan_path))
    code = subprocess.run(cmd, cwd=ROOT, env=env, timeout=3600).returncode
    text = log.read_text(errors='replace') if log.exists() else ''
    ok = code == 0 and 'TT_LINEUP_BUILD_DONE' in text
    print('build', 'ok' if ok else f'FAILED code={code} see {log}')
    raise SystemExit(0 if ok else 1)


def render(tag):
    p = json.loads((OUT / tag / 'plan.json').read_text())
    report = OUT / tag / 'render_report.json'
    cmd = [sys.executable, str(ROOT / 'tools/run_dataset_export.py'), '--scene', 'online_alki', '--map', p['map'], '--duration', str(p['duration_s']),
           '--width', str(W), '--height', str(H), '--fps', str(FPS), '--samples', '6', '--count', '0', '--exposure', '0.008', '--iso', '100',
           '--aperture', '16', '--focal-length', str(FOCAL_MM), '--focus-distance', '12', '--utc', '2026-06-20T19:30:00Z', '--static-water',
           '--ships', '0', '--large-ships', '0', '--aircraft', '0', '--stable-render-sampling', '--motion-blur-quality', '0',
           '--camera-path', str(OUT / tag / 'camera_path.json'), '--timeout', '3600', '--report', str(report)]
    code = subprocess.run(cmd, cwd=ROOT, timeout=4000).returncode
    print('render exit', code, report)
    raise SystemExit(code)


def sheet(tag, run=None):
    from PIL import Image, ImageDraw, ImageFont
    p = json.loads((OUT / tag / 'plan.json').read_text())
    if run is None:
        rep = json.loads((OUT / tag / 'render_report.json').read_text()); run = rep['runs'][0]
    rgb = Path(run) / 'images/rgb'
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15); big = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 22)
    tw, th = 400, 225; per_page = 12
    by_id = {}
    for j, pose in enumerate(p['poses']):
        by_id.setdefault(pose['id'], {})[pose['view']] = rgb / f'{2 * j + 1:06d}.png'
    entries = p['entries']; PREVIEWS.mkdir(parents=True, exist_ok=True); pages = []
    for page in range(0, len(entries), per_page):
        chunk = entries[page:page + per_page]
        img = Image.new('RGB', (3 * tw + 230, len(chunk) * th + 40), (24, 26, 30)); d = ImageDraw.Draw(img)
        d.text((8, 8), f'TruthTracks vehicle line-up v1 [{tag}] - native UE, asset-default materials - side / 3/4 front / top', font=big, fill='white')
        for i, e in enumerate(chunk):
            y = 40 + i * th
            for k, v in enumerate(VIEWS):
                f = by_id[e['id']][v]
                if f.exists():
                    im = Image.open(f).convert('RGB'); im.thumbnail((tw, th)); img.paste(im, (230 + k * tw, y))
            dims = 'x'.join(f'{x:.1f}' for x in e['dims'])
            for n, line in enumerate([e['id'], f'{e["body_type"]} / {e["rig"]}', f'{dims} m', ('mix' if e['mix'] else 'not in mix'), (e.get('credit') or '')[:28]]):
                d.text((8, y + 8 + 20 * n), line, font=font, fill=(255, 255, 255) if n == 0 else (190, 195, 200))
        out = PREVIEWS / f'vehicle_lineup_v1_{tag}_{page // per_page + 1:02d}.jpg'; img.save(out, quality=88); pages.append(str(out))
    print('\n'.join(pages))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['plan', 'build', 'render', 'sheet'])
    ap.add_argument('--tag', default='before'); ap.add_argument('--catalog', default='data/assets/vehicles/ground_catalog_v3.json'); ap.add_argument('--run')
    a = ap.parse_args()
    if a.mode == 'plan':
        plan(a.tag, a.catalog)
    elif a.mode == 'build':
        build(a.tag)
    elif a.mode == 'render':
        render(a.tag)
    else:
        sheet(a.tag, a.run)


if __name__ == '__main__':
    main()
