"""MIT. Eye-level street cameras for street furniture v1 checks (deterministic, scene data only).

    street_views_v1.py plan data/scenes/<scene>.json [...] [--out reports/benchmark/street_views_v1.json]
    street_views_v1.py compose <before_label> <after_label> [--views reports/benchmark/street_views_v1.json]

plan: candidate cameras stand on a sidewalk / verge 1.0-1.6 m behind the kerb of a street (rank >= residential), 1.7 m above
the support, looking along the street with a slight turn toward the carriageway. Score = furniture items (non-flat) and
facade signs in a 70 deg cone between 4 and 45 m, minus anything within 2.5 m of the lens (posts, trees, walls) and minus
building occlusion of the first 10 m. The best camera per scene goes into a run_benchmark_grid views file (view 'near').
Render: run_benchmark_grid.py <views> <label> --views-only near (TT_STREET_FURNITURE=0 in the environment for 'before').
compose: before/after pairs -> reports/screenshots/progress/street_<scene>.png and a sheet street_furniture_v1.png.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
UTC = {'newloc_siena': '2026-06-21T09:45:00Z', 'newloc_osaka': '2026-06-21T02:30:00Z'}   # local mid-morning (from the regional view plans)


def plan_scene(path):
    import shapely
    import scene_qa_v1
    scene = json.loads(Path(path).read_text(encoding='utf-8'))
    sf = scene['street_furniture_v1']
    m = scene_qa_v1.SceneModel(scene, Path(path))
    flat = {'drain_grate', 'tree_grate', 'tactile_warn', 'tactile_guide', 'valve_cover', 'utility_lid'}
    items = [it for it in sf['items'] if it['mesh'] not in flat]
    P = np.asarray([it['xy'] for it in items], float)
    W = np.asarray([2.5 if it['kind'] in ('fascia', 'blade_sign') else (1.5 if it['kind'] in ('sign', 'shelter', 'vending', 'bicycle', 'scooter') else 1.) for it in items])
    trees = []
    for g in sf.get('street_trees', {}).get('groups', []):
        a = np.frombuffer((ROOT / g['file']).read_bytes(), '<f4').reshape(-1, 11); trees += [tuple(r[:2]) for r in a]
    T = np.asarray(trees, float).reshape(-1, 2)
    cand = [it for it in sf['items'] if it['kind'] in ('tactile', 'utility_lid', 'drain_grate', 'bin', 'hydrant', 'sign_post')]
    lines = [shapely.LineString([q[:2] for q in r['points']]) for r in scene['roads'] if len(r['points']) > 1 and
             (r.get('tags') or {}).get('highway') in ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street')]
    rtree = shapely.STRtree(lines)
    best = None
    for k, it in enumerate(cand[::3]):
        base = np.asarray(it['xy'], float)
        ri = rtree.query_nearest(shapely.Point(*base), max_distance=15., all_matches=False)
        if not len(ri):
            continue
        ln = lines[int(ri[0])]; s0 = ln.project(shapely.Point(*base))
        q0 = np.asarray(ln.interpolate(max(0, s0 - 2)).coords[0]); q1 = np.asarray(ln.interpolate(min(ln.length, s0 + 2)).coords[0])
        t = (q1 - q0) / max(np.hypot(*(q1 - q0)), 1e-9); base_ang = math.atan2(t[1], t[0])
        for ang in [base_ang + o + f for o in (0., math.pi) for f in (-.2, -.1, 0., .1, .2)]:   # along the street, +-11 deg
            d = np.array([math.cos(ang), math.sin(ang)])
            cam = base
            if (len(P) and np.min(np.hypot(*(P - cam).T)) < 1.6) or (len(T) and np.min(np.hypot(*(T - cam).T)) < 2.5):
                continue
            if m.in_building(cam[None], 0.)[0] >= 0 or m.on_asphalt(cam[None], .3)[0]:
                continue
            v = P - cam; dist = np.hypot(*v.T); cosang = (v @ d) / np.maximum(dist, 1e-6)
            if ((dist < 4.5) & (cosang > .6)).any():          # nothing tall right in front of the lens
                continue
            vis = (dist > 4) & (dist < 45) & (cosang > math.cos(math.radians(35)))
            ray = [cam + d * s for s in np.linspace(1, 12, 12)]
            blocked = (m.in_building(np.asarray(ray), 0.) >= 0).sum()
            road = m.on_asphalt(np.asarray([cam + d * s for s in (8., 16., 24.)]), 0.).sum()
            score = float(W[vis].sum()) - 6. * blocked + 2. * road
            if best is None or score > best[0]:
                best = (score, cam.copy(), d.copy(), int(vis.sum()), it)
    score, cam, d, n, it = best
    zz = float(it['z']) if it['sup'] in (1, 2) else float(m.rendered(cam[None])[0])
    camera = [round(float(cam[0]), 3), round(float(cam[1]), 3), round(zz + 1.7, 3)]
    look = [round(float(cam[0] + d[0] * 30), 3), round(float(cam[1] + d[1] * 30), 3), round(zz + 1.2, 3)]
    base = scene['name']
    return dict(scene=Path(path).stem, latitude=scene['origin']['latitude'], longitude=scene['origin']['longitude'],
                utc=UTC.get(base, '2026-06-21T17:30:00Z'), views=dict(near=dict(camera=camera, look_at=look, focus_m=20.0, score=round(score, 2),
                                                                                  items_in_view=n)))


def compose(before, after, views):
    from PIL import Image, ImageDraw, ImageFont
    cases = json.loads(Path(views).read_text())['cases']
    out = ROOT / 'reports/screenshots/progress'
    rows = []
    try:
        font = ImageFont.truetype('arial.ttf', 22)
    except OSError:
        font = ImageFont.load_default()

    def frame(label, scene):
        rep = json.loads((ROOT / 'reports/benchmark' / f'{label}.json').read_text())
        r = next((x for x in rep['results'] if x['scene'] == scene), None)
        p = Path(r['image']) if r and r.get('image') else None
        return Image.open(p).convert('RGB') if p and p.exists() else None
    for c in cases:
        a, b = frame(before, c['scene']), frame(after, c['scene'])
        if a is None or b is None:
            continue
        w, h = b.size
        pair = Image.new('RGB', (2 * w + 8, h), (20, 20, 20)); pair.paste(a, (0, 0)); pair.paste(b, (w + 8, 0))
        d = ImageDraw.Draw(pair)
        for x, t in ((0, f'{c["scene"]}  before'), (w + 8, f'{c["scene"]}  street furniture v1')):
            d.rectangle([x, 0, x + 12 * len(t) + 16, 32], fill=(0, 0, 0)); d.text((x + 8, 4), t, fill=(255, 255, 255), font=font)
        name = c['scene'].split('_classes')[0].replace('ecology_', '').replace('newloc_', '')
        pair.save(out / f'street_{name}.png'); rows.append(pair); print(out / f'street_{name}.png')
        b.save(out / f'street_{name}_after.png')
    if rows:
        s = .5; W = int(rows[0].width * s); H = int(rows[0].height * s)
        sheet = Image.new('RGB', (W, len(rows) * (H + 6)), (20, 20, 20))
        for i, r in enumerate(rows):
            sheet.paste(r.resize((W, H), Image.LANCZOS), (0, i * (H + 6)))
        sheet.save(out / 'street_furniture_v1.png'); print(out / 'street_furniture_v1.png')


def render(label, views, only=None, exposure=.005):
    """One near view per case (run_dataset_export.py, the benchmark settings), with one metering pass; frames are kept
    even when the run reports renderer resource warnings (e.g. pre-existing VSM queue overflow at eye level)."""
    import subprocess
    from PIL import Image
    cases = json.loads(Path(views).read_text())['cases']
    out = dict(label=label, views=str(views), env_street_furniture=os.environ.get('TT_STREET_FURNITURE', '1'), results=[])
    for c in cases:
        if only and c['scene'] not in only:
            continue
        v = c['views']['near']; ev = exposure
        for attempt in range(2):
            rep = ROOT / 'reports/benchmark' / f'{label}_{c["scene"]}_near.json'
            cmd = [str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'tools/run_dataset_export.py'), '--scene', c['scene'], '--runtime',
                   '--expect-terrain-mode', 'runtime', '--tree-root-audit', '--duration', '.125', '--fps', '24', '--samples', '8', '--width', '1280', '--height', '720',
                   '--count', '0', '--exposure', str(ev), '--iso', '50', '--aperture', '8', '--utc', c['utc'], '--static-water', '--cloud-preset', 'cirrus',
                   '--cloud-quality', 'balanced', '--focal-length', '24', '--focus-distance', str(v['focus_m']), '--camera-position', *map(str, v['camera']),
                   '--camera-look-at', *map(str, v['look_at']), '--stable-render-sampling', '--timeout', '1500', '--report', str(rep)]
            rep.unlink(missing_ok=True)
            code = subprocess.run(cmd, cwd=ROOT).returncode
            try:
                d = json.loads(rep.read_text()); run = d['runs'][0]
            except Exception:  # noqa: BLE001
                run = None; d = {}
            img = Path(run) / 'images/rgb/000000.png' if run else None
            res = dict(scene=c['scene'], exit_code=code, run=run, exposure_s=ev, image=str(img) if img and img.exists() else None,
                       render_resource_warnings=d.get('render_resource_warnings'))
            if not res['image']:
                continue
            a = np.asarray(Image.open(img).convert('L'), float) / 255; med = float(np.median(a[72:-72, 128:-128])); res['median'] = med
            if .25 <= med <= .62 or attempt == 1:
                break
            ev = round(ev * 2 ** max(-3., min(3., 1.6 * math.log2(.42 / max(med, .02)))), 6)
        out['results'].append(res); print(json.dumps(res), flush=True)
        (ROOT / 'reports/benchmark' / f'{label}.json').write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p3 = sub.add_parser('render'); p3.add_argument('label'); p3.add_argument('--views', default='reports/benchmark/street_views_v1.json')
    p3.add_argument('--only', nargs='*'); p3.add_argument('--exposure', type=float, default=.005)
    p1 = sub.add_parser('plan'); p1.add_argument('scenes', nargs='+'); p1.add_argument('--out', default='reports/benchmark/street_views_v1.json')
    p2 = sub.add_parser('compose'); p2.add_argument('before'); p2.add_argument('after'); p2.add_argument('--views', default='reports/benchmark/street_views_v1.json')
    a = ap.parse_args()
    if a.cmd == 'plan':
        cases = [plan_scene(s) for s in a.scenes]
        (ROOT / a.out).write_text(json.dumps(dict(version='street_v1', tool='tools/street_views_v1.py', cases=cases), indent=1))
        print(json.dumps(cases, indent=1))
    elif a.cmd == 'render':
        render(a.label, ROOT / a.views, a.only, a.exposure)
    else:
        compose(a.before, a.after, a.views)


if __name__ == '__main__':
    main()
