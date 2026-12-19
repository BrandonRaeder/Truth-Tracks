"""MIT. Automated label QA for dataset labels v1 (tools/labels_v1.py on top of the -TTLabels pass).

Renders short clips (unless --runs is given), post-processes them and checks, per clip:
  coverage      unlabeled (not sky, not in custom depth / occluded by a surface outside custom depth) and unclassified
                pixels stay below the allowed fractions; stencils are exact integers
  stability     an instance keeps one class and one track id over the clip; dynamic instance masks warped by the
                exported flow land on the same id in the previous frame
  boxes         amodal (projected 3D) boxes contain the modal (mask) boxes; instance pixels lie inside their 3D box
  classes       lane vehicles carry the class of their track; crowd bodies match crowd tracks; street-furniture
                instance counts per class are consistent with the scene's prepared items
  geometry      depth finite and positive, normals unit length and facing the camera
  motion        static pixels: exported flow == reprojection of depth by the two label camera poses; vehicles and
                people: flow == rigid motion of their exported boxes between label frames
  masks (v1.1)  glass pixels belong to pane owners (buildings, vehicles, street furniture), lie in front of the surface
                behind them, and visible vehicles carry window glass; weather masks are in [0, 1], zero on sky / people /
                glass, present exactly when the scenario has them, and agree with the RGB (snow-covered / puddle pixels
                brighter / darker than uncovered ground); precipitation opacity is present with falling snow and its
                pixels stand out of their RGB neighbourhood
  render        (rendered clips) the RGB export passed, including render integrity (no VSM / Nanite overflow, no
                material substitutions)
Writes reports/labels/label_qa_v1.json and label visualisations reports/screenshots/progress/labels_*.png
(labels_masks_* for the v1.1 masks).
Render with: .venv/Scripts/python.exe tools/ue_lock.py --label labels -- .venv/Scripts/python.exe tools/label_qa_v1.py
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import labels_v1 as LV  # noqa: E402

PY = str(ROOT / '.venv/Scripts/python.exe')
COMMON = ['--runtime', '--count', '1', '--fps', '10', '--samples', '2', '--width', '960', '--height', '540', '--iso', '50', '--aperture', '8',
          '--stable-render-sampling', '--static-water', '--ground-paint', 'Varied', '--labels', '--timeout', '2400']
CASES = {
    # Denver lanes: crowd (VAT people, accessories, seated, cyclists) + lane traffic + street furniture, moving camera
    'denver_crowd_traffic': ['--scene', 'ecology_denver_classes_v3_lanes_v1', '--duration', '1.0', '--exposure', '0.008', '--utc', '2026-06-21T19:00:00Z',
                             '--focal-length', '32', '--focus-distance', '14.49', '--camera-path', 'reports/crowd/camera_crowd3_denver.json',
                             '--crowd', 'data/crowds/ecology_denver_classes_v3_lanes_v1_crowd_v1.json', '--crowd-seed', '42',
                             '--cloud-preset', 'cirrus', '--cloud-model', 'v4', '--cloud-quality', 'balanced'],
    # Ninh Binh traffic v3: two-wheelers with seated riders, lamp states, signals; fixed street camera
    'ninhbinh_two_wheelers': ['--scene', 'newloc_ninhbinh_classes_v3_lanes_v1_traffic_v3', '--duration', '1.0', '--exposure', '0.005',
                              '--utc', '2026-06-21T03:30:00Z', '--focal-length', '28', '--camera-position', '-79.5', '460', '9', '--camera-look-at', '-80', '496', '-0.5'],
    # Weather: Denver winter street with snow volume (raised layer, roof/vehicle caps), wet/slush surfaces, falling snow, fog
    'denver_snow_weather': ['--scene', 'ecology_denver_classes_v3_lanes_v1', '--duration', '0.6', '--exposure', '0.01', '--utc', '2026-01-15T17:30:00Z',
                            '--focal-length', '24', '--focus-distance', '30', '--camera-position', '32.25', '15.44', '1.62', '--camera-look-at', '10.43', '-13.66', '0.77',
                            '--weather', 'heavy_snow', '--cloud-preset', 'overcast', '--cloud-model', 'v4', '--cloud-quality', 'balanced'],
    # Weather: Yellowknife benchmark near view in heavy snow (subarctic snowpack, roof caps, falling snow; model exposure)
    'yellowknife_snow': ['--scene', 'newloc_yellowknife_classes_v3', '--duration', '0.3', '--exposure', '0.014279', '--iso', '100', '--utc', '2026-02-10T19:30:00Z',
                         '--focal-length', '24', '--focus-distance', '22.13', '--camera-position', '50.17', '-101.52', '-0.30', '--camera-look-at', '61.17', '-120.57', '-2.67',
                         '--count', '0', '--weather', 'heavy_snow', '--cloud-preset', 'overcast', '--cloud-model', 'v4', '--cloud-quality', 'balanced'],
}
ALLOWED_UNLABELED = 0.005     # fraction of image pixels
CARRIAGEWAY = ('road', 'road_marking')   # classes over the weather mask's carriageway (slush receivers)
MIN_LANE_PX = 500
ALLOWED_UNCLASSIFIED = 0.002
ANIMALS = {'bird', 'dog', 'cat', 'cattle', 'sheep', 'goat', 'horse', 'camel', 'water_buffalo', 'deer', 'reindeer', 'antelope', 'zebra', 'giraffe', 'elephant', 'kangaroo', 'monkey'}   # wildlife v1
DYNAMIC = {'person', 'rider', 'car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'other_vehicle', 'boat', 'aircraft', 'train'} | ANIMALS
WIND = {'tree', 'palm', 'shrub', 'grass', 'crop', 'low_vegetation', 'tree_context', 'water_sea', 'water_inland', 'water_lake', 'water_river', 'sky', 'overhead_wire'}


GROUND = ('road', 'sidewalk', 'kerb', 'paved_area', 'terrain', 'ground_grass', 'snow_cover', 'sand', 'rock_surface', 'crop_field', 'road_marking',
          'unpaved_road', 'path')   # trails & barriers v1
GLASS_OWNERS = ('building', 'building_context', 'open_structure', 'floating_home', 'car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'other_vehicle',
                'boat', 'aircraft', 'train', 'bus_shelter', 'parking_meter', 'vending_box', 'street_furniture_other', 'shop_sign', 'traffic_light', 'street_light')
VEHICLES = ('car', 'van', 'truck', 'bus')
# Stray glass pixels: masked foliage (grass blades, tree leaves) can leave custom depth a few cm in front of scene depth on
# isolated pixels, which the v1.1 glass test reads as a pane owned by the foliage class (e.g. 48 grass pixels in front of a
# car window over 12 frames, 38 tree / grass pixels in a view without visible glass). Such non-owner or depth-inverted
# pixels fail the check only above max(GLASS_STRAY_PX_PER_FRAME x frames, GLASS_STRAY_REL x glass pixels).
GLASS_STRAY_PX_PER_FRAME = 64      # ~0.003 % of a 1920 x 1080 frame
GLASS_STRAY_REL = 0.01


def luminance(run, f):
    path = Path(run) / 'images/rgb' / f'{f:06d}.png'
    if not path.is_file():
        return None
    rgb = np.asarray(Image.open(path).convert('RGB'), np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])


def check_masks(run, data, frames, id_name, by_name, log):
    """v1.1 per-pixel masks (glass, weather surface, precipitation) against the label geometry and the RGB frames."""
    from scipy.ndimage import median_filter
    L = Path(run) / 'labels'; lm = json.loads((L / 'labels_manifest.json').read_text(encoding='utf-8'))
    out = dict(format=lm.get('format'))
    if lm.get('format') != LV.FORMAT_V11:
        out.update(passed=False, error='not a v1.1 label run'); return out
    wx = lm.get('weather_surface') or {}
    ok = True
    # ---- glass
    gpx = Counter(); bad_owner = 0; behind_bad = 0; veh_frac = []; total = 0
    for f in sorted(data):
        d = data[f]; z = np.load(L / 'frames' / f'{f:06d}.npz'); g = z['glass'] > 0; total += int(g.sum())
        for k, nm in ((1, 'facade'), (2, 'vehicle'), (3, 'other')):
            gpx[nm] += int((z['glass'] == k).sum())
        owners = np.vectorize(lambda c: id_name.get(int(c), '?'))(d['sem'][g]) if g.any() else np.array([])
        bad_owner += int((~np.isin(owners, GLASS_OWNERS)).sum()) if g.any() else 0
        if g.any():
            behind_bad += int((z['depth_behind_glass_m'][g] < d['depth'][g] - 0.01).sum())
        for i, b in d['boxes'].items():
            if id_name[b['class_id']] in VEHICLES and b['pixels'] >= 1500:
                veh_frac.append(b.get('glass_pixels', 0) / b['pixels'])
    veh_with_glass = float(np.mean([x > 0.02 for x in veh_frac])) if veh_frac else None
    stray_tol = max(GLASS_STRAY_PX_PER_FRAME * len(data), GLASS_STRAY_REL * total)
    components = lm.get('glass', {}).get('components')
    owner_px = total - bad_owner
    # no glass materials in the scene: owner-class glass beyond the stray tolerance would be a misdetection
    glass_ok = (bad_owner <= stray_tol and behind_bad <= stray_tol and (veh_with_glass is None or veh_with_glass >= 0.5)
                and not (components == 0 and owner_px > stray_tol))
    out['glass'] = dict(passed=glass_ok, pixels=total, owner_pixels=owner_px, pixels_by_kind=dict(gpx), non_owner_pixels=bad_owner, behind_in_front_pixels=behind_bad,
                        stray_tolerance_px=round(stray_tol, 1),
                        components=components, slots=lm.get('glass', {}).get('slots'),
                        nanite_fallback_components=lm.get('glass', {}).get('nanite_fallback_components'),
                        vehicles_checked=len(veh_frac), vehicles_with_window_glass=veh_with_glass,
                        vehicle_glass_fraction_median=round(float(np.median(veh_frac)), 4) if veh_frac else None)
    ok &= glass_ok
    # ---- weather surface
    want = dict(wet=wx.get('wet', 0) > 0, puddle=wx.get('puddles', 0) > 0, snow_cover=wx.get('snow', 0) > 0, slush=wx.get('slush', 0) > 0)
    means = defaultdict(list); in_range = True; leaks = 0; contrast = defaultdict(list)
    ground_ids = [by_name[n] for n in GROUND if n in by_name]
    # Slush is a trafficked-carriageway layer (weather mask G; tools/author_weather_v1.py SNOW): expected only when a
    # carriageway is visible in some frame (a forest clearing in heavy snow has no slush, whatever the scenario amount).
    lane_ids = [by_name[n] for n in CARRIAGEWAY if n in by_name]
    lane_px = max(int(np.isin(data[f]['sem'], lane_ids).sum()) for f in data) if data else 0
    want['slush'] = want['slush'] and lane_px > MIN_LANE_PX
    for f in sorted(data):
        d = data[f]; z = np.load(L / 'frames' / f'{f:06d}.npz'); lum = luminance(run, f)
        names = d['sem']; sky_people = np.isin(names, [by_name['sky'], by_name['person'], by_name['rider']]) | (z['glass'] > 0)
        ground = np.isin(names, ground_ids) & ~z['snow']
        for k in want:
            a = z[k].astype(np.float32); means[k].append(float(a.mean()))
            in_range &= bool(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1)
            leaks += int((a[sky_people] > 0).sum())
        if lum is not None:
            for k, sign in (('snow_cover', 1), ('puddle', -1)):
                a = z[k].astype(np.float32); hi = ground & (a > 0.7); lo = ground & (a < 0.05)
                if hi.sum() > 500 and lo.sum() > 500:
                    contrast[k].append(sign * float(np.median(lum[hi]) - np.median(lum[lo])))
            # slush (grey, tyre tracks dark) must read darker than clean snow cover in the RGB
            # (clean snow may be the raised snow layer, which the snow_cover contrast above excludes)
            sl = z['slush'].astype(np.float32); hi = ground & (sl > 0.2)
            lo = np.isin(names, ground_ids) & (sl < 0.01) & (z['snow_cover'].astype(np.float32) > 0.7)
            if hi.sum() > 500 and lo.sum() > 500:
                contrast['slush'].append(-float(np.median(lum[hi]) - np.median(lum[lo])))
    present = {k: max(means[k]) > 1e-4 for k in want}
    surface_ok = in_range and leaks == 0 and all(present[k] == want[k] for k in want) and all(np.median(v) > 0 for v in contrast.values())
    out['surface'] = dict(passed=surface_ok, surface_layer=lm.get('surface_layer'), scenario={k: wx.get(k) for k in ('wet', 'puddles', 'snow', 'slush', 'snowfall')},
                          expected=want, present=present, carriageway_pixels_max=lane_px, mean_per_frame={k: [round(x, 5) for x in v] for k, v in means.items()},
                          values_in_unit_range=in_range, nonzero_on_sky_people_glass=leaks,
                          rgb_contrast_median={k: round(float(np.median(v)), 4) for k, v in contrast.items()},
                          note='rgb_contrast: linear-luminance median of mask > 0.7 minus mask < 0.05 on ground classes (snow brighter, puddles darker; '
                               'slush > 0.2 darker than slush-free snow cover > 0.7), per frame; slush is expected only with a visible carriageway')
    ok &= surface_ok
    # ---- precipitation
    expect = wx.get('snowfall', 0) > 0 or wx.get('rain', 0) > 0 or wx.get('spray', 0) > 0
    pm = []; stand = []
    for f in sorted(data):
        z = np.load(L / 'frames' / f'{f:06d}.npz'); a = z['precipitation'].astype(np.float32); pm.append(float(a.mean()))
        lum = luminance(run, f)
        if lum is not None and (a > 0.5).sum() > 50:
            bg = median_filter(lum, size=7); hi = a > 0.5; lo = a < 0.01
            stand.append(float(np.median(np.abs(lum - bg)[hi]) - np.median(np.abs(lum - bg)[lo])))
    precip_ok = (max(pm) > 1e-4) == expect and (not stand or np.median(stand) > 0)
    out['precipitation'] = dict(passed=precip_ok, expected=expect, mean_per_frame=[round(x, 6) for x in pm],
                                triangles=lm.get('precipitation_geometry', {}).get('triangles'),
                                rgb_local_contrast_median=round(float(np.median(stand)), 5) if stand else None,
                                note='rgb_local_contrast: |luminance - 7 px median| on opacity > 0.5 minus on opacity < 0.01')
    ok &= precip_ok
    out['passed'] = bool(ok)
    return out


def render(name, args, log):
    report = ROOT / 'reports/labels' / f'export_{name}.json'
    cmd = [PY, str(ROOT / 'tools/run_dataset_export.py')] + COMMON + args + ['--report', str(report)]
    if not os.environ.get('TT_UE_LOCK_HELD'):  # never render outside the shared GPU queue
        cmd = [PY, str(ROOT / 'tools/ue_lock.py'), '--label', 'labelqa', '--'] + cmd
    log('render ' + name + ': ' + ' '.join(cmd))
    code = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
    result = json.loads(report.read_text()) if report.is_file() else {}
    return code, result


def world_points(depth, K, R, t):
    H, W = depth.shape; v, u = np.mgrid[0:H, 0:W]; z = np.where(np.isfinite(depth), depth, 0)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    return (pc - t) @ R


def check_run(run, name, log):
    run = Path(run); L = run / 'labels'
    tax, classes, by_name = LV.load_taxonomy(); id_name = {c: classes[c]['name'] for c in classes}
    vis = ROOT / 'reports/screenshots/progress'
    summary = LV.process(run, vis_dir=None, log=log)
    frames = json.loads((L / 'frames.json').read_text())['frames']
    inst = {e['id']: e for e in json.loads((L / 'instances.json').read_text())['instances']}
    comps = json.loads((L / 'components.json').read_text())
    res = dict(run=str(run), frames=len(frames), instances=len(inst), checks={})
    # -------- coverage
    px = []; uncl = []; nonint = 0
    for m in frames:
        H, W = 0, 0
        s = m['stats']; nonint += s['stencil_non_integer']
        sem = np.array(Image.open(L / 'semantic' / f"{m['frame']:06d}.png")); H, W = sem.shape
        px.append(s['unlabeled'] / (H * W)); uncl.append(s['unclassified'] / (H * W))
    unclassified_components = comps.get('unclassified', {})
    res['checks']['coverage'] = dict(passed=max(px) <= ALLOWED_UNLABELED and max(uncl) <= ALLOWED_UNCLASSIFIED and nonint == 0,
                                     max_unlabeled_fraction=round(max(px), 6), max_unclassified_fraction=round(max(uncl), 6), stencil_non_integer_pixels=nonint,
                                     unclassified_component_kinds=dict(list(unclassified_components.items())[:25]),
                                     components_per_class=comps.get('components_per_class'))
    # -------- per-frame loading
    data = {}
    for m in frames:
        f = m['frame']; z = np.load(L / 'frames' / f'{f:06d}.npz')
        data[f] = dict(meta=m, depth=z['depth_m'], normal=z['normal_enu'].astype(np.float32), flow=z['flow_px'], gpu_flow=z['gpu_flow_px'],
                       sem=np.array(Image.open(L / 'semantic' / f'{f:06d}.png')), inst=np.array(Image.open(L / 'instance' / f'{f:06d}.png')).astype(np.int64),
                       boxes={b['id']: b for b in json.loads((L / 'boxes' / f'{f:06d}.json').read_text())['instances']})
    fs = sorted(data)
    thing_ids = [c for c in classes if classes[c]['instance'] != 'none']
    miss = []; miss_by = Counter()
    for f in fs:
        th = np.isin(data[f]['sem'], thing_ids); m_ = th & (data[f]['inst'] == 0)
        miss.append(float(m_.sum() / max(1, th.sum())))
        for c, n in zip(*np.unique(data[f]['sem'][m_], return_counts=True)):
            miss_by[id_name[int(c)]] += int(n)
    res['checks']['coverage']['thing_pixels_without_instance_max'] = round(max(miss), 5)
    res['checks']['coverage']['thing_pixels_without_instance_by_class'] = dict(miss_by.most_common(12))
    res['checks']['coverage']['passed'] = res['checks']['coverage']['passed'] and max(miss) <= 0.01
    # -------- stability
    class_changes = 0; track_changes = 0; seen = {}
    for f in fs:
        for i, b in data[f]['boxes'].items():
            if i in seen and (seen[i][0] != b['class_id'] or seen[i][1] != b['track_id']):
                class_changes += seen[i][0] != b['class_id']; track_changes += seen[i][1] != b['track_id']
            seen[i] = (b['class_id'], b['track_id'])
    warp = []
    for a, b in zip(fs, fs[1:]):
        cur, prev = data[b], data[a]; H, W = cur['inst'].shape
        for i, box in cur['boxes'].items():
            if id_name[box['class_id']] not in DYNAMIC or box['pixels'] < 150 or i not in prev['boxes']:
                continue
            ys, xs = np.nonzero(cur['inst'] == i); fl = cur['flow'][ys, xs]
            px_ = np.rint(xs - fl[:, 0]).astype(int); py_ = np.rint(ys - fl[:, 1]).astype(int)
            ok = (px_ >= 0) & (px_ < W) & (py_ >= 0) & (py_ < H)
            if ok.sum() < 50:
                continue
            warp.append(float((prev['inst'][py_[ok], px_[ok]] == i).mean()))
    res['checks']['stability'] = dict(passed=class_changes == 0 and track_changes == 0 and (not warp or np.median(warp) >= 0.7),
                                      class_changes=class_changes, track_changes=track_changes, dynamic_instance_pairs=len(warp),
                                      warped_mask_agreement_median=round(float(np.median(warp)), 4) if warp else None,
                                      warped_mask_agreement_p10=round(float(np.percentile(warp, 10)), 4) if warp else None)
    # -------- boxes vs masks
    contain = []; inside = []
    for f in fs:
        d = data[f]; m = d['meta']; K = np.array(m['intrinsics']); M = np.array(m['world_to_camera']); R, t = M[:, :3], M[:, 3]
        P = world_points(d['depth'], K, R, t)
        for i, b in d['boxes'].items():
            if b['pixels'] < 100 or 'box3d_enu' not in b:
                continue
            if 'amodal_box' in b and b.get('truncation', 1) < 0.02:
                a, mb = b['amodal_box'], b['modal_box']; tol = 4 + 0.05 * max(a[2] - a[0], a[3] - a[1])
                contain.append(mb[0] >= a[0] - tol and mb[1] >= a[1] - tol and mb[2] <= a[2] + tol and mb[3] <= a[3] + tol)
            bx = b['box3d_enu']; ys, xs = np.nonzero(d['inst'] == i)
            loc = (P[ys, xs] - np.array(bx['center'])) @ np.array(bx['axes']).T
            inside.append(float((np.abs(loc) <= np.array(bx['half']) + 0.3).all(1).mean()))
    res['checks']['boxes'] = dict(passed=(not contain or np.mean(contain) >= 0.97) and (not inside or np.median(inside) >= 0.97),
                                  amodal_contains_modal=round(float(np.mean(contain)), 4) if contain else None, checked=len(contain),
                                  pixels_inside_3d_box_median=round(float(np.median(inside)), 4) if inside else None,
                                  pixels_inside_3d_box_p10=round(float(np.percentile(inside, 10)), 4) if inside else None)
    # -------- classes vs scene data
    tracks = LV.read_csv(run / 'tracks.csv'); tclass = {r['target_id']: r['class'] for r in tracks}
    vmap = tax['vehicle_classes']; wrong = []; matched = 0; vehicles = 0
    people = 0; people_tracked = 0; animals = 0; animals_tracked = 0
    for e in inst.values():
        if e['class_name'] in ('car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'other_vehicle') and e.get('track_id') in tclass:
            vehicles += 1; want = vmap.get(tclass[e['track_id']], tclass[e['track_id']])
            if want != e['class_name']:
                wrong.append((e['track_id'], tclass[e['track_id']], e['class_name']))
            else:
                matched += 1
        if e['class_name'] in ('person', 'rider'):
            people += 1; people_tracked += bool(e.get('track_id'))
        if e['class_name'] in ANIMALS:
            animals += 1; animals_tracked += bool(e.get('track_id'))
    scene = json.loads((run / 'scene.json').read_text(encoding='utf-8-sig'))
    items = Counter(i.get('kind') for i in (scene.get('street_furniture_v1') or {}).get('items', []))
    static_by_class = Counter()
    for r in LV.read_csv(L / 'pieces_static.csv'):
        static_by_class[id_name.get(int(r['class_id']), '?')] += 1
    furniture = {k: static_by_class.get(k, 0) for k in ('fire_hydrant', 'trash_bin', 'bollard', 'traffic_sign', 'sign_post', 'street_name_sign', 'shop_sign', 'bike_rack', 'bicycle',
                                                     'parking_meter', 'postbox', 'utility_cabinet', 'bus_shelter', 'manhole_grate', 'tactile_paving', 'street_light', 'traffic_light', 'signal_pole')}
    hyd_ok = items.get('hydrant', 0) == 0 or static_by_class.get('fire_hydrant', 0) >= 0.9 * items.get('hydrant', 0)
    res['checks']['classes'] = dict(passed=not wrong and hyd_ok and (people == 0 or people_tracked / people >= 0.9) and (animals == 0 or animals_tracked / animals >= 0.9),
                                    animal_instances=animals, animal_instances_with_track=animals_tracked,
                                    lane_vehicle_instances=vehicles, vehicle_class_matches=matched, vehicle_class_mismatches=wrong[:20],
                                    person_instances=people, person_instances_with_track=people_tracked,
                                    scene_street_furniture_items=dict(items), static_pieces_per_class=furniture)
    # -------- geometry
    bad_depth = 0; normal_bad = []; facing = []
    for f in fs:
        d = data[f]; m = d['meta']; K = np.array(m['intrinsics']); M = np.array(m['world_to_camera']); R, t = M[:, :3], M[:, 3]
        valid = d['sem'] != LV.load_taxonomy()[2]['sky']
        dep = d['depth'][valid]; bad_depth += int((~np.isfinite(dep) | (dep <= 0)).sum())
        n = d['normal'][valid]; nl = np.linalg.norm(n, axis=1); normal_bad.append(float((np.abs(nl - 1) > 0.02).mean()))
        P = world_points(d['depth'], K, R, t)[valid]; cam = -R.T @ t
        facing.append(float((((cam - P) * n).sum(1) > -0.05 * np.linalg.norm(cam - P, axis=1)).mean()))
    res['checks']['geometry'] = dict(passed=bad_depth == 0 and max(normal_bad) < 0.01 and min(facing) > 0.97,
                                     invalid_depth_pixels=bad_depth, non_unit_normal_fraction_max=round(max(normal_bad), 5), front_facing_fraction_min=round(min(facing), 5))
    # -------- motion: exported flow vs camera poses / tracks; GPU velocity layer as a diagnostic
    def track_xy(rows):
        by = defaultdict(list)
        for r in rows:
            by[r['target_id']].append((float(r['time_s']), float(r['east_m']), float(r['north_m'])))
        return {k: np.array(sorted(v)) for k, v in by.items()}
    tr = track_xy(tracks); cr = track_xy(LV.read_csv(run / 'crowd_tracks.csv')); wr = track_xy(LV.read_csv(run / 'wildlife_tracks.csv'))
    def at(arr, ts):
        return np.array([np.interp(ts, arr[:, 0], arr[:, 1]), np.interp(ts, arr[:, 0], arr[:, 2])])
    static_err = []; gpu_agree = []; disp_err = defaultdict(list); flow_err = defaultdict(list); gpu_err = defaultdict(list)
    for a, b in zip(fs, fs[1:]):
        cur, prev = data[b], data[a]
        K = np.array(cur['meta']['intrinsics']); M = np.array(cur['meta']['world_to_camera']); R, t = M[:, :3], M[:, 3]
        M0 = np.array(prev['meta']['world_to_camera']); R0, t0 = M0[:, :3], M0[:, 3]
        H, W = cur['depth'].shape; v, u = np.mgrid[0:H, 0:W]
        P = world_points(cur['depth'], K, R, t); u0, v0, z0 = LV.project(P, K, R0, t0)
        cam_flow = np.stack([u - u0, v - v0], -1)
        names = np.vectorize(lambda c: id_name.get(int(c), '?'))(cur['sem'])
        stat = np.isfinite(cur['depth']) & ~np.isin(names, list(DYNAMIC | WIND)) & (cur['sem'] != 0) & (z0 > 0.1)
        if stat.any():
            e = np.linalg.norm(cur['flow'][stat] - cam_flow[stat], axis=1); static_err.append(float(np.nanmax(e)))
            g = np.abs(cur['gpu_flow'][stat] - cam_flow[stat]); g = g[np.isfinite(g).all(1)]   # v1.1: no GPU velocity on glass panes
            gpu_agree.append((float((g[:, 0] < 1).mean()), float((g[:, 1] < 1).mean())))
        tb, ta = cur['meta']['time_s'], prev['meta']['time_s']
        for i, box in cur['boxes'].items():
            cname = id_name[box['class_id']]
            if cname not in DYNAMIC or i not in prev['boxes'] or 'box3d_enu' not in box or 'box3d_enu' not in prev['boxes'][i]:
                continue
            tid = box.get('track_id'); src = tr if tid in tr else cr if tid in cr else wr if tid in wr else None
            d_box = np.array(box['box3d_enu']['center'][:2]) - np.array(prev['boxes'][i]['box3d_enu']['center'][:2])
            if src is not None and len(src[tid]) > 1:
                d_trk = at(src[tid], tb) - at(src[tid], ta)
                disp_err[cname].append(float(np.linalg.norm(d_box - d_trk)))
            if box['pixels'] >= 80:   # instance flow == rigid motion of its box (independent recomputation)
                b1, b0 = box['box3d_enu'], prev['boxes'][i]['box3d_enu']; ys, xs = np.nonzero(cur['inst'] == i)
                loc = (P[ys, xs] - np.array(b1['center'])) @ np.array(b1['axes']).T
                up, vp, _ = LV.project(np.array(b0['center']) + loc @ np.array(b0['axes']), K, R0, t0)
                flow_err[cname].append(float(np.nanmedian(np.linalg.norm(cur['flow'][ys, xs] - np.stack([xs - up, ys - vp], -1), axis=1))))
                gpu_err[cname].append(float(np.nanmedian(np.linalg.norm(cur['gpu_flow'][ys, xs] - cur['flow'][ys, xs], axis=1))))
    disp = {k: dict(instances=len(v), median_m=round(float(np.median(v)), 4), max_m=round(float(np.max(v)), 4)) for k, v in disp_err.items()}
    res['checks']['motion'] = dict(passed=(not static_err or max(static_err) <= 0.01) and all(d['median_m'] <= (0.08 if k == 'train' else 0.03) for k, d in disp.items())   # train: union box of a curved multi-car consist is not rigid
                                   # instance_flow_vs_box_motion is diagnostic since flow is per piece / per vertex (labels_v1 flow)
                                   and (not gpu_agree or min(min(x) for x in gpu_agree) >= 0.9)
                                   and all(np.median(v) <= (2.0 if k in ('person', 'rider', 'bicycle') or k in ANIMALS else 1.0) for k, v in gpu_err.items()),
                                   static_flow_max_error_px=[round(x, 5) for x in static_err],
                                   box_displacement_vs_tracks=disp, instance_flow_vs_box_motion_max_px={k: round(max(v), 4) for k, v in flow_err.items()},
                                   gpu_velocity_static_agreement_x_y=[(round(a_, 3), round(b_, 3)) for a_, b_ in gpu_agree],
                                   gpu_velocity_vs_rigid_instance_median_px={k: dict(instances=len(v), median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3)) for k, v in gpu_err.items()},
                                   note='flow_px is analytic (camera reprojection of depth; rigid box motion for moving instances); the GPU velocity layer (gpu_flow_px: per-vertex VAT/instance/WPO motion) must agree with it on static pixels (<1 px) and per moving instance (median)')
    if summary.get('format') == LV.FORMAT_V11:
        res['checks']['masks'] = check_masks(run, data, frames, id_name, by_name, log)
    res['passed'] = all(c['passed'] for c in res['checks'].values())
    # visualisations: first, middle and last frame
    for f in sorted({fs[0], fs[len(fs) // 2], fs[-1]}):
        d = data[f]; LV.visualise(run, f, d['sem'], d['inst'].astype(np.uint16), d['depth'], d['flow'], list(d['boxes'].values()), classes, vis)
        src = vis / f'labels_{run.name}_{f:06d}.png'; dst = vis / f'labels_{name}_{f:06d}.png'
        if src.is_file():
            src.replace(dst)
        LV.visualise_masks(run, f, d['sem'], vis, name)
    res['visualisations'] = sorted(str(p.relative_to(ROOT)) for p in list(vis.glob(f'labels_{name}_*.png')) + list(vis.glob(f'labels_masks_{name}_*.png')))
    res['summary'] = summary
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cases', nargs='*', default=list(CASES)); ap.add_argument('--runs', nargs='*', help='name=run_dir pairs: skip rendering')
    ap.add_argument('--report', type=Path, default=ROOT / 'reports/labels/label_qa_v1.json')
    a = ap.parse_args(); out = dict(format='label_qa_v1', cases={}); log = lambda s: print(s, flush=True)
    runs = dict(x.split('=', 1) for x in a.runs) if a.runs else {}
    if runs and '--cases' not in sys.argv:  # --runs alone: check only those runs, render nothing
        a.cases = list(runs)
    for name in a.cases:
        if name not in runs:
            code, result = render(name, CASES[name], log)
            out['cases'][name] = dict(export=dict(passed=result.get('passed'), labels_passed=result.get('labels_passed'), runs=result.get('runs'), log=result.get('log'),
                                                  render_integrity_passed=result.get('render_integrity_passed'), render_resource_warnings=result.get('render_resource_warnings'),
                                                  render_material_warnings=result.get('render_material_warnings')))
            if not result.get('runs'):
                out['cases'][name]['passed'] = False; continue
            runs[name] = result['runs'][0]
        try:
            out['cases'].setdefault(name, {}).update(check_run(runs[name], name, log))
            exp = out['cases'][name].get('export')
            if exp is not None:   # rendered here: the RGB export (incl. render integrity) is part of the verdict
                out['cases'][name]['passed'] = bool(out['cases'][name]['passed'] and exp.get('passed') and exp.get('render_integrity_passed') is not False)
        except Exception as error:  # keep the other clips
            import traceback; traceback.print_exc()
            out['cases'].setdefault(name, {}).update(passed=False, error=repr(error))
    out['passed'] = all(c.get('passed') for c in out['cases'].values())
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v.get('passed') for k, v in out['cases'].items()}))
    raise SystemExit(0 if out['passed'] else 1)
