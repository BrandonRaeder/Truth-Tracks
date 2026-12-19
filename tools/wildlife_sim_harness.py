"""MIT. Offline wildlife check: build tests/wildlife_sim.cpp (MSVC) against the native TruthWildlifeSim, run it on a prepared
wildlife file with the asset manifest's dimensions / clip rates (nominal defaults before the assets are imported), optionally with
crowd pedestrians (crowd harness tracks) and the scene's replayed lane-traffic vehicles as threats, write wildlife_tracks.csv like a
dataset run, check replay determinism, and audit the tracks (tools/audit_wildlife_tracks.py). No Unreal, no render.

Usage: .venv/Scripts/python.exe tools/wildlife_sim_harness.py <scene> [--seed 7] [--duration 30] [--utc ISO] [--crowd-tracks CSV] [--no-vehicles]
Output: Saved/WildlifeHarness/<scene>_<seed>/wildlife_tracks.csv, dump.txt, harness.json, audit.json
The species parameter mapping (species_rows) mirrors ATruthSimulation::LoadWildlife (Source/TruthTracks/TruthWildlife.cpp).
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
PY = str(ROOT / '.venv/Scripts/python.exe')
VCVARS = r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
BUILD = ROOT / 'Saved/WildlifeHarness/build'
BEHAVIOUR = {'ground_flock_bird': 0, 'coastal_bird': 1, 'soaring_bird': 2, 'water_bird': 3, 'wading_bird': 4, 'herd': 5, 'free_dog': 6, 'solitary_small': 7,
             'aerial_hawker': 8, 'formation_bird': 9, 'murmuration': 10}
FLEE = {'none': 0, 'run': 1, 'fly': 2, 'swim': 3}
HABITATS = ['none', 'building', 'carriageway', 'paved', 'urban_green', 'pasture', 'grassland', 'cropland', 'shrub', 'forest',
            'wetland', 'bare', 'beach', 'snow', 'water_shallow', 'water_deep', 'sea']
ASSETS = ROOT / 'data/assets/wildlife_v1/wildlife_assets_v1.json'
BAKE = ROOT / 'Saved/AssetStaging/wildlife_v1/bake_manifest.json'
# Nominal body dimensions / clip rates used only before the asset manifest exists (length, width, wingspan m; flap, graze, stand, swim Hz;
# clips present). The runtime always uses the imported asset manifest.
DEFAULTS = {
    'pigeon': (.32, .12, .65, 7., 1., .2, 0., 'walk peck stand flap glide'), 'sparrow': (.15, .06, .25, 14., 1.5, .3, 0., 'hop peck stand flap glide'),
    'gull': (.6, .18, 1.4, 3., .8, .2, .6, 'walk stand flap glide swim'), 'crow': (.5, .14, .95, 4., 1., .2, 0., 'walk peck stand flap glide'),
    'raptor': (.55, .2, 1.25, 2.5, .5, .2, 0., 'stand flap glide'), 'duck': (.58, .25, .9, 6., .8, .2, .7, 'swim dabble walk stand flap'),
    'heron': (.95, .2, 1.75, 2.2, .6, .1, 0., 'walk stand strike flap glide'), 'dog': (.9, .26, 0., 0., .8, .4, 0., 'walk trot run sniff sit stand'),
    'cat': (.45, .14, 0., 0., .5, .3, 0., 'walk trot sit stand'), 'cattle': (2.4, .7, 0., 0., .5, .25, 0., 'walk trot graze stand lie'),
    'cattle_zebu': (2.3, .65, 0., 0., .5, .25, 0., 'walk trot graze stand lie'), 'sheep': (1.2, .5, 0., 0., .7, .3, 0., 'walk run graze stand'),
    'goat': (1.1, .4, 0., 0., .7, .3, 0., 'walk run graze stand'), 'horse': (2.4, .65, 0., 0., .5, .25, 0., 'walk trot gallop graze stand'),
    'camel': (3.0, .8, 0., 0., .4, .2, 0., 'walk run graze stand kneel'), 'water_buffalo': (2.6, .9, 0., 0., .5, .2, 0., 'walk graze stand lie'),
    'deer': (1.8, .45, 0., 0., .6, .3, 0., 'walk trot run graze stand'), 'reindeer': (1.8, .55, 0., 0., .6, .3, 0., 'walk trot run graze stand'),
    'antelope': (1.4, .4, 0., 0., .6, .3, 0., 'walk run graze stand'), 'zebra': (2.3, .6, 0., 0., .5, .25, 0., 'walk trot gallop graze stand'),
    'giraffe': (3.5, .9, 0., 0., .3, .2, 0., 'walk run browse graze stand'), 'elephant': (5.0, 1.6, 0., 0., .3, .2, 0., 'walk stand feed'),
    'wildebeest': (2.2, .6, 0., 0., .5, .25, 0., 'walk trot run graze stand'), 'kangaroo': (1.3, .45, 0., 0., .6, .3, 0., 'hop crawl graze stand'), 'monkey': (.55, .25, 0., 0., .5, .3, 0., 'walk run sit stand'),
}
GRAZE_CLIPS = ('graze', 'peck', 'sniff', 'dabble', 'feed', 'strike', 'browse')


def load_models():
    """Model records: imported asset manifest > bake manifest > nominal defaults."""
    models, src = {}, []
    for p in (BAKE, ASSETS):   # imported manifest wins; models baked but not imported yet come from the bake manifest
        if p.is_file():
            models.update(json.loads(p.read_text())['models']); src.append(p.relative_to(ROOT).as_posix())
    return models, ' + '.join(src) or 'nominal defaults'


def model_record(models, entry):
    for key in (entry.get('model'), entry.get('fallback_model')):
        if key and key in models:
            return key, models[key]
    key = entry.get('model') if entry.get('model') in DEFAULTS else entry.get('fallback_model')
    if key not in DEFAULTS:
        return None, None
    L, W, WS, flap, graze, stand, swim, clips = DEFAULTS[key]
    cl = {c: dict(count=8, rate_hz={'flap': flap, 'swim': swim, 'stand': stand}.get(c, graze)) for c in clips.split()}
    return key, dict(dims_m=dict(length=L, width=W, wingspan=WS), clips=cl, base_color=dict(variants=[]), nominal=True)


def species_rows(doc, models):
    """FSpecies rows (see tests/wildlife_sim.cpp SPECIES) + group rows; skips leash dogs (runtime-only) and species without a model."""
    rows, index, skipped = [], {}, {}
    for key, e in doc['species'].items():
        if e['behaviour'] == 'leash_dog':
            continue
        mkey, m = model_record(models, e)
        if m is None:
            skipped[key] = 'no model'; continue
        sp, fl, fh, hd = e.get('speeds_mps', {}), e.get('flee', {}), e.get('flight', {}), e.get('herd', {})
        clips = m.get('clips', {}); dims = m.get('dims_m', {})
        bird = e['label_class'] == 'bird'
        walk = sp.get('walk', .5 if bird else 1.0); trot = sp.get('trot', walk * 2.2); run = sp.get('run', trot * 1.8)
        L = float(dims.get('length', 1)); W = float(dims.get('width', L * .3)); WS = float(dims.get('wingspan') or 0)
        radius = (L * .32) if bird else max(W * .5, L * .2)
        rate = lambda names, d: next((float(clips[c].get('rate_hz') or d) for c in names if c in clips and clips[c].get('rate_hz')), d)
        stand_hz = float(clips['stand'].get('rate_hz') or .2) if 'stand' in clips and clips['stand'].get('count', 1) > 1 else .2
        alt = fh.get('alt_m', [5, 30]); fs = fh.get('flight_s', [10, 40]); tr = fh.get('thermal_radius_m', [25, 50])
        sl, gs, ms = hd.get('spacing_m', [2, 6]), hd.get('graze_s', [30, 120]), hd.get('move_s', [6, 25])
        names = (m.get('base_color') or {}).get('variants') or []
        vw = [float(e['variants'].get(n, 0)) for n in names] if names else [1.]
        if sum(vw) <= 0:
            vw = [1.] * len(vw)
        vs = [float(e.get('variant_scale', {}).get(n, 1)) for n in names] if names else [1.]
        pref = [float(e.get('habitat', {}).get(h, 0)) for h in HABITATS]
        row = [key, e['label_class'], BEHAVIOUR[e['behaviour']], int(bird), walk, trot, run, sp.get('fly', 10.), sp.get('glide', 0.), sp.get('swim', .4),
               fl.get('person_m', 5), fl.get('vehicle_m', 8), FLEE.get(fl.get('mode', 'run'), 1), alt[0], alt[1], fs[0], fs[1], fh.get('spontaneous_per_min', .05),
               fh.get('soar_fraction', 0), tr[0], tr[1], int(bool(fh.get('always_airborne'))), sl[0], sl[1], gs[0], gs[1], ms[0], ms[1], hd.get('lie_fraction', 0),
               L, radius, WS, float(fh.get('wingbeat_hz', rate(['flap'], 5.))), rate(GRAZE_CLIPS, .5), stand_hz, rate(['swim'], .6),
               int('trot' in clips), int(bool({'lie', 'kneel'} & set(clips))), int('sit' in clips), int('swim' in clips), e['scale'][0], e['scale'][1], len(vw)]
        row += [x for pair in zip(vw, vs) for x in pair] + pref
        flight2 = [int(bool(fh.get('transit'))), int(bool(fh.get('circle_blocks'))), float(fh.get('turn_g', 1.5))]
        index[key] = len(rows); rows.append(dict(key=key, model=mkey, row=row, flight2=flight2, spots=e.get('spots') or [], thermals=e.get('thermals') or [],
                                                 dims=dict(length=L, width=W, wingspan=WS), radius=radius, speeds=dict(walk=walk, trot=trot, run=run, fly=sp.get('fly', 10.), swim=sp.get('swim', .4))))
    return rows, index, skipped


def activity_factor(kind, hour, sun_el, doy, region, climate):
    """Mirror of ATruthSimulation::WildlifeActivity (TruthWildlife.cpp)."""
    day = min(1., max(0., (sun_el + 2.) / 10.))   # 0 below -2 deg, 1 above 8 deg
    if kind in ('diurnal', 'diurnal_wild'):
        f = .08 + .92 * day
    elif kind == 'diurnal_thermal':   # soaring needs thermals: late morning .. afternoon
        f = .05 + .95 * day * min(1., max(0., (sun_el - 15.) / 15.))
    elif kind == 'crepuscular':
        twi = math.exp(-((sun_el - 2.) / 9.) ** 2)
        f = .25 + .1 * day + .65 * twi
    elif kind == 'dusk_roost':   # wildlife v2: murmurations around sunset
        f = math.exp(-((sun_el - 1.5) / 4.5) ** 2)
    elif kind == 'cathemeral':
        f = .5 + .2 * day
    elif kind == 'livestock':
        f = 1.
        if climate and climate.get('coldest_month_c', 10) < -3:
            north = region.get('latitude', 0) >= 0
            winter = (doy < 60 or doy > 335) if north else (152 < doy < 244)
            if winter:
                f = .15
    else:
        f = 1.
    return f


def seasonal(season, doy, region, climate):
    """Mirror of WildSeason (TruthWildlife.cpp)."""
    north = region.get('latitude', 0) >= 0; tropical = str((climate or {}).get('koppen_code') or '').startswith('A')
    if season == 'summer_visitor' and not tropical:
        return 0. if ((doy < 60 or doy > 305) if north else (121 < doy < 244)) else 1.
    if season == 'winter_flocks' and not tropical:
        return 1. if ((doy < 91 or doy > 273) if north else (90 < doy < 274)) else .15
    if season == 'absent_frozen' and climate and climate.get('coldest_month_c', 10) < -3:
        north = region.get('latitude', 0) >= 0
        if (doy < 60 or doy > 335) if north else (152 < doy < 244):
            return 0.
    return 1.


def solar(lat, lon, utc):
    doy = utc.timetuple().tm_yday; hour = (utc.hour + utc.minute / 60 + lon / 15 + 48) % 24
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365); ha = math.radians(15 * (hour - 12)); la = math.radians(lat)
    el = math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))
    return hour, el, doy


def active_groups(doc, rows_index, utc):
    reg = doc['region']; hour, el, doy = solar(reg['latitude'], reg['longitude'], utc)
    out = []
    for g in doc['groups']:
        e = doc['species'][g['species']]
        if g['species'] not in rows_index:
            continue
        f = activity_factor(e.get('activity', 'diurnal'), hour, el, doy, reg, doc.get('climate')) * seasonal(e.get('season'), doy, reg, doc.get('climate'))
        if g['activity_rank'] < f:
            out.append(g)
    return out, dict(local_solar_hour=round(hour, 3), sun_elevation_deg=round(el, 2), day_of_year=doy)


def build():
    BUILD.mkdir(parents=True, exist_ok=True); exe = BUILD / 'wildlife_sim.exe'
    srcs = [ROOT / 'tests/wildlife_sim.cpp', ROOT / 'Source/TruthTracks/TruthWildlifeSim.cpp', ROOT / 'Source/TruthTracks/TruthWildlifeFlight.cpp', ROOT / 'Source/TruthTracks/TruthWildlifeSim.h',
            ROOT / 'tests/crowd_core/CoreMinimal.h']
    if exe.is_file() and exe.stat().st_mtime > max(s.stat().st_mtime for s in srcs):
        return exe
    inc = ROOT / 'tests/crowd_core'
    cmd = (f'call "{VCVARS}" >nul && cl /nologo /O2 /EHsc /std:c++17 /fp:precise /we4456 /we4457 /we4458 /we4459 /we4244 /we4305 /I "{inc}" '
           f'"{ROOT / "tests/wildlife_sim.cpp"}" "{ROOT / "Source/TruthTracks/TruthWildlifeSim.cpp"}" "{ROOT / "Source/TruthTracks/TruthWildlifeFlight.cpp"}" /Fo"{BUILD}\\\\" /Fe"{exe}"')
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-8000:], r.stderr[-2000:]); raise SystemExit('build failed')
    return exe


def vehicle_timeline(scene, times):
    """Replayed lane-traffic vehicles (TTL1: exact path + 10 Hz distance schedule; negative distance = not in the scene)."""
    from scene_qa_v1 import read_ttl1
    key = scene.get('lane_traffic_v1') or {}
    if not key.get('file') or not (ROOT / key['file']).is_file():
        return {}
    trips = read_ttl1(key['file']); dt = 0.1; out = {t: [] for t in times}
    for P, SV in trips:
        seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
        for t in times:
            k = t / dt; i = int(min(max(math.floor(k), 0), len(SV) - 2)); u = k - i
            s = SV[i, 0] * (1 - u) + SV[i + 1, 0] * u if SV[i, 0] >= 0 and SV[i + 1, 0] >= 0 else -1
            if s < 0:
                continue
            v = SV[i, 1] * (1 - u) + SV[i + 1, 1] * u
            j = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(seg) - 1)); w = (s - cum[j]) / max(seg[j], 1e-9)
            p = P[j, :2] + (P[j + 1, :2] - P[j, :2]) * w; d = (P[j + 1, :2] - P[j, :2]) / max(seg[j], 1e-9)
            out[t].append((p[0], p[1], d[0] * v, d[1] * v, 1.6, 1))
    return out


def crowd_timeline(path, times):
    import csv
    by = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            by.setdefault(round(float(r['time_s']), 4), []).append((float(r['east_m']), float(r['north_m']), float(r['velocity_east_mps']), float(r['velocity_north_mps']), .3, 0))
    ks = np.array(sorted(by)); out = {}
    for t in times:
        if not len(ks):
            break
        k = ks[np.argmin(np.abs(ks - t))]
        if abs(k - t) < .05:
            out[t] = by[k]
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--seed', type=int, default=7); p.add_argument('--duration', type=float, default=30)
    p.add_argument('--fps', type=float, default=30); p.add_argument('--utc', default='2026-06-21T16:00:00Z'); p.add_argument('--crowd-tracks')
    p.add_argument('--no-vehicles', action='store_true'); p.add_argument('--no-audit', action='store_true'); p.add_argument('--all-groups', action='store_true')
    p.add_argument('--out'); p.add_argument('--wildlife', help='wildlife file (default data/wildlife/<scene>_wildlife_v1.json; e.g. a per-clip view-focus file)')
    a = p.parse_args()
    wl_path = Path(a.wildlife) if a.wildlife else ROOT / 'data/wildlife' / f'{a.scene}_wildlife_v1.json'
    doc = json.loads(wl_path.read_text())
    models, model_source = load_models()
    rows, index, skipped = species_rows(doc, models)
    utc = datetime.datetime.fromisoformat(a.utc.replace('Z', '+00:00'))
    groups, sun = active_groups(doc, index, utc)
    if a.all_groups:
        groups = [g for g in doc['groups'] if g['species'] in index]
    out = Path(a.out) if a.out else ROOT / 'Saved/WildlifeHarness' / f'{a.scene}_{a.seed}'; out.mkdir(parents=True, exist_ok=True)
    gr = doc['grid']
    L = [f'CONFIG {a.seed} 0.05 20 {a.duration} {a.fps}', f"SUN {sun['sun_elevation_deg']}", f"GRID {gr['x0']} {gr['y0']} {gr['cell_m']} {gr['width']} {gr['height']} {ROOT / gr['file']}"]
    for r in rows:
        L.append('SPECIES ' + ' '.join(str(x) for x in r['row']))
        L.append('FLIGHT2 ' + ' '.join(str(x) for x in r['flight2']))   # v2: transit, circle_blocks, turn_g
    for r in rows:
        k = index[r['key']]
        if r['spots']:
            L.append(f"SPOTS {k} {len(r['spots'])}"); L += [' '.join(map(str, (list(s) + [0])[:5])) for s in r['spots']]   # x y z kind dir
        if r['thermals']:
            L.append(f"THERMALS {k} {len(r['thermals'])}"); L += [' '.join(map(str, s)) for s in r['thermals']]
    L.append(f'GROUPS {len(groups)}')
    L += [f"{g['id']} {index[g['species']]} {g['home'][0]} {g['home'][1]} {g['patch_area_m2']} {g['size']}" for g in groups]
    times = [round(k * .05, 4) for k in range(int(a.duration / .05) + 2)]
    scene = None
    threat = {t: [] for t in times}
    if not a.no_vehicles:
        scene = json.loads((ROOT / doc['scene']['file']).read_text(encoding='utf-8'))
        for t, v in vehicle_timeline(scene, times).items(): threat[t] += v
    if a.crowd_tracks:
        for t, v in crowd_timeline(a.crowd_tracks, times).items(): threat[t] += v
    n_threat = sum(len(v) for v in threat.values())
    if n_threat:
        L.append(f'THREATS {len(times)}')
        for t in times:
            L.append(f'{t} {len(threat[t])}'); L += [' '.join(f'{x:.3f}' for x in r[:5]) + f' {r[5]}' for r in threat[t]]
    (out / 'dump.txt').write_text('\n'.join(L) + '\n')
    exe = build()
    r = subprocess.run([str(exe), str(out / 'dump.txt'), str(out)], capture_output=True, text=True)
    if r.returncode not in (0, 1) or not r.stdout.strip():
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('wildlife_sim failed')
    res = json.loads(r.stdout.strip().splitlines()[-1])
    if not a.no_audit and (out / 'flight_samples.csv').is_file():   # wildlife v2 flight audit (speeds, heights, wingbeat, spacing, V)
        fa = subprocess.run([PY, str(ROOT / 'tools/audit_bird_flight_v2.py'), str(out), '--wildlife', str(wl_path)], capture_output=True, text=True)
        res['flight_audit'] = json.loads((out / 'audit_flight.json').read_text()) if (out / 'audit_flight.json').is_file() else dict(error=fa.stderr[-2000:])
    res.update(scene=a.scene, seed=a.seed, utc=a.utc, sun=sun, duration_s=a.duration, model_source=model_source, skipped_species=skipped,
               groups_active=len(groups), groups_prepared=len(doc['groups']), threats=dict(samples=n_threat))
    (out / 'species.json').write_text(json.dumps({r['key']: dict(model=r['model'], dims=r['dims'], radius=r['radius'], speeds=r['speeds']) for r in rows}, indent=1))
    if not a.no_audit:
        au = subprocess.run([PY, str(ROOT / 'tools/audit_wildlife_tracks.py'), str(out / 'wildlife_tracks.csv'), '--wildlife', str(wl_path),
                             '--species', str(out / 'species.json'), '--out', str(out / 'audit.json')], capture_output=True, text=True)
        if au.returncode not in (0, 1):
            print(au.stdout[-3000:], au.stderr[-3000:])
        res['audit'] = json.loads((out / 'audit.json').read_text()) if (out / 'audit.json').is_file() else None
    (out / 'harness.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))
    ok = res['replay_mismatched'] == 0 and (a.no_audit or (res['audit'] or {}).get('passed'))
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
