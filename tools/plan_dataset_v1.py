"""MIT. Dataset sampling plan v1: a deterministic manifest of N labelled clips across the prepared scene library.

    .venv/Scripts/python.exe tools/plan_dataset_v1.py --clips 24 --name pilot_v1 [--duration 3 --fps 10 --width 960 --height 540]
        [--root $TT_WORK_ROOT/Dataset/v1] [--seed 1] [--min-sites 8] [--effects-fraction .5] [--scenes substr,...]

Scenes: every data/scenes/*_classes_v3 / *_lanes_v1 / *_traffic_v3 scene that passed the last all-scenes load test
(reports/load_all_scenes_v1.json). Variants of one place (same origin within ~1 km) form a *site*; each clip picks the
variant that supports its rig (lane traffic for dashcam, crowd walk graph for pedestrian, road junctions for CCTV,
richest variant first: traffic_v3 > lanes_v1 > classes_v3).

Balancing (greedy, seeded): every clip takes the (rig, site) pair with the largest combined deficit against uniform
targets over rigs, sites, Koppen biome groups (A tropical, B arid, C temperate, D continental, E polar) and
continents/subregions (Natural Earth polygons, tools/country_lookup_v1.py); conditions then fill the time-of-day /
season / precipitation targets: the time class and month are chosen against the running counts (rig policies restrict
aerial survey rigs to dry daylight and a clear sky, as survey imagery is acquired), and the weather is the
climate/season sampler of tools/weather_conditions_v1.py (`--weather auto`), with the weather seed chosen among a few
candidates to approach the precipitation target. Exposure comes from the weather v2 physical exposure prior
(`--weather-exposure`).

Each clip gets a collision-checked camera path (tools/dataset_rigs_v1.py), a camera model and optional sensor effects,
and the exact tools/run_dataset_export.py argument list. Clip ids are content hashes (stable across re-planning with the
same inputs). Writes <root>/plans/<name>.json and <root>/plans/<name>/cameras/<clip>.json; nothing inside the repo.
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import dataset_rigs_v1 as RIGS  # noqa: E402

DEFAULT_ROOT = Path(str(WORK_ROOT / 'Dataset/v1'))
PATTERN = re.compile(r'(_classes_v3|_lanes_v1|_traffic_v3)\.json$')
VARIANT_RANK = (('_traffic_v3', 3), ('_lanes_v1', 2), ('_classes_v3', 1))
BIOMES = dict(A='tropical', B='arid', C='temperate', D='continental', E='polar')
TIME_TARGET = dict(day=.45, golden=.15, dawn=.08, blue=.12, night=.20)
PRECIP_TARGET = .25
SEASONS = ('winter', 'spring', 'summer', 'autumn')
CLIP_SCHEMA = 'truthtracks_dataset_plan_v1'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


def scene_catalog(only=None):
    """Load-tested scene variants grouped into sites."""
    passed = None
    rep = ROOT / 'reports/load_all_scenes_v1.json'
    if rep.exists():
        d = json.loads(rep.read_text(encoding='utf-8')); passed = {r['scene'] for r in d['results'] if r['passed']}
    rows = []
    for p in sorted((ROOT / 'data/scenes').glob('*.json')):
        if not PATTERN.search(p.name) or (passed is not None and p.stem not in passed):
            continue
        if only and not any(k in p.stem for k in only):
            continue
        with open(p, encoding='utf-8') as f:
            head = f.read(4096)
        m = re.search(r'"origin"\s*:\s*\{[^}]*"latitude"\s*:\s*([-\d.eE]+)[^}]*"longitude"\s*:\s*([-\d.eE]+)', head)
        if not m:
            s = json.loads(p.read_text(encoding='utf-8')); lat, lon = s['origin']['latitude'], s['origin']['longitude']
        else:
            lat, lon = float(m.group(1)), float(m.group(2))
        rank = next(r for suf, r in VARIANT_RANK if p.stem.endswith(suf))
        rows.append(dict(scene=p.stem, lat=lat, lon=lon, rank=rank))
    sites = {}
    for r in rows:
        key = next((k for k, s in sites.items() if abs(s['lat'] - r['lat']) < .01 and abs(s['lon'] - r['lon']) < .013), None)
        if key is None:
            key = r['scene']; sites[key] = dict(site=key, lat=r['lat'], lon=r['lon'], variants=[])
        sites[key]['variants'].append(r)
    for s in sites.values():
        s['variants'].sort(key=lambda r: (-r['rank'], len(r['scene']), r['scene']))
        s['site'] = min((re.sub(r'(_classes_v3.*)$', '', v['scene']) for v in s['variants']), key=lambda n: (len(n), n))
        from country_lookup_v1 import country_info
        ci = country_info(s['lat'], s['lon']) or {}
        s.update(country=ci.get('iso_a2'), continent=ci.get('continent') or 'unknown', subregion=ci.get('subregion') or 'unknown')
    return list(sites.values())


def site_climate(site, ctx):
    from sky_presets_v2 import scene_climate
    koppen, ground = scene_climate(ctx.scene)
    site['koppen'] = koppen or ''; site['biome'] = BIOMES.get((koppen or '?')[:1], 'unknown'); site['altitude_m'] = ground


class ContextCache:
    def __init__(self, size=3):
        self.size = size; self.items = {}

    def get(self, name):
        if name not in self.items:
            if len(self.items) >= self.size:
                self.items.pop(next(iter(self.items)))
            self.items[name] = RIGS.SceneContext(name)
        return self.items[name]


def season_of(lat, month):
    from weather_conditions_v1 import season
    return season(lat, month)


def light_class(sun_altitude_deg):
    """Light class from the sun altitude (weather_conditions_v1 bands): what the clip actually shows."""
    s = float(sun_altitude_deg)
    return 'day' if s >= 9 else 'golden' if s >= 2.5 else 'twilight' if s >= -3.5 else 'blue' if s >= -8 else 'dark_twilight' if s >= -14 else 'night'


def deficit(counter, key, n_keys, total):
    return (total + 1) / max(n_keys, 1) - counter.get(key, 0)


def plan(a):
    root = Path(a.root); out_dir = root / 'plans' / a.name; cams_dir = out_dir / 'cameras'
    rng = np.random.default_rng(a.seed)
    sites = scene_catalog(a.scenes.split(',') if a.scenes else None)
    cache = ContextCache()
    log = print
    # site climate + rig availability (by variant)
    for s in sites:
        ctx = cache.get(s['variants'][0]['scene']); site_climate(s, ctx)
        s['rigs'] = {}
        for v in s['variants']:
            c = cache.get(v['scene'])
            for rig in RIGS.RIGS:
                if rig not in s['rigs'] and RIGS.available(c, rig):
                    s['rigs'][rig] = v['scene']
        log(f"site {s['site']:<34} {s['continent']:<14} {s['koppen']:<4} rigs={sorted(s['rigs'])}")
    rigs = [r for r in RIGS.RIGS if any(r in s['rigs'] for s in sites)]
    if a.rigs:
        rigs = [r for r in rigs if r in a.rigs.split(',')]
    else:   # explicit_only rigs (e.g. skysat_video: own resolution / fps) join a plan only when named in --rigs
        rigs = [r for r in rigs if not RIGS.RIGS[r].get('explicit_only')]
    counts = dict(rig=Counter(), site=Counter(), biome=Counter(), continent=Counter(), subregion=Counter(), time=Counter(), season=Counter(), precip=Counter())
    n_biomes = len({s['biome'] for s in sites}); n_cont = len({s['continent'] for s in sites}); n_sub = len({s['subregion'] for s in sites})
    clips = []; failures = []
    min_sites = min(a.min_sites, len(sites))
    while len(clips) < a.clips:
        total = len(clips)
        best = None
        for rig in rigs:
            for s in sites:
                if rig not in s['rigs']:
                    continue
                score = (2.0 * deficit(counts['rig'], rig, len(rigs), total) + 1.5 * deficit(counts['site'], s['site'], len(sites), total)
                         + 1.0 * deficit(counts['biome'], s['biome'], n_biomes, total) + .7 * deficit(counts['continent'], s['continent'], n_cont, total)
                         + .3 * deficit(counts['subregion'], s['subregion'], n_sub, total))
                if len(counts['site']) < min_sites and counts['site'][s['site']]:
                    score -= 50   # spread over at least min_sites sites first
                score -= 100 * sum(1 for f in failures if f == (rig, s['site']))
                score += rng.uniform(0, .25)
                if best is None or score > best[0]:
                    best = (score, rig, s)
        if best is None:
            raise SystemExit('no (rig, site) pair available')
        _, rig, site = best; variant = site['rigs'][rig]; ctx = cache.get(variant); cfg = RIGS.RIGS[rig]
        index = len(clips); seed = int(hashlib.sha256(f'{a.name}|{a.seed}|{index}|{rig}|{variant}'.encode()).hexdigest()[:8], 16)
        crng = np.random.default_rng(seed)
        # ---- conditions: time class (rig policy) against the running time-of-day counts, month against seasons
        allowed = cfg['time_classes']
        tclass = max(allowed, key=lambda c: TIME_TARGET.get(c, .1) * (total + 1) - counts['time'][c] + crng.uniform(0, .3))
        months = list(range(1, 13)); crng.shuffle(months)
        months.sort(key=lambda mth: counts['season'][season_of(site['lat'], mth)] - crng.uniform(0, .2))
        day = int(crng.integers(1, 28))
        import weather_conditions_v1 as WX
        for month in months:   # polar day / night: the requested light class must exist on that date
            utc = f'2026-{month:02d}-{day:02d}T12:00:00Z'
            if WX.resolve(ctx.scene, utc, 'clear', tclass, 0).get('time_achieved', True):
                break
        effects = None
        if crng.uniform() < a.effects_fraction and cfg.get('sensor_effects', True):
            effects = dict(distortion=True, vignetting=True, noise=True, rolling_shutter=bool(crng.uniform() < .5))
        gen = RIGS.generate(ctx, rig, seed, a.duration, effects)
        if gen.get('failed'):
            failures.append((rig, site['site'])); log(f'  rig {rig} failed on {variant}: {gen["rejected"][-1:]}')
            if len(failures) > 4 * a.clips:
                raise SystemExit('too many rig failures')
            continue
        # ---- weather
        import weather_conditions_v1 as WX
        if cfg['cloud_policy'] == 'clear':
            weather, wseed = 'clear', seed % 100000
            state = WX.resolve(ctx.scene, utc, weather, tclass, wseed)
        else:
            want_precip = counts['precip']['wet'] < PRECIP_TARGET * (total + 1)
            cands = []
            for k in range(6):
                wseed = (seed + 7919 * k) % 100000
                st = WX.resolve(ctx.scene, utc, 'auto', tclass, wseed)
                wet = st['labels']['precipitation'] != 'none'
                cands.append((wet == want_precip, -k, wseed, st))
            _, _, wseed, state = max(cands, key=lambda c: (c[0], c[1])); weather = 'auto'
        lab = state['labels']
        cond = dict(utc_base=utc, utc=state['utc'], weather=weather, weather_seed=wseed, time_of_day=tclass, time_class=lab['time_class'],
                    time_achieved=state.get('time_achieved', True), light_class=light_class(lab['sun_altitude_deg']),
                    season=lab['season'], koppen=lab['koppen'], precipitation=lab['precipitation'], precipitation_intensity=lab['precipitation_intensity'],
                    ground=lab['ground'], snow_cover=lab['snow_cover'], fog=lab['fog'], cloud=('clear' if cfg['cloud_policy'] == 'clear' else lab['cloud']),
                    sun_altitude_deg=lab['sun_altitude_deg'], lightning=lab['lightning'], exposure=state['exposure'])
        # ---- export arguments
        crowd = ROOT / 'data/crowds' / f'{variant}_crowd_v1.json'
        use_crowd = crowd.exists() and RIGS.RIGS[rig]['family'] != 'aerial'
        if use_crowd:   # the runtime rejects crowd files prepared for an older state of the scene
            bound = (json.loads(crowd.read_text(encoding='utf-8')).get('scene') or {}).get('sha256')
            use_crowd = bound in (None, sha(ctx.path))
            if not use_crowd:
                log(f'  crowd file of {variant} is stale (scene changed since tools/prepare_crowd_v1.py): clip without crowd')
        lanes = bool((ctx.scene.get('lane_traffic_v1') or {}).get('file'))
        cam = gen['camera']
        clip_key = dict(schema=CLIP_SCHEMA, plan=a.name, scene=variant, rig=rig, seed=seed, duration=a.duration, fps=a.fps, w=a.width, h=a.height,
                        samples=a.samples, utc=utc, weather=weather, wseed=wseed, tclass=tclass, effects=effects, camera=cam['model'], keys_sha=hashlib.sha256(json.dumps(gen['path']['keys']).encode()).hexdigest())
        clip_id = 'c' + hashlib.sha256(json.dumps(clip_key, sort_keys=True).encode()).hexdigest()[:11]
        cams_dir.mkdir(parents=True, exist_ok=True)
        cam_file = cams_dir / f'{clip_id}.json'; cam_file.write_text(json.dumps(gen['path'], indent=1) + '\n')
        args = ['--scene', variant, '--runtime', '--duration', str(a.duration), '--fps', str(a.fps), '--samples', str(a.samples),
                '--width', str(a.width), '--height', str(a.height), '--count', '1' if lanes else '0', '--utc', utc,
                '--weather', weather, '--weather-seed', str(wseed), '--time-of-day', tclass, '--weather-exposure',
                '--focal-length', str(cam['render_focal_mm_equiv_36']), '--focus-distance', str(gen['focus_m']),
                '--camera-path', cam_file.as_posix(), '--labels', '--stable-render-sampling', '--static-water', '--ground-paint', 'Varied',
                '--cloud-model', 'v4', '--cloud-quality', 'balanced', '--timeout', '2400']
        if cfg['cloud_policy'] == 'clear':
            args += ['--cloud-preset', 'clear']
        if use_crowd:
            args += ['--crowd', crowd.relative_to(ROOT).as_posix(), '--crowd-seed', str(seed % 1000000), '--crowd-time-of-day', '1']
        clip = dict(clip_id=clip_id, index=index, site=site['site'], scene=variant, scene_sha256=sha(ctx.path), rig=rig, family=cfg['family'], seed=seed,
                    duration_s=a.duration, fps=a.fps, frames=int(math.ceil(a.duration * a.fps - 1e-8)), width=a.width, height=a.height, temporal_samples=a.samples,
                    location=dict(lat=site['lat'], lon=site['lon'], country=site['country'], continent=site['continent'], subregion=site['subregion'],
                                  koppen=site['koppen'], biome=site['biome']),
                    camera=cam, focus_m=gen['focus_m'], rig_params=gen['params'], rig_attempts=gen['attempts'], rig_checks=gen['checks'],
                    camera_path=cam_file.relative_to(root).as_posix(), conditions=cond, crowd=(crowd.relative_to(ROOT).as_posix() if use_crowd else None),
                    lane_traffic=lanes, sensor_effects=effects, export_args=args)
        clips.append(clip)
        for k, v in (('rig', rig), ('site', site['site']), ('biome', site['biome']), ('continent', site['continent']), ('subregion', site['subregion']),
                     ('time', tclass), ('season', cond['season']), ('precip', 'wet' if cond['precipitation'] != 'none' else 'dry')):
            counts[k][v] += 1
        log(f"{clip_id} {index:3d} {rig:<15} {variant:<52} {tclass:<7} {cond['season']:<7} {cond['precipitation']:<5} {cond['cloud']:<14} {cam['model']}")
    manifest = dict(schema=CLIP_SCHEMA, name=a.name, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    generator='tools/plan_dataset_v1.py', generator_sha256=sha(Path(__file__)), rigs_sha256=sha(RIGS.__file__),
                    seed=a.seed, root=str(root), settings=dict(clips=a.clips, duration_s=a.duration, fps=a.fps, width=a.width, height=a.height,
                                                               temporal_samples=a.samples, effects_fraction=a.effects_fraction, min_sites=a.min_sites),
                    balance={k: dict(sorted(v.items())) for k, v in counts.items()}, rig_failures=[list(f) for f in failures],
                    sites=[{k: s[k] for k in ('site', 'lat', 'lon', 'country', 'continent', 'subregion', 'koppen', 'biome')} | dict(variants=[v['scene'] for v in s['variants']], rigs=s['rigs']) for s in sites],
                    clips=clips)
    path = root / 'plans' / f'{a.name}.json'; path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(manifest, indent=1, default=float) + '\n'); tmp.replace(path)
    log(json.dumps(manifest['balance'])); log(str(path))
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips', type=int, default=24); ap.add_argument('--name', default='pilot_v1'); ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--duration', type=float, default=3.); ap.add_argument('--fps', type=int, default=10); ap.add_argument('--width', type=int, default=960)
    ap.add_argument('--height', type=int, default=540); ap.add_argument('--samples', type=int, default=4); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--min-sites', type=int, default=8); ap.add_argument('--effects-fraction', type=float, default=.5)
    ap.add_argument('--scenes', help='comma list of scene-name substrings'); ap.add_argument('--rigs', help='comma list of rigs')
    a = ap.parse_args()
    if (Path(a.root) / 'plans' / f'{a.name}.json').exists():
        raise SystemExit(f'plan {a.name} exists; plans are immutable (choose a new --name)')
    plan(a)
