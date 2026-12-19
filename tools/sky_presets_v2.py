"""MIT. Data-driven cloud scenario choice for dataset variety (density V2 presets).

choose(koppen, latitude, utc, longitude, seed) -> deterministic preset + parameters from a broad climatological
prior over Koppen class, hemisphere season and local solar hour. It is a scenario sampler for training-data
variety, NOT a forecast or a measured sky. Nothing is location-specific: only climate class, latitude, month and
solar hour enter. Same inputs -> same choice (sha256-seeded), so runs are replayable.

CLI: sky_presets_v2.py <scene.json> <utc> [--seed N]  (prints the choice and the run_dataset_export flags)
"""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Native preset indices (density V2): see Source/TruthTracks/CloudAppearancePresets.h presets_v2.
PRESETS = {'clear': 0, 'cumulus': 1, 'stratus': 2, 'storm': 3, 'cirrus': 4, 'fair': 5, 'broken': 6, 'overcast': 7}
DEFAULTS = {  # coverage, base_m (AGL-ish, added to ground ASL), thickness_m, extinction, cirrus coverage
    'clear': (0, 1500, 2500, .03, 0), 'cumulus': (.55, 1300, 1800, .035, .12), 'stratus': (.85, 900, 700, .035, 0),
    'storm': (.70, 800, 9000, .05, .30), 'cirrus': (.18, 1100, 900, .03, .60), 'fair': (.40, 1100, 1100, .03, .10),
    'broken': (.70, 1300, 2600, .04, .15), 'overcast': (1., 600, 1200, .045, 0)}
# Density V3 (CloudAppearancePresets.h presets_v3): coverage is the projected main-deck fraction.
DEFAULTS_V3 = {'clear': (0, 1500, 2500, .06, 0), 'cumulus': (.40, 1300, 1800, .06, .10), 'stratus': (.85, 900, 700, .02, 0),
    'storm': (.55, 800, 9000, .08, .30), 'cirrus': (.10, 1100, 900, .05, .60), 'fair': (.25, 1100, 1100, .05, .08),
    'broken': (.65, 1300, 2600, .07, .15), 'overcast': (1., 600, 1200, .015, 0)}
MODEL = 4  # default density model of the chooser


def _season(latitude, month):
    """'summer'/'winter'/'shoulder' of the local hemisphere."""
    m = month if latitude >= 0 else (month + 5) % 12 + 1
    return 'summer' if m in (6, 7, 8) else 'winter' if m in (12, 1, 2) else 'shoulder'


def weights(koppen, latitude, month, solar_hour):
    k = koppen or 'unknown'; s = _season(latitude, month); w = {}
    if k.startswith('A'):
        wet = k in ('Af', 'Am') or s == 'summer'
        w = dict(broken=.30, cumulus=.25, fair=.10, storm=.12, cirrus=.10, stratus=.05, overcast=.05, clear=.03) if wet else \
            dict(fair=.35, clear=.20, cirrus=.20, cumulus=.20, broken=.05)
    elif k.startswith('BW'):
        w = dict(clear=.45, cirrus=.25, fair=.20, cumulus=.07, broken=.03)
    elif k.startswith('BS'):
        w = dict(clear=.25, cirrus=.20, fair=.25, cumulus=.18, broken=.07, storm=.05 if s == 'summer' else 0)
    elif k.startswith('Cs'):
        w = dict(clear=.45, fair=.25, cirrus=.20, cumulus=.10) if s == 'summer' else \
            dict(broken=.22, stratus=.20, overcast=.15, cumulus=.18, cirrus=.12, fair=.08, clear=.05)
    elif k.startswith('C'):
        w = dict(cumulus=.20, broken=.20, stratus=.15, overcast=.12, fair=.12, cirrus=.14, clear=.05, storm=.02)
        if s == 'summer' and k in ('Cfa', 'Cwa'):
            w.update(storm=.08, overcast=.06)
    elif k.startswith('D'):
        w = dict(cumulus=.28, fair=.20, broken=.18, cirrus=.15, storm=.06, clear=.13) if s == 'summer' else \
            dict(overcast=.30, stratus=.25, cirrus=.15, clear=.20, broken=.10)
    elif k.startswith('E'):
        w = dict(overcast=.35, stratus=.30, clear=.15, cirrus=.10, fair=.10)
    else:  # unresolved climate: broad mid-latitude prior
        w = dict(cumulus=.2, broken=.15, stratus=.12, overcast=.1, fair=.15, cirrus=.15, clear=.13)
    # Convective diurnal cycle: little deep convection before late morning, storms in the afternoon.
    if solar_hour < 10 or solar_hour > 20:
        for key, to in (('storm', 'broken'), ('broken', 'cumulus'), ('cumulus', 'fair')):
            moved = w.get(key, 0) * .6; w[key] = w.get(key, 0) - moved; w[to] = w.get(to, 0) + moved
    elif not 12 <= solar_hour <= 19:
        w['storm'] = w.get('storm', 0) * .5
    total = sum(w.values())
    return {key: value / total for key, value in sorted(w.items()) if value > 0}


def _unit(digest, index):
    return int.from_bytes(digest[4 * index:4 * index + 4], 'little') / 2 ** 32


def choose(koppen, latitude, longitude, utc, seed=0, ground_asl_m=0., model=MODEL):
    when = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    solar_hour = (when.hour + when.minute / 60 + longitude / 15) % 24
    table = weights(koppen, latitude, when.month, solar_hour)
    digest = hashlib.sha256(json.dumps([koppen, round(latitude, 4), round(longitude, 4), utc, int(seed)]).encode()).digest()
    r, acc, name = _unit(digest, 0), 0., None
    for key, value in table.items():
        acc += value
        if r < acc:
            name = key; break
    name = name or list(table)[-1]
    cov, base, thick, ext, cirrus = (DEFAULTS_V3 if model >= 3 else DEFAULTS)[name]
    jitter = lambda i, span: (2 * _unit(digest, i) - 1) * span
    if name != 'clear' and name != 'overcast':
        cov = min(.98, max(.05, cov + jitter(1, .10)))
    # Higher, thinner-based cumulus in dry climates (larger dew-point depression); lower in maritime/tropical.
    dry = (koppen or '').startswith('B')
    base = base * (1.6 if dry else 1.) + jitter(2, .15 * base) + max(0., ground_asl_m)
    cirrus = min(.9, max(0., cirrus + jitter(3, .1))) if cirrus > 0 else (.15 if _unit(digest, 4) < .25 and name not in ('overcast', 'stratus') else 0.)
    lat = abs(latitude)
    # Cloud-level wind: trades in the tropics, westerlies in mid-latitudes, light polar easterlies.
    wind_from = 90. if lat < 25 else 270. if lat < 65 else 90.
    wind_from = (wind_from + jitter(5, 40)) % 360
    speed = (6 if lat < 25 else 14 if lat < 65 else 9) * (1.3 if _season(latitude, when.month) == 'winter' else 1.) * (.6 + .8 * _unit(digest, 6))
    if name == 'storm':
        speed = max(speed, 12.)
    return dict(version='truthtracks_sky_presets_v2', preset=name, preset_index=PRESETS[name], density_model=model, koppen=koppen,
                season=_season(latitude, when.month), local_solar_hour=round(solar_hour, 2), weights=table,
                coverage=round(cov, 3), base_m=round(base, 1), thickness_m=thick, extinction_per_m=ext, cirrus_coverage=round(cirrus, 3),
                wind_mps=round(speed, 2), wind_from_deg=round(wind_from, 1), seed=int.from_bytes(digest[28:32], 'little') - 2 ** 31,
                scope='Climatological scenario prior for dataset variety; not a forecast, reanalysis or observed sky.')


def scene_climate(scene):
    """(koppen, ground_asl_m) from a prepared scene's hash-verified ecology crop when present."""
    origin = scene.get('origin', {}); koppen = None
    if scene.get('ecology'):
        try:
            from ecology import ClimateSampler, CODES
            code, _ = ClimateSampler(scene['ecology']).at(origin['longitude'], origin['latitude']); koppen = CODES[code] if code else None
        except Exception:
            koppen = None
    return koppen, float(origin.get('altitude', origin.get('altitude_m', 0.)) or 0.)


def choose_for_scene(scene_path, utc, seed=0, model=MODEL):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8')); origin = scene['origin']
    koppen, ground = scene_climate(scene)
    return choose(koppen, origin['latitude'], origin['longitude'], utc, seed, ground, model)


def export_flags(choice):
    if choice['preset'] == 'clear':
        return ['--cloud-preset', 'clear']
    return ['--cloud-preset', choice['preset'], '--cloud-model', f"v{choice['density_model']}", '--cloud-coverage', str(choice['coverage']), '--cloud-base', str(choice['base_m']),
            '--cloud-wind', str(choice['wind_mps']), '--cloud-wind-from', str(choice['wind_from_deg']), '--cirrus-coverage', str(choice['cirrus_coverage']),
            '--cloud-seed', str(choice['seed'])]


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('utc'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); c = choose_for_scene(a.scene, a.utc, a.seed)
    print(json.dumps(dict(choice=c, flags=export_flags(c)), indent=2))
