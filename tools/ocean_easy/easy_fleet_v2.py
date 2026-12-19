"""MIT. ocean_easy adapter for the v2 ship-motion model: runs tools/prepare_fleet_v2.py (Clarke83 manoeuvring + spectral-pressure
heave / roll / pitch on the real hull meshes) with the ship positions and headings chosen by the easy-set placement.

Two uses:
 * as a script (repo .venv python): `easy_fleet_v2.py <every prepare_fleet_v2.py argument>` - same CLI as prepare_fleet_v2.py; a
   manoeuvre entry that carries `easy_rec0` ([east, north] of the ship at clock 0) and `easy_yaw` (rad, ENU, CCW from east) gets
   exactly that route instead of a random one. Nothing in the hashed v1 / v2 sources is modified (import-time extension, the
   same mechanism prepare_fleet_v2 uses).
 * as a module (any python): `run_fleet(...)` starts that script and `read_fleet(...)` turns fleet.bin + manifest.json into ship
   records in the v2 ships.json schema (30 Hz poses) for the two-channel synthesis.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / '.venv/Scripts/python.exe' if (ROOT / '.venv/Scripts/python.exe').is_file() else Path(sys.executable)


def _install():
    sys.path.insert(0, str(ROOT / 'tools'))
    import shapely
    import prepare_fleet_v2 as PF2
    PF, SM = PF2.PF, PF2.SM
    route_v2 = PF.NavigableWater.route

    def route_easy(self, length, beam, draft, duration, rng, occupied, motion_reserve=.3, speed_mps=3., recorded_s=None, manoeuvre=None):
        if not manoeuvre or 'easy_rec0' not in manoeuvre:
            return route_v2(self, length, beam, draft, duration, rng, occupied, motion_reserve, speed_mps, recorded_s, manoeuvre)
        if not (self.fit_recorded_only and recorded_s is not None and 0 < recorded_s < duration):
            raise ValueError('easy routes need --route-fit recorded')
        if speed_mps / math.sqrt(9.80665 * length) > self.froude_cap + 1e-12:
            raise ValueError('Route speed exceeds the displacement Froude cap')
        self.for_hull(draft, motion_reserve)
        radius = math.hypot(length, beam) * .5 + 4
        speed = float(speed_mps)
        pre = speed * (duration - recorded_s)
        rel = SM.recorded_points(manoeuvre, speed, recorded_s)
        yaw = float(manoeuvre['easy_yaw'])
        c, s = math.cos(yaw), math.sin(yaw)
        rec0 = np.asarray(manoeuvre['easy_rec0'], float)
        path = rec0 + rel @ np.array([[c, s], [-s, c]])
        d = np.array([c, s])
        start = rec0 - d * pre
        probes = np.vstack([start + np.linspace(0, pre, max(2, math.ceil(pre) + 1))[:, None] * d, path])
        if not self.safe(probes, radius).all():
            raise ValueError('easy route is not in safe water')
        occupied.append((shapely.LineString(path), radius))
        return start, yaw, speed, radius
    PF.NavigableWater.route = route_easy
    return PF2


def scene_name(lat, lon):
    return 'ocean_v1_%s%02d_%s%03d' % ('n' if lat >= 0 else 's', abs(int(lat)), 'e' if lon >= 0 else 'w', abs(int(lon)))


def ensure_scene(lat, lon):
    """The open-ocean scene of this sea (data/scenes/ocean_v1_*.json): prepared on first use with the settings of
    tools/ocean_dataset_v1.py ensure_scene (prescribed 4,000 m bathymetry, 2 km core, 20 km context), then reused."""
    path = ROOT / 'data/scenes' / (scene_name(lat, lon) + '.json')
    if not path.is_file():
        rep = ROOT / 'Saved/Diagnostics' / ('ocean_v1_scene_%s.json' % path.stem)
        rep.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(PY), str(ROOT / 'tools/prepare_open_ocean.py'), '--name', path.stem, '--latitude', str(lat),
                        '--longitude', str(lon), '--bathymetry', 'prescribed', '--depth', '4000', '--radius', '2000',
                        '--context-radius', '20000', '--report', str(rep)], check=True, cwd=ROOT / 'tools', stdout=subprocess.DEVNULL)
    return path


def run_fleet(out_dir, sc, models, speeds, manoeuvres, route_seed=1, workers=3, log=None):
    """manoeuvres: v2 manoeuvre dicts (ship_manoeuvres_v2 format) each with easy_rec0 / easy_yaw. Returns seconds."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = out_dir.parent / (out_dir.name + '_manoeuvres.json')
    mf.write_text(json.dumps(manoeuvres, indent=1))
    s = sc['sea']
    scene = ensure_scene(sc['scene']['latitude'], sc['scene']['longitude'])
    half = sc['sar']['scene_half_m']
    cmd = [str(PY), str(Path(__file__).resolve()), '--ship-manoeuvres', str(mf), '--route-seed', str(int(route_seed)),
           '--scene', str(scene), '--output', str(out_dir), '--duration', '10', '--ship-fleet', json.dumps(list(models)), '--aircraft', '0',
           '--seed', '42', '--utc', sc.get('utc_fleet', sc['utc_coa']), '--static-water', '--seakeeping', 'spectral_pressure',
           '--ocean-grid', str(s['ocean_grid']), '--ocean-wind', str(s['wind_u10_mps']), '--ocean-fetch', str(s['fetch_m']),
           '--ocean-wind-from', str(s['wind_from_deg']), '--ocean-seed', str(s['ocean_seed']),
           '--placement-radius', '%.1f' % (half * math.sqrt(2) + 400.0), '--ship-workers', str(int(min(max(workers, 1), 3))),
           '--ship-speeds', json.dumps([float(v) for v in speeds]), '--route-fit', 'recorded', '--max-froude', '0.45']
    t0 = time.perf_counter()
    with open(log or (out_dir.parent / (out_dir.name + '.log')), 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError('fleet preparation failed (exit %d), see %s' % (r.returncode, log or (out_dir.parent / (out_dir.name + '.log'))))
    return time.perf_counter() - t0


def read_fleet(out_dir, step=4):
    """fleet.bin ('TTF1', [tick, actor, 13] float64: pos 3, vel 3, quat xyzw 4, ang vel 3, 120 Hz) -> list of dict(id, model,
    length_m, beam_m, draft_m, height_m, pose_t, pose_pos, pose_quat, motion_model, manoeuvre) with poses every `step` ticks"""
    out_dir = Path(out_dir)
    man = json.loads((out_dir / 'manifest.json').read_text())
    raw = (out_dir / 'fleet.bin').read_bytes()
    magic, ver, count, ticks, dt = struct.unpack('<4sIIId', raw[:24])
    assert magic == b'TTF1' and ver == 1
    a = np.frombuffer(raw[24:], '<f8').reshape(ticks, count, 13)
    t = np.arange(ticks) * dt
    ships = []
    for i, act in enumerate(man['actors']):
        if act.get('class') != 'ship':
            continue
        ships.append(dict(id=act['id'], model=act.get('visual_model') or act.get('model_id'), length_m=float(act['length_m']), beam_m=float(act['beam_m']),
                          draft_m=float(act.get('draft_m') or 0.06 * act['length_m']), height_m=float(act.get('height_m') or 0.25 * act['length_m']),
                          pose_t=t[::step].tolist(), pose_pos=a[::step, i, 0:3].tolist(), pose_quat=a[::step, i, 6:10].tolist(),
                          motion_model=act.get('motion_model'), manoeuvre=act.get('manoeuvre'), manoeuvre_tracking=act.get('manoeuvre_tracking'),
                          maximum_absolute_response=act.get('maximum_absolute_response')))
    return ships, man


if __name__ == '__main__':
    _install().main()
