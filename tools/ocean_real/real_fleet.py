"""MIT. ocean_real adapter for the v2 ship-motion model (tools/prepare_fleet_v2.py): same mechanism as
tools/ocean_easy/easy_fleet_v2.py (import-time route override, nothing in the v1 / v2 sources is modified), but planing craft
above their displacement cap are allowed (v2 kinematic_planing_v1), as in the v2 route rule.

 * as a script (repo .venv python): `real_fleet.py <prepare_fleet_v2.py arguments>`
 * as a module: run_fleet(...) starts that script; read_fleet is easy_fleet_v2.read_fleet.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = ROOT / '.venv/Scripts/python.exe'
sys.path.insert(0, str(HERE.parent / 'ocean_easy'))
import easy_fleet_v2 as FV  # noqa: E402

read_fleet = FV.read_fleet


def _install():
    sys.path.insert(0, str(ROOT / 'tools'))
    import shapely
    import prepare_fleet_v2 as PF2
    PF, SM = PF2.PF, PF2.SM
    route_v2 = PF.NavigableWater.route

    def route_real(self, length, beam, draft, duration, rng, occupied, motion_reserve=.3, speed_mps=3., recorded_s=None, manoeuvre=None):
        if not manoeuvre or 'easy_rec0' not in manoeuvre:
            return route_v2(self, length, beam, draft, duration, rng, occupied, motion_reserve, speed_mps, recorded_s, manoeuvre)
        planing = manoeuvre.get('motion_model') == SM.MODEL
        if not (self.fit_recorded_only and recorded_s is not None and 0 < recorded_s < duration):
            raise ValueError('placed routes need --route-fit recorded')
        if not (math.isfinite(speed_mps) and .1 <= speed_mps <= 20):
            raise ValueError('Route speed outside .1-20 m/s')
        if not planing and speed_mps / math.sqrt(9.80665 * length) > self.froude_cap + 1e-12:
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
            raise ValueError('placed route is not in safe water')
        occupied.append((shapely.LineString(path), radius))
        return start, yaw, speed, radius
    PF.NavigableWater.route = route_real
    return PF2


def run_fleet(out_dir, sc, models, speeds, manoeuvres, route_seed=1, workers=3, log=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = out_dir.parent / (out_dir.name + '_manoeuvres.json')
    mf.write_text(json.dumps(manoeuvres, indent=1))
    s = sc['sea']
    scene = FV.ensure_scene(sc['scene']['latitude'], sc['scene']['longitude'])
    half = sc['sar']['scene_half_m']
    cmd = [str(PY), str(Path(__file__).resolve()), '--ship-manoeuvres', str(mf), '--route-seed', str(int(route_seed)),
           '--scene', str(scene), '--output', str(out_dir), '--duration', '10', '--ship-fleet', json.dumps(list(models)), '--aircraft', '0',
           '--seed', '42', '--utc', sc.get('utc_fleet', sc['utc_coa']), '--static-water', '--seakeeping', 'spectral_pressure',
           '--ocean-grid', str(s['ocean_grid']), '--ocean-wind', str(s['wind_u10_mps']), '--ocean-fetch', str(s['fetch_m']),
           '--ocean-wind-from', str(s['wind_from_deg']), '--ocean-seed', str(s['ocean_seed']),
           '--placement-radius', '%.1f' % (half * math.sqrt(2) + 400.0), '--ship-workers', str(int(min(max(workers, 1), 3))),
           '--ship-speeds', json.dumps([float(v) for v in speeds]), '--route-fit', 'recorded', '--max-froude', '0.45']
    t0 = time.perf_counter()
    lg = log or (out_dir.parent / (out_dir.name + '.log'))
    with open(lg, 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError('fleet preparation failed (exit %d), see %s' % (r.returncode, lg))
    return time.perf_counter() - t0


if __name__ == '__main__':
    _install().main()
