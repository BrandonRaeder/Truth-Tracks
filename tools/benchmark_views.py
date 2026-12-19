"""MIT. Deterministic benchmark camera placement for global scenery comparisons.

Chooses one near (eye-level) and one far (oblique aerial) view per prepared
scene from its own terrain, ground-coverage mask and building footprints, so
before/after grids use identical cameras without any location-specific code.

v9: the eye-level camera also keeps clear of vegetation in the rendered scene
(<name><obstacle suffix>.json, default _classes_v3): core lattice trees, canopy
trees (canopy_trees_v1 instance files) and shrubs. A tree blocks the camera if it
is within trunk radius + 1 m, or if the eye height lies inside the crown's
vertical extent and the camera is within the crown radius + 0.75 m; the first
metres of the view ray must not pass through a crown at eye height either.
Usage: benchmark_views.py <out.json> [--obstacle-suffix _classes_v3] <scene> ...
"""
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = [(math.cos(a), math.sin(a)) for a in np.radians(np.arange(0, 360, 30))]
# Height of the lowest foliage as a fraction of tree height, by proxy family (mesh path substring; first match wins).
CROWN_BASE = (('Fir', .04), ('OpenPine', .35), ('palm_coconut', .7), ('sf_palm', .25), ('tropical_shrub', 0.), ('mangrove', .05),
              ('WarmBroadleaf', .3), ('oak', .2), ('birch', .25), ('Broadleaf', .15), ('Wetland', .3), ('', .2))
# Native crown diameter / height of the proxies (tools/canopy_trees_v1.py NATIVE) for core lattice trees.
NATIVE_CROWN = (('FirYoung', .62), ('Fir', .36), ('OpenPine', .51), ('WarmBroadleaf', 1.25), ('palm', .45), ('tropical_shrub', 1.1),
                ('oak', .93), ('birch', .55), ('mangrove', 1.1), ('Broadleaf', .99), ('', .6))


def lookup(table, mesh):
    return next(v for k, v in table if k in (mesh or ''))


def vegetation_obstacles(scene):
    """(east, north, trunk radius, crown radius, crown base height, top height) of every tree and shrub, metres."""
    rows = []
    for t in (scene.get('vegetation') or {}).get('instances') or []:
        h = float(t.get('height_m') or 0); w = float(t.get('width_scale') or 1); mesh = t.get('mesh_v1') or t.get('visual_form') or t.get('kind', '')
        if t.get('kind') == 'conifer' and not t.get('mesh_v1'):
            mesh = 'Fir'
        rows.append((t['position'][0], t['position'][1], max(.25, .02 * h), .5 * lookup(NATIVE_CROWN, mesh) * h * w,
                     lookup(CROWN_BASE, mesh) * h, h))
    spec = scene.get('canopy_trees_v1') or {}
    for g in spec.get('groups') or []:
        if g.get('band') != 'core' and g.get('band') != 'near':
            continue
        f = ROOT / g['file']
        if not f.exists():
            continue
        a = np.frombuffer(f.read_bytes(), '<f4').reshape(-1, int(g['stride']))
        base = lookup(CROWN_BASE, g['mesh'])
        for r in a:
            rows.append((float(r[0]), float(r[1]), max(.25, .02 * float(r[4])), .5 * float(r[5]), base * float(r[4]), float(r[4])))
    for sh in (scene.get('shrubs') or {}).get('instances') or []:
        p = sh['position_enu_m']; h = float(sh.get('height_m') or 1)
        rows.append((p[0], p[1], 0., max(float(sh.get('footprint_radius_m') or 0), .4 * h), 0., h))
    return np.array(rows, float).reshape(-1, 6)


class VegetationIndex:
    def __init__(self, scene, cell=20.):
        self.rows = vegetation_obstacles(scene) if scene is not None else np.zeros((0, 6)); self.cell = cell
        self.grid = {}
        for k, (e, n, *_rest) in enumerate(self.rows):
            self.grid.setdefault((int(e // cell), int(n // cell)), []).append(k)

    def near(self, e, n, radius):
        c = self.cell; out = []
        for i in range(int((e - radius) // c), int((e + radius) // c) + 1):
            for j in range(int((n - radius) // c), int((n + radius) // c) + 1):
                out.extend(self.grid.get((i, j), ()))
        return self.rows[out] if out else np.zeros((0, 6))

    def blocked(self, e, n, eye, margin=.75):
        r = self.near(e, n, 30.)
        if not len(r):
            return False
        d = np.hypot(r[:, 0] - e, r[:, 1] - n)
        in_crown = (eye >= r[:, 4] - .3) & (eye <= r[:, 5]) & (d < r[:, 3] + margin)
        return bool(np.any(d < r[:, 2] + 1.) or np.any(in_crown))

    def ray_hits(self, e, n, d, eye, length=8., steps=8):
        """Crowns at eye height intersecting the first metres of the view ray."""
        r = self.near(e, n, length + 30.)
        if not len(r):
            return 0
        at_eye = r[(eye >= r[:, 4] - .3) & (eye <= r[:, 5])]
        hits = 0
        for s_ in np.linspace(1., length, steps):
            pe, pn = e + d[0] * s_, n + d[1] * s_
            hits += int(np.any(np.hypot(at_eye[:, 0] - pe, at_eye[:, 1] - pn) < np.maximum(at_eye[:, 3], at_eye[:, 2] + .3)))
        return hits


def terrain_heights(terrain, east, north):
    z = np.asarray(terrain['heights_m'], dtype=np.float64).reshape(terrain['height'], terrain['width'])
    x = np.clip((np.asarray(east) - terrain['west_m']) / (terrain['east_m'] - terrain['west_m']) * (terrain['width'] - 1), 0, terrain['width'] - 1)
    y = np.clip((terrain['north_m'] - np.asarray(north)) / (terrain['north_m'] - terrain['south_m']) * (terrain['height'] - 1), 0, terrain['height'] - 1)
    ix = np.minimum(x.astype(int), terrain['width'] - 2); iy = np.minimum(y.astype(int), terrain['height'] - 2); fx = x - ix; fy = y - iy
    return (z[iy, ix] * (1 - fx) + z[iy, ix + 1] * fx) * (1 - fy) + (z[iy + 1, ix] * (1 - fx) + z[iy + 1, ix + 1] * fx) * fy


class Coverage:
    """Ground coverage (mask alpha) sampled in local ENU metres; row 0 is north."""

    def __init__(self, scene):
        ground = scene['ground_materials']; extent = ground['extent_m']
        self.alpha = np.asarray(Image.open(ROOT / ground['mask_file']).convert('RGBA'), dtype=np.float32)[..., 3] / 255
        self.west, self.east, self.south, self.north = (extent[k] for k in ('west_m', 'east_m', 'south_m', 'north_m'))

    def __call__(self, east, north):
        h, w = self.alpha.shape
        x = np.clip(((np.asarray(east) - self.west) / (self.east - self.west) * w).astype(int), 0, w - 1)
        y = np.clip(((self.north - np.asarray(north)) / (self.north - self.south) * h).astype(int), 0, h - 1)
        inside = (np.asarray(east) >= self.west) & (np.asarray(east) <= self.east) & (np.asarray(north) >= self.south) & (np.asarray(north) <= self.north)
        return np.where(inside, self.alpha[y, x], 0.)


def footprints(scene):
    result = []
    for b in scene.get('buildings') or []:
        pts = np.asarray([p[:2] for p in b.get('footprint') or []], dtype=np.float64)
        if len(pts) >= 3:
            result.append((Polygon(pts), pts, float(b.get('height_m') or 10)))
    return result


def blocked(buildings, east, north, clearance):
    for poly, pts, _ in buildings:
        if poly.contains_point((east, north)) or np.min(np.hypot(pts[:, 0] - east, pts[:, 1] - north)) < clearance:
            return True
    return False


def ray_score(coverage, buildings, east, north, d, near, far, steps=24):
    s = np.linspace(near, far, steps); e = east + d[0] * s; n = north + d[1] * s
    score = float(np.mean(coverage(e, n)))
    hits = sum(1 for poly, _, _ in buildings for p in zip(e[: steps // 2], n[: steps // 2]) if poly.contains_point(p))
    return score - 0.08 * hits


def choose(scene, rendered=None):
    terrain = scene['terrain']; coverage = Coverage(scene); buildings = footprints(scene)
    veg = VegetationIndex(rendered) if rendered is not None else None
    half_e = 0.55 * min(terrain['east_m'], -terrain['west_m']); half_n = 0.55 * min(terrain['north_m'], -terrain['south_m'])
    spacing = max(25., min(half_e, half_n) / 8)
    grid = [(e, n) for e in np.arange(-half_e, half_e + 1, spacing) for n in np.arange(-half_n, half_n + 1, spacing)]
    grid.sort(key=lambda p: math.hypot(*p))  # deterministic, prefers the scene centre
    views = {}
    for name, eye, near, far, clearance in (('near', 1.8, 4., 45., 6.), ('far', 70., 60., 420., 0.)):
        best = None
        for e, n in grid:
            if coverage(e, n) < .6 or (clearance and blocked(buildings, e, n, clearance)):
                continue
            if name == 'near' and veg is not None and veg.blocked(e, n, eye):
                continue
            for d in DIRECTIONS:
                score = ray_score(coverage, buildings, e, n, d, near, far) - 1e-4 * math.hypot(e, n)
                if name == 'near' and veg is not None:
                    score -= .05 * veg.ray_hits(e, n, d, eye)
                if best is None or score > best[0] + 1e-9:
                    best = (score, e, n, d)
        if best is None:
            raise RuntimeError('No ground-covered camera position in ' + scene.get('name', '?'))
        score, e, n, d = best
        ground = float(terrain_heights(terrain, e, n))
        tall = max([h for poly, pts, h in buildings if np.min(np.hypot(pts[:, 0] - e, pts[:, 1] - n)) < 120] or [0.])
        up = ground + (eye if name == 'near' else max(eye, tall + 25))
        dist = 22. if name == 'near' else 260.
        te, tn = e + d[0] * dist, n + d[1] * dist
        target = float(terrain_heights(terrain, te, tn))
        views[name] = dict(camera=[e, n, up], look_at=[te, tn, target], focus_m=math.dist((e, n, up), (te, tn, target)), score=score)
    # Nadir views (drone ~120 m, satellite-like ~1.5 km) over the most ground-covered central point.
    e, n = views['near']['camera'][:2] if coverage(*views['far']['look_at'][:2]) < .6 else views['far']['look_at'][:2]
    ground = float(terrain_heights(terrain, e, n))
    for name, height in (('nadir120', 120.), ('nadir1500', 1500.)):
        views[name] = dict(camera=[e, n, ground + height], look_at=[e, n + .01 * height, ground], focus_m=height, score=0.)
    return views


def solar_utc(longitude, local_solar_hour=10.5, date='2026-06-21'):
    hour = (local_solar_hour - longitude / 15.) % 24
    return f'{date}T{int(hour):02d}:{int(round((hour % 1) * 60)) % 60:02d}:00Z'


def plan(scene_names, scene_dir=ROOT / 'data/scenes', obstacle_suffix='_classes_v3'):
    cases = []
    for name in scene_names:
        scene = json.loads((Path(scene_dir) / f'{name}.json').read_text(encoding='utf-8'))
        rpath = Path(scene_dir) / f'{name}{obstacle_suffix}.json'
        rendered = json.loads(rpath.read_text(encoding='utf-8')) if obstacle_suffix is not None and rpath.exists() else None
        views = choose(scene, rendered)
        cases.append(dict(scene=name, latitude=scene['origin']['latitude'], longitude=scene['origin']['longitude'],
                          utc=solar_utc(scene['origin']['longitude']), views=views))
    return cases


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('scenes', nargs='+')
    ap.add_argument('--obstacle-suffix', default='_classes_v3', help="rendered scene whose vegetation the near camera avoids ('none' = off)")
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; view plans are immutable (write a new version)')
    suffix = None if a.obstacle_suffix == 'none' else a.obstacle_suffix
    out.write_text(json.dumps(dict(version='truthtracks_benchmark_views_v9' if suffix else 'truthtracks_benchmark_views_v1',
                                   obstacle_suffix=suffix, cases=plan(a.scenes, obstacle_suffix=suffix)), indent=2) + '\n')
    print(out)
