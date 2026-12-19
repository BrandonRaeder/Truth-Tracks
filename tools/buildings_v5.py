"""MIT. Buildings v5 pure model: slope-aware building placement (street-grade base, buried / exposed facades).

Natively a building stood at the HIGHEST rendered-terrain height under its wall ring, so on any slope it rose from a tall
concrete skirt with its ground-floor doors floating above the downhill street. The model here decides, per building,
from the scene's own rendered terrain (same grid + override layers as TruthTerrainData.h), the footprint and the
street network (no per-scene constants):

  * frontage: exposed edges (no neighbouring core building right outside) facing a road, else all exposed edges;
  * base = lower quartile (p25, BASE_QUANTILE) of the terrain along that frontage (the street grade where the entrance is), clamped so
    the uphill side buries at most ~half the wall height (``max_bury``); the legacy base minus base = ``base_drop_m``;
  * openings whose sill falls below the local uphill grade are buried; ground-floor doors left floating above or buried
    below grade are dropped and a door is opened in a street-grade bay (ground floor, or the upper floor the grade meets);
  * the downhill exposure below the base becomes a plinth in a regional stone (masonry walls keep their own material,
    darkened = rusticated base) whose top steps with the grade, with basement windows aligned to the bays above;
  * windows opening into an attached neighbour below its eaves (party walls, cut walls of relation buildings) are hidden.
The native side (TruthSimulation.cpp / TruthBuildings.cpp) only applies base_drop_m, skips flagged openings and draws
the plinth down to its own rendered terrain, so small sampling differences end in the plinth, never in a gap.
"""
import math

import numpy as np

BAND_M = 0.55            # visible plinth band above grade
STEP_M = 0.25            # plinth top quantisation (terraced steps along a sloping street)
MIN_RELIEF_M = 0.4       # below this the legacy placement is kept (no plinth)
BASE_QUANTILE = 0.25     # of the frontage grade: doors on the lower half, the downhill end on a short plinth
BASEMENT_STOREY_M = 3.0


def render_terrain(scene):
    """Copy of TruthRenderTerrain: terrain heights with bathymetry / inland bathymetry / grading vertex overrides."""
    t = dict(scene['terrain'])
    z = list(t['heights_m'])
    for layer in ('terrain_bathymetry', 'inland_bathymetry', 'terrain_grading'):
        for i, v in (scene.get(layer) or {}).get('vertex_overrides') or []:
            z[int(i)] = float(v)
    t['heights_m'] = z
    return t


class Terrain:
    """Bilinear sampling exactly like ATruthSimulation::TerrainHeight (legacy base) + the runtime triangle surface."""

    def __init__(self, scene):
        t = render_terrain(scene)
        self.t = t
        self.w, self.h = int(t['width']), int(t['height'])
        self.z = np.asarray(t['heights_m'], float).reshape(self.h, self.w)

    def _uv(self, pts):
        p = np.asarray(pts, float).reshape(-1, 2); t = self.t
        u = np.clip((p[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']), 0, 1) * (self.w - 1)
        v = np.clip((t['north_m'] - p[:, 1]) / (t['north_m'] - t['south_m']), 0, 1) * (self.h - 1)
        x = np.minimum(np.floor(u).astype(int), self.w - 2); y = np.minimum(np.floor(v).astype(int), self.h - 2)
        return u - x, v - y, x, y

    def bilinear(self, pts):
        a, b, x, y = self._uv(pts); z = self.z
        top = z[y, x] * (1 - a) + z[y, x + 1] * a
        bot = z[y + 1, x] * (1 - a) + z[y + 1, x + 1] * a
        return top * (1 - b) + bot * b

    def rendered(self, pts):
        a, b, x, y = self._uv(pts); z = self.z
        z00, z10, z01, z11 = z[y, x], z[y, x + 1], z[y + 1, x], z[y + 1, x + 1]
        return np.where(a + b <= 1, z00 + a * (z10 - z00) + b * (z01 - z00), z11 + (1 - a) * (z01 - z11) + (1 - b) * (z10 - z11))


def edge_samples(a, b, step=1.0):
    n = max(2, int(math.ceil(math.dist(a[:2], b[:2]) / step)) + 1)
    s = np.linspace(0, 1, n)
    return np.column_stack((a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)), s * math.dist(a[:2], b[:2])


def max_bury(wall_m):
    """Uphill burial allowed: a storey on ordinary houses, about half the wall on tall ones, never the whole facade."""
    return float(min(0.5 * wall_m, max(1.0, wall_m - 2.6), 9.0))


def choose_base(grades, frontage, legacy, wall_m):
    """grades: list of per-edge sample arrays; frontage: edge indices that carry the entrance street."""
    pool = np.concatenate([grades[i] for i in frontage]) if frontage else np.concatenate(grades)
    base = float(np.quantile(pool, BASE_QUANTILE))
    return float(min(legacy, max(base, legacy - max_bury(wall_m))))


def basement_rows(depth_m, floor0_m):
    """Exposed basement window rows (z0, z1 relative to the base) for a downhill exposure depth_m (> 0)."""
    rows = []
    k = 0
    while True:
        z1 = -0.45 - k * BASEMENT_STOREY_M
        z0 = z1 - 1.0
        if z0 < -depth_m + 0.25 or k >= 2:  # deeper exposures read as a blind terrace / retaining wall
            break
        rows.append((z0, z1)); k += 1
    return rows


def relation_reps(buildings):
    """Pieces of one OSM relation building (tools/prepare_relation_buildings_v5.py) share one height / roof decision:
    id -> the largest piece (representative), for every piece of a multi-piece relation."""
    from shapely.geometry import Polygon
    groups = {}
    for b in buildings:
        r = b.get('relation_v5')
        if r and int(r.get('pieces') or 1) > 1:
            groups.setdefault(r['relation_id'], []).append(b)
    out = {}
    for pieces in groups.values():
        rep = max(pieces, key=lambda q: Polygon([p[:2] for p in q['footprint']]).area)
        for q in pieces:
            out[q['id']] = rep
    return out
