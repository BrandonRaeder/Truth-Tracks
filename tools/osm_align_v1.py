"""MIT. OSM layer alignment v1: remove conflicts between mapped roads and mapped buildings with minimal, evidenced edits.

Problem (tools/scene_qa_v1.py building_on_carriageway, lanes_v1 blocked_links): OSM roads and buildings are traced by
different people from different imagery / GPS at different times. Roads cross houses because (a) the two layers are out of
register by 1-3 m (imagery misregistration), (b) a road was drawn as a few straight segments through a village whose
street bends, (c) a building was mapped over a road, (d) a road was mapped through a courtyard, and (e) untagged roads get
a 7.4 m default carriageway that does not fit a 4-5 m village street. tools/lane_network_v1.py then blocks the lanes
(vehicles never drive through houses) and routes are lost.

Method (generic, scene data only; nothing location-specific):
  1. Diagnosis per (traffic road, building) conflict: over_road (>= 50 % of the outline on the carriageway), road_through
     (centreline >= 3 m inside), edge (intrusion depth into the carriageway).
  2. Layer registration:
       relative (any imagery): street-canyon centring. At stations every 4 m along traffic roads, the first building hit
       left / right (<= 15 m); c = (d_right - d_left) / 2 is how far the centreline sits off its corridor centre. For a
       translation T between the layers c = T . n_right, so T is a kernel-weighted (sigma 150 m), Huber-robust,
       ridge-regularised least-squares fit over streets of different orientations (gated by orientation diversity).
       absolute (imagery <= 1 m/px): building outlines vs imagery roof edges (gradient-magnitude correlation of low
       buildings' outlines over a +-3 m search, per 250 m tile + scene) -> building->imagery shift db; roads->imagery
       dr = T + db. 10 m Sentinel-2 imagery cannot resolve either; the relative estimate is used alone.
     Preferred fix directions: imagery: roads by dr, buildings by db; else roads by T (centring), buildings by -T.
  3. Roads (only traffic roads that conflict): lateral snap of the centreline into the free corridor by dynamic
     programming over stations (2 m) x offsets (+-4 m, 0.25 m): unary = squared lack of clearance (carriageway half width
     + 0.3 m to any building) + small prior toward 0 (toward the preferred layer offset near conflicts); pairwise =
     lateral slope; offset 0 at junctions / crossings / touching roads (topology kept). Untagged roads (no width / lanes)
     up to tertiary whose corridor stays too narrow are narrowed to the widest carriageway that fits (>= 2.5 m per lane).
  4. Buildings still on a carriageway (prefer moving the building, the road is a through route): smallest translation
     <= 3 m (24 directions; preferred direction breaks ties) that clears every carriageway without new building overlap;
     else the attached row it belongs to (<= 8 touching buildings) as one block.
  5. Drop: a building >= 70 % on the carriageway that cannot move is dropped only when imagery <= 1 m/px shows road
     there (pixels under it closer to the road's own surface than to nearby roofs). Otherwise it stays (the lane stays
     blocked) and is listed as unresolved.

Output: scene key osm_align_v1 (plan + diagnosis + metrics + provenance; `enabled` = opt-in). The parent's roads / buildings
are NOT modified (its baked pavement matches them): tools/prepare_lanes_v1.py applies the plan to its derived scene before
widening / network / grading (aligned records carry align_v1 provenance with the original geometry reference), so lanes,
pavement, markings and traffic follow the aligned roads. TT_OSM_ALIGN=0 disables.

    .venv/Scripts/python.exe tools/osm_align_v1.py data/scenes/<parent>_classes_v3.json [...] [--write] [--report]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from lane_model_v1 import CLASS_RANK, lane_layout, traffic_eligible  # noqa: E402
import building_structures_v1 as bs  # noqa: E402

VERSION = 1
STATION_M = 2.0
OFFSET_STEP_M = 0.25
ROAD_MAX_SHIFT_M = 4.0
BUILDING_MAX_SHIFT_M = 3.0
CLEAR_M = 0.3              # wall to carriageway edge
MIN_LANE_M = 2.5           # tools/lane_model_v1.lane_offsets floor
MOVE_MAX_AREA_M2 = 1500.0
GROUP_MAX = 8
DROP_SHARE = 0.7
HIRES_PX_M = 1.0
W_CONFLICT = 4.0
W_PRIOR = 0.02
W_SLOPE = 40.0
FIELD_SIGMA_M = 150.0
FIELD_GRID_M = 100.0
TRANSLATE_KEYS = ('footprint', 'vertices', 'wall_ring', 'parent_ring', 'position_m', 'posts', 'deck_ring')


def log(*a):
    print('[osm_align_v1]', *a, flush=True)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inputs_fingerprint(scene):
    """What the plan was derived from: roads + building outlines/ids/tags (not their appearance keys)."""
    roads = [[r.get('id'), r.get('points'), r.get('width_m'), r.get('tags')] for r in scene.get('roads') or []]
    blds = [[b.get('id'), b.get('footprint'), (b.get('tags') or {}).get('building')] for b in scene.get('buildings') or []]
    return sha([roads, blds])


# ------------------------------------------------------------------------------------------------------------ geometry
class Obstacles:
    """Building outlines that block vehicles (open structures one drives under are not obstacles)."""

    def __init__(self, scene):
        self.items = []
        for k, b in enumerate(scene.get('buildings') or []):
            if bs.passable(b, 'vehicle'):
                continue
            p = bs.footprint(b)
            if p is None or p.area < 1:
                continue
            self.items.append(dict(k=k, id=b.get('id'), poly=p, area=p.area, tags=b.get('tags') or {},
                                   relation=bool(b.get('relation_v5')), floating=bool((b.get('placement_v5') or {}).get('water_v5'))))
        self.rebuild()

    def rebuild(self):
        self.polys = np.array([it['poly'] for it in self.items], object)
        self.tree = shapely.STRtree(self.polys) if len(self.polys) else None

    def clearance(self, xy):
        """Signed distance to the nearest obstacle (negative inside, = - depth below its wall)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.full(len(xy), 99.0)
        if self.tree is None or not len(xy):
            return out
        pts = shapely.points(xy)
        idx, dist = self.tree.query_nearest(pts, max_distance=30.0, return_distance=True, all_matches=False)
        out[idx[0]] = dist
        pi, bi = self.tree.query(pts, predicate='within')
        if len(pi):
            depth = shapely.distance(shapely.boundary(self.polys[bi]), pts[pi])
            out[pi] = np.minimum(out[pi], -depth)
        return out


def road_line(r):
    return LineString([p[:2] for p in r['points']])


def right_normals(line, s):
    a = np.array([line.interpolate(max(0.0, x - 1.0)).coords[0] for x in s])
    b = np.array([line.interpolate(min(line.length, x + 1.0)).coords[0] for x in s])
    t = b - a; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.column_stack((t[:, 1], -t[:, 0]))


# ------------------------------------------------------------------------------------------------------ registration
def canyon_stations(roads, obs, step=4.0, reach=15.0):
    """Street-canyon samples (x, y, nx, ny, c, corridor) along traffic roads (both sides bounded by buildings)."""
    if obs.tree is None:
        return np.zeros((0, 6))
    U = shapely.union_all(obs.polys)
    rows = []
    for r in roads:
        L = road_line(r)
        if L.length < 2 * step:
            continue
        s = np.arange(step / 2, L.length - step / 2, step)
        P = np.array([L.interpolate(x).coords[0] for x in s]); N = right_normals(L, s)
        for p, n in zip(P, N):
            if obs.clearance(p[None])[0] <= 0:
                continue
            d = []
            for sign in (-1, 1):
                ray = LineString([p, p + sign * n * reach])
                x = ray.intersection(U)
                d.append(None if x.is_empty else float(shapely.distance(Point(p), x)))
            if d[0] is None or d[1] is None:
                continue
            rows.append((p[0], p[1], n[0], n[1], (d[1] - d[0]) / 2, d[0] + d[1]))
    return np.array(rows) if rows else np.zeros((0, 6))


def fit_translation(R, w=None, ridge=5.0, huber=1.5):
    """Robust ridge LSQ for T in c = T . n. Returns (T, n_eff, min_eig_share, median|res| before/after)."""
    if not len(R):
        return np.zeros(2), 0.0, 0.0, 0.0, 0.0
    A = R[:, 2:4]; c = R[:, 4]; w0 = np.ones(len(R)) if w is None else w
    T = np.zeros(2)
    for _ in range(5):
        res = c - A @ T
        hw = np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-9))
        W = w0 * hw
        M = (A * W[:, None]).T @ A + ridge * np.eye(2)
        T = np.linalg.solve(M, (A * W[:, None]).T @ c)
    S = (A * w0[:, None]).T @ A
    neff = float(w0.sum())
    eig = float(np.linalg.eigvalsh(S).min() / max(neff, 1e-9))
    return T, neff, eig, float(np.median(np.abs(c))), float(np.median(np.abs(c - A @ T)))


class Field:
    """Smooth 2-D vector field on a coarse grid (bilinear lookup); zero where unreliable."""

    def __init__(self, ext, grid=FIELD_GRID_M):
        self.x = np.arange(ext[0], ext[1] + grid, grid); self.y = np.arange(ext[2], ext[3] + grid, grid)
        self.V = np.zeros((len(self.y), len(self.x), 2)); self.ok = np.zeros((len(self.y), len(self.x)), bool)

    def at(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        fx = np.clip((xy[:, 0] - self.x[0]) / (self.x[1] - self.x[0]) if len(self.x) > 1 else 0 * xy[:, 0], 0, len(self.x) - 1.001)
        fy = np.clip((xy[:, 1] - self.y[0]) / (self.y[1] - self.y[0]) if len(self.y) > 1 else 0 * xy[:, 1], 0, len(self.y) - 1.001)
        i = np.floor(fy).astype(int); j = np.floor(fx).astype(int); u = (fx - j)[:, None]; v = (fy - i)[:, None]
        i1 = np.minimum(i + 1, len(self.y) - 1); j1 = np.minimum(j + 1, len(self.x) - 1)
        V = self.V
        return (V[i, j] * (1 - u) * (1 - v) + V[i, j1] * u * (1 - v) + V[i1, j] * (1 - u) * v + V[i1, j1] * u * v)

    def summary(self):
        m = np.linalg.norm(self.V, axis=2)[self.ok]
        return dict(cells=int(self.ok.sum()), median_m=round(float(np.median(m)), 2) if len(m) else 0.0,
                    max_m=round(float(m.max()), 2) if len(m) else 0.0)


def relative_field(R, ext):
    F = Field(ext)
    if len(R) < 20:
        return F
    for i, y in enumerate(F.y):
        for j, x in enumerate(F.x):
            d2 = (R[:, 0] - x) ** 2 + (R[:, 1] - y) ** 2
            w = np.exp(-d2 / (2 * FIELD_SIGMA_M ** 2))
            sel = w > 0.02
            if w[sel].sum() < 20:
                continue
            T, neff, eig, _, _ = fit_translation(R[sel], w[sel])
            if eig < 0.15:
                continue
            F.V[i, j] = np.clip(T, -3, 3); F.ok[i, j] = True
    return F


class Imagery:
    def __init__(self, scene, res_m=0.3):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        t = scene['terrain']; e = t.get('imagery_extent_m'); f = t.get('imagery_file')
        self.ok = False
        if not e or not f or not (ROOT / f).exists():
            return
        im = Image.open(ROOT / f).convert('RGB')
        px = (e['east_m'] - e['west_m']) / im.width
        self.native_px = px
        if px > HIRES_PX_M:
            return
        k = max(1, int(round(res_m / px)))
        if k > 1:
            im = im.resize((im.width // k, im.height // k), Image.BILINEAR)
        self.rgb = np.asarray(im, np.float32) / 255.0
        self.e = e; self.px = (e['east_m'] - e['west_m']) / self.rgb.shape[1]
        from scipy.ndimage import gaussian_filter, sobel
        g = gaussian_filter(self.rgb.mean(2), 0.7)
        self.G = np.hypot(sobel(g, 0), sobel(g, 1))
        self.ok = True

    def _rc(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (self.e['north_m'] - xy[:, 1]) / self.px - .5, (xy[:, 0] - self.e['west_m']) / self.px - .5

    def grad(self, xy):
        from scipy.ndimage import map_coordinates
        r, c = self._rc(xy)
        return map_coordinates(self.G, [r, c], order=1, mode='constant', cval=np.nan)

    def colours(self, poly, step=None):
        step = step or self.px
        x0, y0, x1, y1 = poly.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
        xy = np.column_stack((gx.ravel(), gy.ravel()))
        xy = xy[shapely.contains_xy(poly, xy[:, 0], xy[:, 1])]
        if not len(xy):
            return np.zeros((0, 3))
        r, c = self._rc(xy); r = np.clip(np.round(r).astype(int), 0, self.rgb.shape[0] - 1); c = np.clip(np.round(c).astype(int), 0, self.rgb.shape[1] - 1)
        return self.rgb[r, c]


def edge_shift(img, polys, search=3.0, step=0.25):
    """Building outline -> imagery roof-edge shift (dx, dy) maximising mean gradient magnitude; (shift, gain, n)."""
    pts = []
    for p in polys:
        ring = np.asarray(p.exterior.coords)[:, :2]
        for a, b in zip(ring[:-1], ring[1:]):
            L = float(np.hypot(*(b - a)))
            if L < 3:
                continue
            u = np.arange(0.5, L - 0.5, 0.5)[:, None]
            pts.append(a + (b - a) * u / L)
    if not pts:
        return np.zeros(2), 0.0, 0
    P = np.concatenate(pts)
    S = np.arange(-search, search + 1e-9, step)
    M = np.full((len(S), len(S)), np.nan)
    for i, dy in enumerate(S):
        for j, dx in enumerate(S):
            M[i, j] = np.nanmean(img.grad(P + [dx, dy]))
    i, j = np.unravel_index(np.nanargmax(M), M.shape)
    c = len(S) // 2
    gain = float(M[i, j] / max(M[c, c], 1e-9))
    return np.array([S[j], S[i]]), gain, len(P)


def absolute_field(img, obs, scene, ext, tile=250.0):
    """db: building layer -> imagery, per tile (low buildings: roof edge ~ footprint), scene-wide fallback."""
    low = [it['poly'] for it in obs.items if float(scene['buildings'][it['k']].get('height_m') or 6) <= 12 and it['area'] >= 30]
    F = Field(ext, tile)
    glob_shift, glob_gain, n = edge_shift(img, low)
    out = dict(scene_shift_m=[round(float(v), 2) for v in glob_shift], scene_gain=round(glob_gain, 3), edge_samples=n)
    if glob_gain < 1.05 or n < 500:
        return F, dict(out, used=False)
    for i, y in enumerate(F.y):
        for j, x in enumerate(F.x):
            box = shapely.box(x - tile * .75, y - tile * .75, x + tile * .75, y + tile * .75)
            sel = [p for p in low if box.contains(p.centroid)]
            s, g, k = edge_shift(img, sel) if len(sel) >= 15 else (glob_shift, glob_gain, 0)
            if k < 300 or g < 1.05 or np.linalg.norm(s - glob_shift) > 1.5:
                s = glob_shift
            F.V[i, j] = s; F.ok[i, j] = True
    return F, dict(out, used=True, tiles=F.summary())


# ------------------------------------------------------------------------------------------------------------- roads
def anchors(roads, all_lines, k, s, line):
    """Stations that must keep offset 0: near any other pavement line (junction / crossing / touching road)."""
    others = [g for j, g in enumerate(all_lines) if j != k]
    if not others:
        return np.zeros(len(s), bool)
    P = shapely.points(np.array([line.interpolate(x).coords[0] for x in s]))
    tree = shapely.STRtree(others)
    pi, _ = tree.query(P, predicate='dwithin', distance=3.0)
    m = np.zeros(len(s), bool); m[np.unique(pi)] = True
    return m


def viterbi(U, O, ds):
    K, M = U.shape
    pair = W_SLOPE * ((O[:, None] - O[None, :]) / ds) ** 2
    cost = U[0].copy(); back = np.zeros((K, M), int)
    for k in range(1, K):
        tot = cost[:, None] + pair
        back[k] = np.argmin(tot, 0)
        cost = tot[back[k], np.arange(M)] + U[k]
    path = np.zeros(K, int); path[-1] = int(np.argmin(cost))
    for k in range(K - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


def snap_road(r, k, all_lines, obs, pref, can_narrow, min_w):
    line = road_line(r); w0 = float(r.get('width_m') or 6)
    if line.length < 4:
        return None
    orig = np.asarray(r['points'], float)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(orig[:, :2], axis=0), axis=1))])
    grid = np.arange(0, line.length, STATION_M)
    grid = grid[np.min(np.abs(grid[:, None] - cum[None, :]), axis=1) > 0.3] if len(grid) else grid
    s = np.unique(np.concatenate([grid, cum]))
    is_vertex = np.isin(s, cum)
    P = np.array([line.interpolate(x).coords[0] for x in s]); N = right_normals(line, s)
    O = np.arange(-ROAD_MAX_SHIFT_M, ROAD_MAX_SHIFT_M + 1e-9, OFFSET_STEP_M); mid = len(O) // 2
    Q = P[:, None, :] + O[None, :, None] * N[:, None, :]
    C = obs.clearance(Q.reshape(-1, 2)).reshape(len(s), len(O))
    fixed = anchors(None, all_lines, k, s, line)
    pref_n = np.clip(np.einsum('ij,ij->i', pref(P), N), -ROAD_MAX_SHIFT_M, ROAD_MAX_SHIFT_M)

    def solve(w):
        need = w / 2 + CLEAR_M
        pen = W_CONFLICT * np.maximum(0, need - C) ** 2
        hit0 = pen[:, mid] > 0
        if not hit0.any():
            return None, 0, 0.0
        near = np.zeros(len(s), bool)
        for i in np.flatnonzero(hit0):
            near |= np.abs(s - s[i]) <= 20
        prior = np.where(near[:, None], W_PRIOR * (O[None, :] - pref_n[:, None]) ** 2, W_PRIOR * O[None, :] ** 2)
        U = pen + prior
        U[fixed] = np.where(np.arange(len(O))[None, :] == mid, U[fixed], np.inf)
        path = viterbi(U, O, max(STATION_M, 1e-3))
        o = O[path]
        resid = int((C[np.arange(len(s)), path] < need - 0.05).sum())
        return o, resid, float(pen[:, mid].sum())
    o, resid, before = solve(w0)
    if o is None:
        return None
    blocked0 = int((C[:, mid] < w0 / 2 + CLEAR_M - 0.05).sum())
    best = (o, resid, w0)
    if resid and can_narrow:
        for w in np.arange(w0 - 0.5, min_w - 1e-9, -0.5):
            o2, r2, _ = solve(w)
            if o2 is None:
                best = (np.zeros(len(s)), 0, w); break
            if r2 < best[1]:               # strictly fewer blocked stations (ties keep the wider carriageway)
                best = (o2, r2, w)
            if r2 == 0:
                break
    o, resid, w = best
    if resid >= blocked0:
        return None
    # original vertices with offset 0 keep their exact coordinates (junction nodes shared with other ways stay shared);
    # unshifted intermediate stations are dropped
    vidx = {float(c): i for i, c in enumerate(cum)}
    out_pts = []
    for i, (p, n, oi) in enumerate(zip(P, N, o)):
        if abs(oi) < 1e-9:
            if is_vertex[i]:
                q = orig[vidx[float(s[i])]]
                out_pts.append([float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 0.0])
            elif (i > 0 and abs(o[i - 1]) > 1e-9) or (i + 1 < len(o) and abs(o[i + 1]) > 1e-9):
                out_pts.append([round(float(p[0]), 3), round(float(p[1]), 3), 0.0])
        else:
            out_pts.append([round(float(p[0] + oi * n[0]), 3), round(float(p[1] + oi * n[1]), 3), 0.0])
    return dict(points=out_pts, width_m=round(float(w), 2),
                from_width_m=w0, max_offset_m=round(float(np.abs(o).max()), 2),
                shifted_m=round(float(STATION_M * (np.abs(o) > 0.05).sum()), 1),
                conflict_stations_before=blocked0, conflict_stations_after=resid,
                narrowed=bool(w < w0 - 1e-6))


# --------------------------------------------------------------------------------------------------------- buildings
def carriageways(roads):
    return [road_line(r).buffer(float(r.get('width_m') or 6) / 2 + CLEAR_M, cap_style='flat') for r in roads]


def translate_poly(p, v):
    return shapely.affinity.translate(p, float(v[0]), float(v[1]))


def move_search(polys, obs, carr_tree, carr, pref_v, exclude):
    """Smallest translation (<= BUILDING_MAX_SHIFT_M) of the polygon set clearing all carriageways w/o new overlaps."""
    dirs = [np.array([math.cos(a), math.sin(a)]) for a in np.radians(np.arange(0, 360, 15))]
    others_idx = set()
    for p in polys:
        others_idx |= set(obs.tree.query(p.buffer(BUILDING_MAX_SHIFT_M + 0.5)).tolist())
    others_idx -= set(exclude)
    others = [obs.polys[i] for i in others_idx]
    base_overlap = sum(p.intersection(o).area for p in polys for o in others)
    best = None
    for mag in np.arange(OFFSET_STEP_M, BUILDING_MAX_SHIFT_M + 1e-9, OFFSET_STEP_M):
        for d in dirs:
            v = d * mag
            moved = [translate_poly(p, v) for p in polys]
            ok = True
            for m_ in moved:
                for ci in carr_tree.query(m_, predicate='intersects'):
                    if m_.intersection(carr[ci]).area > 0.05:
                        ok = False; break
                if not ok:
                    break
            if not ok:
                continue
            ov = sum(m_.intersection(o).area for m_ in moved for o in others)
            if ov > base_overlap + 0.5:
                continue
            cost = mag + 0.2 * float(np.linalg.norm(v - pref_v))
            if best is None or cost < best[0]:
                best = (cost, v)
        if best is not None:
            return best[1]
    return None


def attached_group(obs, i, limit=GROUP_MAX):
    group = [i]; seen = {i}; q = [i]
    while q:
        j = q.pop()
        for k in obs.tree.query(obs.polys[j].buffer(0.3)):
            k = int(k)
            if k in seen or obs.items[k]['area'] > MOVE_MAX_AREA_M2 or obs.items[k]['relation']:
                continue
            seen.add(k); group.append(k); q.append(k)
            if len(group) > limit:
                return None
    return group


def road_evidence(img, poly, road_poly, nearby_roofs):
    """True when the imagery under `poly` looks like this road's own surface rather than nearby roofs."""
    under = img.colours(poly)
    road = img.colours(road_poly.difference(poly.buffer(2.0)))
    roofs = np.concatenate([img.colours(p) for p in nearby_roofs]) if nearby_roofs else np.zeros((0, 3))
    if len(under) < 20 or len(road) < 50 or len(roofs) < 50:
        return False, None
    mu = np.median(under, 0); dr = float(np.linalg.norm(mu - np.median(road, 0))); df = float(np.linalg.norm(mu - np.median(roofs, 0)))
    return dr < 0.6 * df, dict(to_road=round(dr, 3), to_roofs=round(df, 3))


# ---------------------------------------------------------------------------------------------------------- conflicts
def conflicts(roads, obs, slack=0.0):
    out = []
    for ri, r in enumerate(roads):
        L = road_line(r); w = float(r.get('width_m') or 6)
        carr = L.buffer(w / 2 + slack, cap_style='flat')
        for bi in obs.tree.query(carr, predicate='intersects') if obs.tree is not None else []:
            P = obs.polys[bi]; inter = P.intersection(carr).area
            if inter < 1.0:
                continue
            inner = P.buffer(-0.5)
            through = 0.0 if inner.is_empty else L.intersection(inner).length
            share = P.intersection(L.buffer(w / 2, cap_style='flat')).area / P.area
            kind = 'over_road' if share >= 0.5 else 'road_through' if through >= 3 else 'edge'
            depth = w / 2 - P.distance(L) if through == 0 else None
            out.append(dict(road=r['id'], building=obs.items[bi]['id'], bi=int(bi), ri=ri, kind=kind,
                            overlap_m2=round(inter, 1), centreline_inside_m=round(through, 1), share=round(share, 2),
                            intrusion_m=None if depth is None else round(depth, 2), width_m=w,
                            highway=(r.get('tags') or {}).get('highway')))
    return out


def summarize(conf):
    return dict(pairs=len(conf), buildings=len({c['building'] for c in conf}),
                overlap_m2=round(sum(c['overlap_m2'] for c in conf), 1),
                centreline_inside_m=round(sum(c['centreline_inside_m'] for c in conf), 1),
                by_kind={k: sum(1 for c in conf if c['kind'] == k) for k in ('over_road', 'road_through', 'edge')})


# --------------------------------------------------------------------------------------------------------------- plan
def plan(scene):
    roads_all = scene.get('roads') or []
    roads = [r for r in roads_all if traffic_eligible(r) and len(r.get('points') or []) >= 2]
    t = scene['terrain']; ext = (t['west_m'], t['east_m'], t['south_m'], t['north_m'])
    obs = Obstacles(scene)
    out = dict(version=VERSION, enabled=True, source='tools/osm_align_v1.py', inputs_sha256=inputs_fingerprint(scene),
               params=dict(station_m=STATION_M, road_max_shift_m=ROAD_MAX_SHIFT_M, building_max_shift_m=BUILDING_MAX_SHIFT_M,
                           clear_m=CLEAR_M, min_lane_m=MIN_LANE_M, move_max_area_m2=MOVE_MAX_AREA_M2, drop_share=DROP_SHARE,
                           hires_px_m=HIRES_PX_M),
               roads={}, buildings={}, dropped={}, unresolved=[])
    before = conflicts(roads, obs)
    out['diagnosis'] = dict(before=summarize(before), examples=sorted(before, key=lambda c: -c['overlap_m2'])[:60])
    if obs.tree is None or not roads:
        out['diagnosis']['after'] = out['diagnosis']['before']
        return out
    # ---- registration
    R = canyon_stations(roads, obs)
    Tg, neff, eig, m0, m1 = fit_translation(R)
    rel = relative_field(R, ext)
    img = Imagery(scene)
    reg = dict(relative=dict(stations=int(len(R)), scene_T_m=[round(float(v), 2) for v in Tg], orientation_share=round(eig, 3),
                             median_offcentre_m=round(m0, 2), median_residual_m=round(m1, 2), field=rel.summary(),
                             method='street-canyon centring c = T.n, kernel-weighted Huber ridge LSQ'),
               imagery=dict(native_px_m=round(float(getattr(img, 'native_px', float('nan'))), 3) if hasattr(img, 'native_px') else None,
                            used=False))
    absf = None
    if img.ok:
        absf, info = absolute_field(img, obs, scene, ext)
        reg['imagery'].update(info)
        if not info.get('used'):
            absf = None
    if absf is not None:
        road_pref = lambda xy: rel.at(xy) + absf.at(xy)      # noqa: E731  roads -> imagery
        bld_pref = lambda xy: absf.at(xy)                    # noqa: E731  buildings -> imagery
        reg['fix_directions'] = 'imagery: roads by T + db, buildings by db'
    else:
        road_pref = rel.at
        bld_pref = lambda xy: -rel.at(xy)                    # noqa: E731
        reg['fix_directions'] = 'relative only: roads by T (corridor centre), buildings by -T'
    out['registration'] = reg
    # ---- roads
    lines_all = [road_line(r) for r in roads_all if len(r.get('points') or []) >= 2 and (r.get('tags') or {}).get('highway')
                 not in ('footway', 'path', 'steps', 'cycleway', 'bridleway', 'corridor', 'track')]
    ids_all = [r['id'] for r in roads_all if len(r.get('points') or []) >= 2 and (r.get('tags') or {}).get('highway')
               not in ('footway', 'path', 'steps', 'cycleway', 'bridleway', 'corridor', 'track')]
    hit_roads = sorted({c['ri'] for c in before})
    aligned = [copy.deepcopy(r) for r in roads]
    conv = dict(driving_side='right', centre_colour='white')
    for ri in hit_roads:
        r = roads[ri]; tg = r.get('tags') or {}
        L = lane_layout(r, conv)
        n = L['forward'] + L['backward'] + L['centre']
        can_narrow = tg.get('width') is None and tg.get('est_width') is None and CLASS_RANK.get(tg.get('highway'), 9) <= 5 \
            and not str(tg.get('highway', '')).endswith('_link')
        k = ids_all.index(r['id']) if r['id'] in ids_all else -1
        res = snap_road(r, k, lines_all, obs, road_pref, can_narrow, max(n * MIN_LANE_M, 3.0))
        if res:
            out['roads'][r['id']] = dict(res, highway=tg.get('highway'))
            aligned[ri]['points'] = res['points']; aligned[ri]['width_m'] = res['width_m']
    # ---- buildings on the (aligned) carriageways
    carr = carriageways(aligned); carr_tree = shapely.STRtree(carr)
    mid_conf = conflicts(aligned, obs, CLEAR_M)
    order = sorted({c['bi'] for c in mid_conf}, key=lambda bi: -sum(c['overlap_m2'] for c in mid_conf if c['bi'] == bi))
    for bi in order:
        it = obs.items[bi]
        if it['id'] in out['buildings']:
            continue
        # still conflicting? (an earlier group move may have fixed it)
        if not any(obs.polys[bi].intersection(carr[ci]).area > 0.05 for ci in carr_tree.query(obs.polys[bi], predicate='intersects')):
            continue
        c = obs.polys[bi].centroid
        pv = np.clip(bld_pref(np.array([[c.x, c.y]]))[0], -BUILDING_MAX_SHIFT_M, BUILDING_MAX_SHIFT_M)
        v = None; group = [bi]; how = 'single'
        if it['area'] <= MOVE_MAX_AREA_M2 and not it['relation'] and not it['floating']:
            v = move_search([obs.polys[bi]], obs, carr_tree, carr, pv, [bi])
            if v is None:
                g = attached_group(obs, bi)
                if g and len(g) > 1:
                    v = move_search([obs.polys[j] for j in g], obs, carr_tree, carr, pv, g)
                    group, how = g, 'attached_group'
        if v is not None:
            for j in group:
                obs.items[j]['poly'] = translate_poly(obs.items[j]['poly'], v)
                out['buildings'][obs.items[j]['id']] = dict(offset_m=[round(float(v[0]), 3), round(float(v[1]), 3)],
                                                            shift_m=round(float(np.linalg.norm(v)), 2), how=how,
                                                            preferred_m=[round(float(x), 2) for x in pv])
            obs.rebuild()
            continue
        # cannot move: drop only on imagery evidence of road
        share = max((obs.polys[bi].intersection(road_line(aligned[ci]).buffer(float(aligned[ci].get('width_m') or 6) / 2, cap_style='flat')).area
                     / it['area'] for ci in carr_tree.query(obs.polys[bi], predicate='intersects')), default=0.0)
        rec = dict(id=it['id'], share_on_carriageway=round(share, 2), area_m2=round(it['area'], 1),
                   reason='too large / relation piece' if it['area'] > MOVE_MAX_AREA_M2 or it['relation'] else 'no clear position within %.1f m' % BUILDING_MAX_SHIFT_M)
        if share >= DROP_SHARE and img.ok:
            ci = max(carr_tree.query(obs.polys[bi], predicate='intersects'), key=lambda ci: obs.polys[bi].intersection(carr[ci]).area)
            near = [obs.polys[j] for j in obs.tree.query(obs.polys[bi].buffer(30)) if j != bi][:30]
            road_like, ev = road_evidence(img, obs.polys[bi], carr[ci], near)
            rec['imagery'] = ev
            if road_like:
                out['dropped'][it['id']] = dict(rec, reason='imagery shows road surface under the outline')
                obs.items[bi]['poly'] = Polygon()     # no longer an obstacle
                obs.rebuild(); continue
        elif share >= DROP_SHARE:
            rec['imagery'] = 'coarser than %.1f m/px: no road/roof evidence, building kept' % HIRES_PX_M
        out['unresolved'].append(rec)
    after = conflicts(aligned, obs)
    out['diagnosis']['after'] = summarize(after)
    out['diagnosis']['after_examples'] = sorted(after, key=lambda c: -c['overlap_m2'])[:40]
    out['summary'] = dict(roads_aligned=len(out['roads']), roads_narrowed=sum(1 for v in out['roads'].values() if v['narrowed']),
                          buildings_moved=len(out['buildings']), buildings_dropped=len(out['dropped']), unresolved=len(out['unresolved']),
                          road_max_offset_m=max([v['max_offset_m'] for v in out['roads'].values()], default=0.0),
                          building_max_shift_m=max([v['shift_m'] for v in out['buildings'].values()], default=0.0))
    return out


# -------------------------------------------------------------------------------------------------------------- apply
def _translate(o, v):
    if isinstance(o, dict):
        for k, x in o.items():
            if k in TRANSLATE_KEYS and isinstance(x, list):
                if x and isinstance(x[0], (int, float)):
                    if len(x) >= 2:
                        x[0] = round(float(x[0]) + v[0], 4); x[1] = round(float(x[1]) + v[1], 4)
                else:
                    for q in x:
                        if isinstance(q, list) and len(q) >= 2 and isinstance(q[0], (int, float)):
                            q[0] = round(float(q[0]) + v[0], 4); q[1] = round(float(q[1]) + v[1], 4)
                        else:
                            _translate(q, v)
            else:
                _translate(x, v)
    elif isinstance(o, list):
        for q in o:
            _translate(q, v)


def apply(scene, p):
    """Apply an osm_align_v1 plan to a (derived) scene in place; returns an audit."""
    from buildings_v5 import Terrain
    terr = Terrain(scene)
    audit = dict(roads=0, buildings=0, dropped=0, missing=0)
    by_id = {r.get('id'): r for r in scene.get('roads') or []}
    for rid, rec in (p.get('roads') or {}).items():
        r = by_id.get(rid)
        if r is None:
            audit['missing'] += 1; continue
        r['align_v1'] = dict(version=VERSION, from_points_sha256=sha(r['points']), from_width_m=r.get('width_m'),
                             max_offset_m=rec['max_offset_m'], narrowed=rec['narrowed'], source='tools/osm_align_v1.py')
        r['points'] = copy.deepcopy(rec['points']); r['width_m'] = rec['width_m']
        if rec['narrowed']:
            r['width_source'] = 'osm_align_v1: untagged carriageway narrowed to the building corridor'
        audit['roads'] += 1
    keep = []
    for b in scene.get('buildings') or []:
        bid = b.get('id')
        if bid in (p.get('dropped') or {}):
            audit['dropped'] += 1; continue
        rec = (p.get('buildings') or {}).get(bid)
        if rec:
            v = rec['offset_m']
            ring_old = [q[:2] for q in b['footprint']]
            legacy_old = float(terr.bilinear(ring_old).max())
            _translate(b, v)
            legacy_new = float(terr.bilinear([q[:2] for q in b['footprint']]).max())
            d = legacy_new - legacy_old
            for rec_ in [b] + list((b.get('massing_v1') or {}).get('parts') or []):
                pl = rec_.get('placement_v5')
                if isinstance(pl, dict) and 'base_drop_m' in pl:
                    pl['base_drop_m'] = round(float(pl['base_drop_m']) + d, 3)
                    if 'legacy_base_m' in pl:
                        pl['legacy_base_m'] = round(float(pl['legacy_base_m']) + d, 3)
            b['align_v1'] = dict(version=VERSION, offset_m=v, how=rec.get('how'), base_kept=True, source='tools/osm_align_v1.py')
            audit['buildings'] += 1
        keep.append(b)
    scene['buildings'] = keep
    return audit


def clear_dependents(scene):
    """After alignment (roads moved / narrowed, buildings moved): core canopy trees whose trunk now stands on a traffic
    carriageway (+0.5 m) or inside a building, and street lights inside a building, are removed. Canopy groups get new
    content-addressed binaries (the parent's files are untouched). Returns an audit; mutates scene in place."""
    roads = [r for r in scene.get('roads') or [] if traffic_eligible(r) and len(r.get('points') or []) >= 2]
    carr = [road_line(r).buffer(float(r.get('width_m') or 6) / 2 + 0.5, cap_style='flat') for r in roads]
    blds = [p for p in (bs.footprint(b) for b in scene.get('buildings') or [] if not bs.is_open(b)) if p is not None]
    blds = [p.buffer(-0.3) for p in blds]
    blds = [p for p in blds if not p.is_empty]
    obstacles = carr + blds
    if not obstacles:
        return dict(trees_removed=0, lights_removed=0)
    tree = shapely.STRtree(obstacles)
    audit = dict(trees_removed=0, lights_removed=0, groups_rewritten=0)
    ct = scene.get('canopy_trees_v1') or {}
    for g in ct.get('groups') or []:
        if g.get('band') != 'core' or not (ROOT / g['file']).exists():
            continue
        a = np.frombuffer((ROOT / g['file']).read_bytes(), '<f4').reshape(-1, int(g['stride']))
        pts = shapely.points(a[:, :2].astype(float))
        hit = np.zeros(len(a), bool)
        pi, _ = tree.query(pts, predicate='intersects')
        hit[pi] = True
        if not hit.any():
            continue
        keep = a[~hit]
        data = keep.astype('<f4').tobytes()
        digest = hashlib.sha256(data).hexdigest()
        dst = Path(g['file']).with_name(digest[:20] + '.bin')
        (ROOT / dst).write_bytes(data)
        audit['trees_removed'] += int(hit.sum()); audit['groups_rewritten'] += 1
        g['file'] = dst.as_posix(); g['sha256'] = digest; g['count'] = int(len(keep))
    sl = scene.get('street_lighting') or {}
    fx = sl.get('fixtures') or []
    if fx and blds:
        bt = shapely.STRtree(blds)
        keep = []
        for f in fx:
            p = Point(f['position'][:2])
            if len(bt.query(p, predicate='intersects')):
                audit['lights_removed'] += 1
            else:
                keep.append(f)
        sl['fixtures'] = keep
    return audit


def plan_for(scene):
    """The stored plan when it matches the scene's current roads/buildings, else a fresh one (None if not opted in)."""
    p = scene.get('osm_align_v1')
    if not isinstance(p, dict) or not p.get('enabled') or os.environ.get('TT_OSM_ALIGN', '1') == '0':
        return None
    if p.get('inputs_sha256') == inputs_fingerprint(scene) and p.get('version') == VERSION:
        return p
    log('stored plan is stale (roads/buildings changed): re-planning')
    return plan(scene)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenes', nargs='+', type=Path)
    ap.add_argument('--write', action='store_true', help='store the plan as osm_align_v1 in the scene (opt-in for lanes)')
    a = ap.parse_args()
    from scene_io_v1 import update_scene_keys
    for path in a.scenes:
        scene = json.loads(path.read_text(encoding='utf-8'))
        p = plan(scene)
        rep = ROOT / 'reports' / 'osm_align_v1' / f'{path.stem}.json'
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(json.dumps(p, indent=1), encoding='utf-8')
        log(path.name, json.dumps(dict(before=p['diagnosis']['before'], after=p['diagnosis'].get('after'), summary=p.get('summary'),
                                       registration={k: v for k, v in (p.get('registration') or {}).items() if k != 'relative'} |
                                       {'relative_T': (p.get('registration') or {}).get('relative', {}).get('scene_T_m')})))
        if a.write:
            # only this key; the plan is bound to the roads/buildings fingerprint it was derived from
            update_scene_keys(path, {'osm_align_v1': p}, expect={'roads': scene.get('roads'), 'buildings': scene.get('buildings')})


if __name__ == '__main__':
    import shapely.affinity  # noqa: F401
    main()
