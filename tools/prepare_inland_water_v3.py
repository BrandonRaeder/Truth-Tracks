"""MIT. Inland water v3 for derived *_classes_v3 scenes: shaped banks, sloped rivers, inferred stream widths, shore sedge
and context-ring lakes. Display only; key `inland_water_v3`, files under data/rasters/inland_water_v3/ (sha256-checked
natively by Source/TruthTracks/TruthInlandWaterV3.cpp). Parents, `terrain.heights_m` and `inland_water` stay unchanged.

Why: inland_water v2 (tools/prepare_inland_water_v2.py) puts a plane at a shore-percentile level on a 30 m DSM. Terrain
triangles that cross the mapped shore interpolate from bank nodes metres above the plane, so the DSM hides part of every
small pond, a river becomes 0.25 m planar terraces (the native validator wants one plane per `inland_water` body),
waterway centre lines without a width tag are dropped, and lakes in the 10 km context ring are photographs on land.

1. Banks. Every runtime-terrain quad that touches mapped water or lies within BANK_M of its shore gets a regular
   ~SUB_M sub-grid with explicit heights (`banks` file): with s = signed distance to the mapped shoreline (negative in
   the water) and L = the local water level, the bed is L + 0.03 - depth(s) and the bank min(DSM, L + 0.03 +
   BANK_SLOPE s) blended back to the DSM by BANK_M (a DSM below the water next to the shore is raised to a low lip, at
   most RAISE_MAX). The water edge therefore sits on the OSM shoreline. Edges shared with unpatched rendered quads and
   the terrain border keep the DSM exactly; buildings and road corridors outside the water keep it too. The native
   runtime terrain swaps these quads, and RenderedTerrainHeight returns the shaped height (grass, shrubs, trees).
2. Sloped rivers. River bodies that v2 split into terraces (`terrace_of`) and waterway centre lines get one smooth
   surface: shore (area rivers) or channel-floor (centre lines) samples projected on the OSM flow line (or the polygon's
   main axis), binned, made non-increasing downstream (pool-adjacent violators) and Gaussian-smoothed. The native side
   hides the replaced terrace bodies (`replaces_bodies`). Same M_InlandWater material and wave model as the lakes.
3. Width of centre-line waterways without a width tag: class prior (river / canal / stream / brook / ditch / drain)
   x a Strahler-order factor from the extract's waterway network (endpoint topology, ways point downstream), raised to
   the water width measured across the line in ESA WorldCover class 80 / Sentinel-2 SCL water when they resolve it.
   Intermittent, tunnelled/culverted and underground ways are skipped.
4. Wet shore band: overlay mesh (M_WetBankV1, modulate blend, tools/author_wet_bank_v1.py) on the shaped bank from
   the waterline to WET_M m, wetness 1 at the waterline (irregular noisy wet line in the material).
   Shore vegetation: wetland sedge clumps (opaque v2 meshes) in the -0.6..3.5 m band of the shore where the surface
   classes say vegetated / soil / wetland ground (not paved, rock, sand, snow), coloured by the local imagery tint
   through the grass stand model (tools/grass_stand_v3.py), z on the shaped bank.
5. Context lakes: Sentinel-2 SCL water (class 6, the context imagery's own classification) plus WorldCover class 80
   inside the feature radius, cleaned and polygonised; level from the context land mesh (curvature removed: the
   Copernicus DSM flattens lakes) unless the lake touches a core body (then the core level); long sloping components
   get a smooth level field like rivers. Meshes on the context lattice, curvature re-applied like the land mesh.

Usage: prepare_inland_water_v3.py <scene_name_or_path> [--dry-run] [--preview out.png]
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shapely  # noqa: E402
from shapely.geometry import LineString, Polygon, box  # noqa: E402
from shapely.ops import linemerge, unary_union  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path('data/rasters/inland_water_v3')
SCHEMA = 1
CLEARANCE_M = 0.05
SHORE_LIP_M = 0.03         # bank height at the mapped shoreline above the water level
BANK_M = 12.0              # bank shaping band outside the water
BANK_SLOPE = 0.35          # rise per metre away from the shore (then blended to the DSM)
RAISE_MAX = 1.2            # largest lift of a DSM that lies below the water next to the shore
LOWER_MAX_OUT = 3.0        # largest cut into the DSM outside the water (x2 at the waterline; cliffs / DSM canopy stay)
DEPTH_MAX = 3.0            # display bed depth below the water level
JUNCTION_M = 60.0          # river levels blend to an adjoining standing body's level over this distance
CTX_FREEBOARD_M = 0.3      # context lakes sit this far above the flattened 60 m land lattice (no z-fight)
SUB_M = 2.0                # bank sub-grid spacing
# (base width m, factor per Strahler order above 1, cap m)
WIDTH_PRIOR = {'river': (12.0, 1.4, 80.0), 'canal': (8.0, 1.25, 40.0), 'stream': (2.5, 1.6, 12.0),
               'brook': (2.0, 1.5, 6.0), 'ditch': (1.2, 1.3, 3.0), 'drain': (1.5, 1.3, 4.0)}
SEDGE_MESHES = ['/Game/Vegetation/OpaqueV2/grass_wetland_sedge/SM_gb2_wetland_sedge_%s.SM_gb2_wetland_sedge_%s' % (k, k)
                for k in 'abcde']
SEDGE_SPACING_M = 0.85
WET_M = 1.8                # wet shore band width above the waterline
CTX_MIN_AREA_M2 = 5000.0
CTX_MAX_VERTICES = 600000


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_blob(name, blob):
    h = sha_bytes(blob); path = OUT_DIR / f'{name}_{h[:16]}.bin'
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True); (ROOT / path).write_bytes(blob)
    return dict(file=path.as_posix(), sha256=h, bytes=len(blob))


def ttc1(vertices, faces, fade):
    v = np.asarray(vertices, np.float64); f = np.asarray(faces, np.uint32)
    if not np.isfinite(v).all():
        raise ValueError('inland_water_v3: nonfinite vertex')
    return struct.pack('<4sIII', b'TTC1', 1, len(v), f.size) + np.column_stack((v, np.clip(fade, 0, 1))).astype('<f4').tobytes() + f.astype('<u4').tobytes()


# ------------------------------------------------------------------ helpers
def pav_decreasing(y, w):
    """Weighted pool-adjacent-violators: best non-increasing fit."""
    blocks = []  # [mean, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, c2 = blocks.pop(); m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([np.full(c, m) for m, _, c in blocks])


def flow_profile(t, z, step, direction=None, pct=30, sigma_m=None):
    """Binned low percentile of z along t, non-increasing downstream (direction +1: t increases downstream; None: pick
    the better monotone fit), Gaussian smoothed. Returns (bin centres, level, direction)."""
    lo, hi = float(t.min()), float(t.max())
    nb = max(1, int(math.ceil((hi - lo) / step)))
    idx = np.clip(((t - lo) / step).astype(int), 0, nb - 1)
    centres, vals, wts = [], [], []
    for b in range(nb):
        m = idx == b
        if m.sum() >= 2:
            centres.append(lo + (b + .5) * step); vals.append(float(np.percentile(z[m], pct))); wts.append(float(m.sum()))
    if not centres:
        return np.array([lo, hi]), np.full(2, float(np.percentile(z, pct))), direction or 1
    c, v, w = np.array(centres), np.array(vals), np.array(wts)
    fits = {}
    for d in ([direction] if direction else [1, -1]):
        fit = pav_decreasing(v[::d], w[::d])[::d]
        fits[d] = (float((w * (fit - v) ** 2).sum()), fit)
    d = min(fits, key=lambda k: fits[k][0]); fit = fits[d][1]
    if len(c) > 2:
        s = (sigma_m or 2 * step) / step
        fit = ndimage.gaussian_filter1d(fit, s, mode='nearest')
        fit = (np.minimum.accumulate(fit[::d]))[::d]
    return c, fit, d


def axis_param(poly, guides):
    """Flow line for a river polygon: the longest merged OSM waterway inside it, else its main (PCA) axis."""
    inside = [g.intersection(poly.buffer(5)) for g in guides]
    inside = [g for g in inside if not g.is_empty and g.length > 20]
    if inside:
        u = unary_union(inside)
        merged = linemerge(u) if u.geom_type == 'MultiLineString' else u
        parts = list(shapely.get_parts(merged))
        best = max(parts, key=lambda g: g.length)
        if best.geom_type == 'LineString' and best.length > 0.3 * math.sqrt(poly.area):
            return best, 1
    xy = np.asarray(poly.exterior.coords)[:, :2]; c = xy.mean(0)
    u, s, vt = np.linalg.svd(xy - c, full_matrices=False); a = vt[0]
    t = (xy - c) @ a
    return LineString([c + a * (t.min() - 10), c + a * (t.max() + 10)]), None


def triangle_heights(t, xy):
    from prepare_inland_water_v2 import triangle_heights as th
    return th(t, np.asarray(xy, float))


# ------------------------------------------------------------------ waterway network
def waterway_lines(raw, origin):
    from prepare_scene import local_point
    out = []
    for e in raw['elements']:
        tags = e.get('tags', {})
        if e['type'] != 'way' or tags.get('waterway') not in WIDTH_PRIOR or len(e.get('geometry', [])) < 2:
            continue
        line = LineString([local_point(p['lat'], p['lon'], origin['latitude'], origin['longitude'], digits=None)[:2] for p in e['geometry']])
        out.append(dict(id='osm_way_%s' % e['id'], tags=tags, line=line))
    return out


def strahler(lines):
    """Strahler order per way from endpoint topology (OSM waterways point downstream)."""
    key = lambda p: (round(p[0], 1), round(p[1], 1))
    starts = {}
    vertex_owner = {}
    for i, l in enumerate(lines):
        cs = list(l['line'].coords)
        starts.setdefault(key(cs[0]), []).append(i)
        for p in cs:
            vertex_owner.setdefault(key(p), set()).add(i)
    down = {}
    for i, l in enumerate(lines):
        end = key(list(l['line'].coords)[-1])
        tgt = [j for j in vertex_owner.get(end, ()) if j != i and key(list(lines[j]['line'].coords)[-1]) != end]
        if tgt:
            down[i] = tgt[0]
    inflow = {}
    for i, j in down.items():
        inflow.setdefault(j, []).append(i)
    order = {}

    def get(i, depth=0):
        if i in order:
            return order[i]
        if depth > 200:
            return 1
        ups = [get(j, depth + 1) for j in inflow.get(i, [])]
        if not ups:
            o = 1
        else:
            m = max(ups); o = m + 1 if ups.count(m) >= 2 else m
        order[i] = o
        return o
    for i in range(len(lines)):
        get(i)
    return order


class Categorical:
    def __init__(self, path, extent):
        self.a = np.asarray(Image.open(ROOT / path)); self.e = extent

    def at(self, xy):
        h, w = self.a.shape[:2]; e = self.e
        x = np.floor((xy[:, 0] - e['west_m']) / (e['east_m'] - e['west_m']) * w).astype(int)
        y = np.floor((e['north_m'] - xy[:, 1]) / (e['north_m'] - e['south_m']) * h).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        v = self.a[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        return np.where(ok, v, 0)


def water_sources(scene):
    """Observed open-water evidence around the core: WorldCover class 80 and Sentinel-2 SCL water (class 6)."""
    out = []
    lc = scene.get('landcover_raster')
    if lc and (ROOT / lc['file']).exists():
        out.append((Categorical(lc['file'], lc), 80))
    t = scene['terrain']; src = (t.get('imagery_source') or {}).get('scene_classification') or {}
    if src.get('file') and t.get('imagery_extent_m') and (ROOT / src['file']).exists():
        out.append((Categorical(src['file'], t['imagery_extent_m']), 6))
    return out


def measured_width(line, sources, prior):
    """Median observed water run across the line (centre within 8 m), sampled every 20 m; None when unresolved."""
    if not sources or line.length < 20:
        return None, 0.0
    ts = np.arange(10, line.length - 5, 20.0)
    widths, hits = [], 0
    off = np.arange(-120, 120.1, 5.0)
    for t in ts:
        p = np.asarray(line.interpolate(t).coords[0][:2]); q = np.asarray(line.interpolate(min(line.length, t + 2)).coords[0][:2])
        d = q - p; n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        nrm = np.array([-d[1], d[0]]) / n
        pts = p[None, :] + off[:, None] * nrm[None, :]
        wet = np.zeros(len(off), bool)
        for cat, cls in sources:
            wet |= cat.at(pts) == cls
        c = len(off) // 2
        near = [i for i in range(c - 2, c + 3) if wet[i]]
        if not near:
            continue
        i0 = i1 = near[0]
        while i0 > 0 and wet[i0 - 1]:
            i0 -= 1
        while i1 < len(off) - 1 and wet[i1 + 1]:
            i1 += 1
        if i0 == 0 or i1 == len(off) - 1:
            continue  # open water wider than the probe: a lake, not this channel
        hits += 1; widths.append((i1 - i0 + 1) * 5.0)
    share = hits / max(1, len(ts))
    if share < 0.5 or not widths:
        return None, share
    return float(np.median(widths)), share


# ------------------------------------------------------------------ main preparation
class Body:
    def __init__(self, ident, poly, kind, level_fn, shore, replaces=(), source=''):
        self.id, self.poly, self.kind, self.level, self.shore, self.replaces, self.source = ident, poly, kind, level_fn, shore, list(replaces), source


def shore_of(water, domain):
    s = water.boundary.difference(domain.boundary.buffer(0.5))
    return s if not s.is_empty else water.boundary


def level_from_profile(axis, centres, fit):
    def fn(xy):
        tt = shapely.line_locate_point(axis, shapely.points(np.asarray(xy)[:, :2]))
        return np.interp(tt, centres, fit)
    return fn


def core_bodies(scene, raw, rendered, domain, notes):
    from prepare_inland_water_v2 import level_field
    iw = scene.get('inland_water') or {}
    lines = waterway_lines(raw, scene['origin'])
    guides = [l['line'] for l in lines]
    groups = {}
    for b in iw.get('bodies', []):
        groups.setdefault(b.get('terrace_of', b['id']), []).append(b)
    bodies = []
    for ident, parts in groups.items():
        b0 = parts[0]
        poly = unary_union([Polygon([p[:2] for p in r['exterior']], [[p[:2] for p in h] for h in r['holes']]) for r in b0['regions']]).buffer(0)
        if poly.is_empty:
            continue
        shore = shore_of(poly, domain)
        terraced = len(parts) > 1 or 'terrace_of' in b0
        if b0.get('water_kind') == 'river' and terraced:
            n = max(8, int(shore.length / 3))
            pts = np.asarray([shore.interpolate(i / (n - 1), normalized=True).coords[0][:2] for i in range(n)])
            z = triangle_heights(rendered, pts)
            axis, direction = axis_param(poly, guides)
            t = shapely.line_locate_point(axis, shapely.points(pts))
            centres, fit, d = flow_profile(t, z, 30.0, direction, pct=30, sigma_m=60.0)
            bodies.append(Body(ident, poly, 'river', level_from_profile(axis, centres, fit), shore, [p['id'] for p in parts], 'inland_water_v2_terraces'))
            notes.append({'id': ident, 'surface': 'sloped (replaces %d terraces)' % len(parts), 'level_m': [round(float(fit.min()), 3), round(float(fit.max()), 3)],
                          'flow_axis': 'osm_waterway' if direction else 'polygon_main_axis'})
        else:
            lvl = float(b0['water_level_local_m']) - float(b0.get('render_surface_offset_m', CLEARANCE_M))
            bodies.append(Body(ident, poly, b0.get('water_kind', 'standing'), (lambda xy, v=lvl: np.full(len(xy), v)), shore, [], 'inland_water_plane'))
    return junctions(bodies), lines


def junctions(bodies):
    """A river meeting a standing body takes that body's level at the junction (blended over JUNCTION_M): a lake and the
    river flowing into or out of it share one surface where they touch."""
    standing = [b for b in bodies if b.kind != 'river']
    for b in bodies:
        if b.kind != 'river':
            continue
        near = [o for o in standing if o.poly.distance(b.poly) < 20.0]
        if not near:
            continue
        def fn(xy, own=b.level, near=near):
            xy = np.asarray(xy)[:, :2]; L = own(xy); pts = shapely.points(xy)
            for o in near:
                d = shapely.distance(o.poly, pts); w = np.clip(d / JUNCTION_M, 0, 1); w = w * w * (3 - 2 * w)
                L = np.where(d < JUNCTION_M, o.level(xy) + w * (L - o.level(xy)), L)
            return L
        b.level = fn
    return bodies


def inferred_waterways(scene, lines, existing, rendered, domain, notes, skipped):
    """Centre-line waterways without a usable width tag (and not inside a mapped water area)."""
    from prepare_inland_water_v2 import width_tag
    order = strahler(lines)
    sources = water_sources(scene)
    covered = unary_union([b.poly for b in existing]) if existing else Polygon()
    items = []
    for i, l in enumerate(lines):
        tags = l['tags']; ww = tags['waterway']
        if tags.get('intermittent') == 'yes' or tags.get('seasonal') == 'yes' or tags.get('tunnel') or tags.get('culvert') == 'yes' or tags.get('location') == 'underground':
            skipped.append({'id': l['id'], 'reason': 'intermittent / tunnelled / underground waterway'}); continue
        line = l['line'].intersection(domain)
        if line.is_empty or line.length < 5:
            continue
        if not covered.is_empty and line.intersection(covered).length > 0.5 * line.length:
            continue  # flow line of a mapped water area (used as its flow axis)
        base, factor, cap = WIDTH_PRIOR[ww]
        o = order.get(i, 1)
        prior = min(cap, base * factor ** (o - 1))
        tagged = width_tag(tags)
        meas, share = measured_width(l['line'], sources, prior) if prior >= 6 else (None, 0.0)
        width = tagged or (max(prior, min(meas, cap * 1.5)) if meas else prior)
        evidence = 'width tag' if tagged else ('class prior x Strahler order %d, raised to observed water width (WorldCover/SCL, %.0f%% of profiles)' % (o, 100 * share)
                                               if meas and meas > prior else 'class prior x Strahler order %d' % o)
        merged = linemerge(line) if line.geom_type == 'MultiLineString' else line
        if merged.geom_type == 'GeometryCollection':
            merged = linemerge([g for g in shapely.get_parts(merged) if g.geom_type == 'LineString'])
        for part in shapely.get_parts(merged):
            if part.length >= 5:
                items.append(dict(id=l['id'], line=part, width=float(width), waterway=ww, order=o, evidence=evidence))
    if not items:
        return [], items
    polys = []
    for it in items:
        # Channel floor along the flow: low envelope of the rendered terrain across the channel (+ a margin).
        L = it['line']; w = it['width']
        ts = np.arange(0, L.length + 1e-6, 4.0)
        pts = np.asarray([L.interpolate(t).coords[0][:2] for t in ts])
        tang = np.gradient(pts, axis=0); tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        nrm = np.column_stack((-tang[:, 1], tang[:, 0]))
        offs = np.linspace(-(w / 2 + 6), w / 2 + 6, 9)
        prof = triangle_heights(rendered, (pts[:, None, :] + offs[None, :, None] * nrm[:, None, :]).reshape(-1, 2)).reshape(len(ts), -1)
        floor = np.percentile(prof, 15, axis=1)
        centres, fit, _ = flow_profile(ts, floor, 12.0, 1, pct=50, sigma_m=24.0)
        it['profile'] = (L, centres, fit)
        poly = L.buffer(w / 2, cap_style='flat', join_style='round').intersection(domain)
        it['poly'] = poly
        polys.append(poly)
    union = unary_union(polys).difference(covered.buffer(0.01)) if not covered.is_empty else unary_union(polys)
    union = shapely.union_all([g for g in shapely.get_parts(union) if g.geom_type == 'Polygon' and g.area > 2])
    if union.is_empty:
        return [], items
    profs = [it['profile'] for it in items]

    def level_fn(xy, profs=profs):
        xy = np.asarray(xy)[:, :2]; pts = shapely.points(xy)
        num = np.zeros(len(xy)); den = np.zeros(len(xy))
        for L, c, f in profs:
            d = shapely.distance(L, pts); tt = shapely.line_locate_point(L, pts)
            wgt = 1.0 / np.maximum(d, 0.5) ** 4
            num += wgt * np.interp(tt, c, f); den += wgt
        return num / den
    notes.extend({'id': it['id'], 'waterway': it['waterway'], 'width_m': round(it['width'], 2), 'strahler_order': it['order'],
                  'width_evidence': it['evidence'], 'length_m': round(it['line'].length, 1)} for it in items)
    return [Body('inferred_waterways', union, 'river', level_fn, shore_of(union, domain), [], 'osm_centre_lines')], items


def assign(bodies, xy):
    """Signed distance to the nearest body's shoreline (negative inside water) and that body's index."""
    pts = shapely.points(xy)
    best = np.full(len(xy), np.inf); sgn = np.ones(len(xy)); which = np.full(len(xy), -1)
    for k, b in enumerate(bodies):
        d = shapely.distance(b.shore, pts)
        inside = shapely.contains_xy(b.poly, xy[:, 0], xy[:, 1])
        # Inside a body always wins over being near another body's shore.
        key = np.where(inside, -1e9 + d, d)
        cur = np.where(sgn < 0, -1e9 + best, best)
        take = key < cur
        best = np.where(take, d, best); sgn = np.where(take, np.where(inside, -1.0, 1.0), sgn); which = np.where(take, k, which)
    return sgn * best, which


def levels_at(bodies, xy, which):
    L = np.zeros(len(xy))
    for k, b in enumerate(bodies):
        m = which == k
        if m.any():
            # outside points take the level at the nearest shore point
            pts = shapely.points(xy[m]); inside = shapely.contains_xy(b.poly, xy[m, 0], xy[m, 1])
            q = xy[m].copy()
            if (~inside).any():
                nl = shapely.shortest_line(pts[~inside], b.shore)
                q[~inside] = np.asarray([g.coords[1][:2] for g in nl])
            L[m] = b.level(q)
    return L


def depth(s):
    a = -np.minimum(s, 0.0)
    return np.minimum(DEPTH_MAX, np.where(a < 2.0, 0.25 * a, 0.5 + 0.08 * (a - 2.0)))


def shaped(h0, s, L):
    """Bank / bed profile: water edge at s = 0 (bank SHORE_LIP_M above the water level)."""
    bed = L + SHORE_LIP_M - depth(s)  # one smooth display bed inside mapped water (a coarse DSM pit or bump is not depth)
    bank = L + SHORE_LIP_M + BANK_SLOPE * np.maximum(s, 0)
    low = h0 < L + SHORE_LIP_M  # DSM below the water next to the shore: low lip, bounded
    lift = np.minimum(L + SHORE_LIP_M + 0.02 * np.maximum(s, 0), h0 + RAISE_MAX)
    out = np.where(low, np.maximum(h0, lift), np.minimum(h0, bank))
    w = np.clip((s - 0.5 * BANK_M) / (0.5 * BANK_M), 0, 1); w = w * w * (3 - 2 * w)
    out = out + w * (h0 - out)
    near = np.clip(s / 6.0, 0, 1); near = 1 - near * near * (3 - 2 * near)
    out = np.maximum(out, h0 - LOWER_MAX_OUT * (1 + near))  # deeper cut allowed only right at the waterline
    return np.where(s < 0, bed, np.where(s > BANK_M, h0, out))


def protected(scene):
    shapes = [shapely.Polygon([q[:2] for q in b['footprint']]).buffer(1.0) for b in scene.get('buildings', []) if len(b.get('footprint', [])) >= 3]
    for r in scene.get('roads', []):
        if len(r.get('points', [])) >= 2:
            shapes.append(shapely.LineString([q[:2] for q in r['points']]).buffer(r.get('width_m', 6) / 2 + 1.5))
    shapes = [g if g.is_valid else g.buffer(0) for g in shapes]
    return unary_union(shapes) if shapes else Polygon()


def runs_mask(runs, n):
    m = np.zeros(n, bool)
    for a, c in runs:
        m[a:a + c] = True
    return m


def banks(scene, rendered, bodies, domain):
    t = rendered; W, H = t['width'], t['height']
    xs = np.linspace(t['west_m'], t['east_m'], W); ys = np.linspace(t['north_m'], t['south_m'], H)
    dx = xs[1] - xs[0]; dy = ys[0] - ys[1]
    n = int(math.ceil(max(dx, dy) / SUB_M))
    zone = unary_union([b.poly for b in bodies] + [b.shore.buffer(BANK_M + 1) for b in bodies])
    holes = runs_mask((scene.get('inland_water') or {}).get('terrain_node_holes', {}).get('runs', []), W * H).reshape(H, W)
    excl = np.zeros((H - 1) * (W - 1), bool)
    ws = scene.get('water_surfaces') or {}
    if ws.get('terrain_quad_exclusions'):
        excl |= runs_mask(ws['terrain_quad_exclusions']['runs'], len(excl))
    cut = {c['quad'] for c in (ws.get('terrain_shore_cuts') or {}).get('cuts', [])}
    full_hole = (holes[:-1, :-1] & holes[:-1, 1:] & holes[1:, :-1] & holes[1:, 1:]).ravel()
    rendered_q = ~excl & ~full_hole
    cx0, cy1 = np.meshgrid(xs[:-1], ys[1:]); cx1, cy0 = np.meshgrid(xs[1:], ys[:-1])
    tiles = shapely.box(cx0.ravel(), cy1.ravel(), cx1.ravel(), cy0.ravel())
    shapely.prepare(zone)
    patched = shapely.intersects(zone, tiles) & rendered_q & ~np.isin(np.arange(len(tiles)), list(cut))
    quads = np.flatnonzero(patched)
    if not len(quads):
        return None, None
    prot = protected(scene); shapely.prepare(prot)
    water_all = unary_union([b.poly for b in bodies]); shapely.prepare(water_all)
    u = np.linspace(0, 1, n + 1)
    records, stats = [], dict(quads=int(len(quads)), subdivisions=n, lowered=0, raised=0, max_lower_m=0.0, max_raise_m=0.0)
    pq = set(quads.tolist())
    allxy, allz = [], []
    for q in quads:
        r, c = divmod(int(q), W - 1)
        gx, gy = np.meshgrid(xs[c] + u * dx, ys[r] - u * dy)  # row 0 north
        xy = np.column_stack((gx.ravel(), gy.ravel()))
        h0 = triangle_heights(rendered, xy)
        s, which = assign(bodies, xy)
        L = levels_at(bodies, xy, which)
        z = shaped(h0, s, L)
        keep = shapely.contains_xy(prot, xy[:, 0], xy[:, 1]) & (s > 0)
        z = np.where(keep, h0, z)
        # constrained edges: neighbours rendered without a patch, and the terrain border
        jj, ii = np.meshgrid(np.arange(n + 1), np.arange(n + 1))  # ii row, jj col
        mask = 0
        for bit, (dr, dc, sel) in enumerate(((-1, 0, ii == 0), (0, 1, jj == n), (1, 0, ii == n), (0, -1, jj == 0))):
            rr, cc = r + dr, c + dc
            border = not (0 <= rr < H - 1 and 0 <= cc < W - 1)
            nq = rr * (W - 1) + cc
            if border or (rendered_q[nq] and nq not in pq):
                z = np.where(sel.ravel(), h0, z); mask |= 1 << bit
        stats['lowered'] += int((z < h0 - 1e-3).sum()); stats['raised'] += int((z > h0 + 1e-3).sum())
        stats['max_lower_m'] = max(stats['max_lower_m'], float((h0 - z).max())); stats['max_raise_m'] = max(stats['max_raise_m'], float((z - h0).max()))
        records.append(struct.pack('<III', int(q), n, mask) + z.astype('<f4').tobytes())
        allxy.append(xy); allz.append(z)
    blob = struct.pack('<4sIII', b'TTB1', 1, len(records), n) + b''.join(records)
    stats = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()}
    return dict(write_blob('banks', blob), **stats), (np.concatenate(allxy), np.concatenate(allz), n, quads)


class BankHeights:
    """Shaped height lookup (same sub-cell split as the native runtime terrain)."""

    def __init__(self, rendered, patch):
        self.t = rendered; self.p = {}
        if patch:
            xy, z, n, quads = patch
            per = (n + 1) ** 2
            for k, q in enumerate(quads):
                self.p[int(q)] = z[k * per:(k + 1) * per].reshape(n + 1, n + 1)
            self.n = n

    def __call__(self, xy):
        t = self.t; W, H = t['width'], t['height']
        z = triangle_heights(t, xy)
        if not self.p:
            return z
        fx = (xy[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']) * (W - 1)
        fy = (t['north_m'] - xy[:, 1]) / (t['north_m'] - t['south_m']) * (H - 1)
        ix = np.clip(fx.astype(int), 0, W - 2); iy = np.clip(fy.astype(int), 0, H - 2)
        q = iy * (W - 1) + ix; n = self.n
        for i in range(len(xy)):
            g = self.p.get(int(q[i]))
            if g is None:
                continue
            sx = (fx[i] - ix[i]) * n; sy = (fy[i] - iy[i]) * n
            jx = min(int(sx), n - 1); jy = min(int(sy), n - 1); a, b = sx - jx, sy - jy
            A, B, C, D = g[jy, jx], g[jy, jx + 1], g[jy + 1, jx], g[jy + 1, jx + 1]
            z[i] = A * (1 - a - b) + B * a + C * b if a + b <= 1 else B * (1 - b) + C * (1 - a) + D * (a + b - 1)
        return z


def surface_mesh(body, domain, step):
    from shore_mesh_v1 import shore_mesh  # shoreline rings: the per-vertex shore fade has no tile staircase
    m = shore_mesh(body.poly.intersection(domain), step)
    if not m['vertices']:
        return None
    v = np.asarray(m['vertices'], float); f = np.asarray(m['triangles'], np.int64).reshape(-1, 3)
    v[:, 2] = body.level(v[:, :2]) + CLEARANCE_M
    fade = np.clip(shapely.distance(body.shore, shapely.points(v[:, :2])) / 4.0, 0, 1)
    return v, f.astype(np.int64), fade


def sedge(scene, bodies, heights, rng_seed, domain):
    sc = scene['ground_materials'].get('surface_classes_v3')
    if not sc:
        return None, 'no surface classes'
    ext = sc['extent_m']
    W = [np.asarray(Image.open(ROOT / w['file']).convert('RGBA'), np.float32) / 255 for w in sc['weights']]
    wts = np.concatenate(W, -1)  # 16 classes
    names = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete', 'paving',
             'mud_wetland', 'crop_green', 'crop_bare', 'pasture', 'special']
    good = [names.index(k) for k in ('grass', 'dry_grass', 'forest_floor', 'soil', 'mud_wetland', 'pasture', 'crop_green')]
    tint = np.asarray(Image.open(ROOT / sc['tint']['file']).convert('RGB'), np.float32) / 255
    band = unary_union([b.shore.buffer(3.5) for b in bodies]).intersection(domain)
    if band.is_empty:
        return None, 'no shore'
    x0, y0, x1, y1 = band.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, SEDGE_SPACING_M), np.arange(y0, y1, SEDGE_SPACING_M))
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256((scene['name'] + str(rng_seed)).encode()).digest()[:8], 'little'))
    xy = xy + rng.uniform(-0.4, 0.4, xy.shape) * SEDGE_SPACING_M
    xy = xy[shapely.contains_xy(band, xy[:, 0], xy[:, 1])]
    if not len(xy):
        return None, 'no shore'
    s, which = assign(bodies, xy)
    keep = (s > -0.6) & (s < 3.5)
    xy, s = xy[keep], s[keep]
    prot = protected(scene)
    keep = ~shapely.contains_xy(prot, xy[:, 0], xy[:, 1]); xy, s = xy[keep], s[keep]
    hh, ww = wts.shape[:2]
    col = np.clip(((xy[:, 0] - ext['west_m']) / (ext['east_m'] - ext['west_m']) * ww).astype(int), 0, ww - 1)
    row = np.clip(((ext['north_m'] - xy[:, 1]) / (ext['north_m'] - ext['south_m']) * hh).astype(int), 0, hh - 1)
    veg = wts[row, col][:, good].sum(1) / np.maximum(wts[row, col].sum(1), 1e-3)
    pres = np.exp(-((s - 0.6) / 1.4) ** 2) * np.clip((veg - 0.35) / 0.4, 0, 1)
    keep = rng.uniform(0, 1, len(xy)) < pres
    xy = xy[keep]
    if not len(xy):
        return None, 'shore ground not vegetated (paved / rock / sand / snow)'
    th, tw = tint.shape[:2]
    tc = np.clip(((xy[:, 0] - ext['west_m']) / (ext['east_m'] - ext['west_m']) * tw).astype(int), 0, tw - 1)
    tr = np.clip(((ext['north_m'] - xy[:, 1]) / (ext['north_m'] - ext['south_m']) * th).astype(int), 0, th - 1)
    T = tint[tr, tc] ** 2.2
    stand_path = ROOT / 'data/assets/vegetation_opaque_v2/stand_ue_v3.json'
    stand = json.loads(stand_path.read_text())['types'].get('grass_wetland_sedge') if stand_path.exists() else None
    if stand:
        import grass_stand_v3
        c = grass_stand_v3.solve(T, stand)
    else:
        c = T / np.array([0.1237, 0.1552, 0.0311])
    c = np.sqrt(np.clip(c, 0.2, 6.0) * 1.0)  # riparian sedge: half-way between the local ground colour and fresh sedge
    g = c[:, 1:2]; c = np.concatenate([np.clip(c[:, :1], g / 4, g * 4), g, np.clip(c[:, 2:], g / 4, g * 4)], 1)
    c *= rng.uniform(0.85, 1.15, (len(xy), 1))
    z = heights(xy)
    yaw = rng.uniform(0, 360, len(xy)); scale = rng.uniform(0.75, 1.3, len(xy))
    variant = rng.integers(0, len(SEDGE_MESHES), len(xy))
    groups = []
    for k, mesh in enumerate(SEDGE_MESHES):
        m = variant == k
        if not m.any():
            continue
        rec = np.column_stack((xy[m], z[m], yaw[m], scale[m], c[m])).astype('<f4')
        groups.append(dict(mesh=mesh, stride=8, count=int(m.sum()), cull_m=220.0, **write_blob('sedge_%d' % k, rec.tobytes())))
    return groups, None


def wet_band(scene, bodies, heights, domain):
    """Overlay mesh for the wet shore band (M_WetBankV1, modulate): s in [0, WET_M], wetness 1 at the waterline."""
    from prepare_surroundings import triangulate_context
    band = unary_union([b.shore.buffer(WET_M) for b in bodies]).intersection(domain)
    prot = protected(scene)
    if not prot.is_empty:
        band = band.difference(prot)
    band = band.difference(unary_union([b.poly for b in bodies]))  # above the waterline only (a modulate overlay under the
    # translucent water would be sorted over it and darken the water)
    if band.is_empty:
        return None
    v, f = triangulate_context(band, 0.8)
    if not len(v):
        return None
    s, _ = assign(bodies, v[:, :2])
    v[:, 2] = heights(v[:, :2]) + 0.03
    wet = np.clip((WET_M - s) / (WET_M - 0.2), 0, 1)
    return dict(write_blob('wet_band', ttc1(v, f.astype(np.int64), wet)), vertices=int(len(v)), triangles=int(len(f)), width_m=WET_M)


def context_lakes(scene, core_list, notes):
    import prepare_surroundings as ps
    from prepare_water_v2 import load_ttc1, barycentric_sample
    from rasterio import features as rfeatures
    from rasterio.transform import from_bounds
    sur = scene.get('surroundings')
    if not sur:
        return [], 'no surroundings'
    src = ((sur.get('source') or {}).get('imagery') or {}).get('scene_classification') or {}
    ext = sur['imagery_extent_m']
    px = 10.0
    W = int(round((ext['east_m'] - ext['west_m']) / px)); H = int(round((ext['north_m'] - ext['south_m']) / px))
    xs = ext['west_m'] + (np.arange(W) + .5) * px; ys = ext['north_m'] - (np.arange(H) + .5) * px
    gx, gy = np.meshgrid(xs, ys); grid = np.column_stack((gx.ravel(), gy.ravel()))
    wet = np.zeros(W * H, bool); used = []
    if src.get('file') and (ROOT / src['file']).exists():
        wet |= Categorical(src['file'], ext).at(grid) == 6; used.append('Sentinel-2 SCL water (%s)' % src['file'])
    feats = sur.get('features') or {}
    if feats.get('file') and (ROOT / feats['file']).exists():
        lc = (json.loads((ROOT / feats['file']).read_text(encoding='utf-8')).get('source') or {}).get('landcover')
        if lc and (ROOT / lc['file']).exists():
            cat = Categorical(lc['file'], lc); v = cat.at(grid)
            inside = v > 0
            # WorldCover decides inside its extent (10 m, multi-season); SCL (one overpass) outside it
            wet = np.where(inside, v == 80, wet); used.append('ESA WorldCover 2021 class 80 (%s)' % lc['file'])
    marine = None
    if sur['meshes'].get('water', {}).get('triangles'):
        mv, mf = load_ttc1(sur['meshes']['water']['file'])
        marine = unary_union(shapely.polygons(mv[mf][:, :, :2])).buffer(20)
    if not used:
        return [], 'no context water evidence (SCL / WorldCover)'
    wet = wet.reshape(H, W)
    wet = ndimage.binary_opening(wet, iterations=1)
    holes, nh = ndimage.label(ndimage.binary_fill_holes(wet) & ~wet)
    if nh:
        size = ndimage.sum(np.ones_like(holes), holes, np.arange(1, nh + 1))
        wet |= np.isin(holes, 1 + np.flatnonzero(size < 20))  # fill specks (< 0.2 ha), keep islands
    core = ps.core_boundary(ps.render_terrain(scene))
    ring = shapely.Point(0, 0).buffer(float(sur['radius_m']), 64).difference(core)
    transform = from_bounds(ext['west_m'], ext['south_m'], ext['east_m'], ext['north_m'], W, H)
    polys = [shapely.geometry.shape(g) for g, v in rfeatures.shapes(wet.astype(np.uint8), mask=wet, transform=transform) if v == 1]
    lv, lf = load_ttc1(sur['meshes']['land']['file'])
    lat = sur['latitude']; bounds = core.bounds
    out, total_v, rejected = [], 0, []

    def blend_curv(v):
        dist = np.maximum.reduce([bounds[0] - v[:, 0], v[:, 0] - bounds[2], bounds[1] - v[:, 1], v[:, 1] - bounds[3], np.zeros(len(v))])
        b = np.clip(dist / 120, 0, 1); b = b * b * (3 - 2 * b)
        return b * ps.curvature(v, lat)
    for k, p in enumerate(sorted(polys, key=lambda g: -g.area)):
        g = p.buffer(px * 0.5).buffer(-px * 0.5).simplify(px * 0.5)
        g = g.intersection(ring)
        if marine is not None:
            g = g.difference(marine)
        g = shapely.union_all([q for q in shapely.get_parts(g) if q.geom_type == 'Polygon' and q.area >= CTX_MIN_AREA_M2]) if not g.is_empty else g
        if g.is_empty:
            continue
        step = 20.0 if g.area < 2e6 else 40.0 if g.area < 2e7 else 60.0
        v, f = ps.triangulate_context(g, step)
        if not len(v) or total_v + len(v) > CTX_MAX_VERTICES:
            continue
        # interior land-mesh heights (curvature removed): Copernicus DSM flattens water bodies
        inner = g.buffer(-30)
        probe = v[shapely.contains_xy(inner, v[:, 0], v[:, 1])] if not inner.is_empty else v
        if len(probe) < 4:
            probe = v
        hz, missing = barycentric_sample(lv[:, :3], lf, probe[:, :2], np.nan)
        hz = hz + blend_curv(probe)
        hz = hz[np.isfinite(hz)]
        if not len(hz):
            continue
        med, p10, p90 = (float(np.percentile(hz, q)) for q in (50, 10, 90))
        elongated = g.length > 6 * math.sqrt(g.area)
        if p90 - p10 > 2.0 and not elongated:
            rejected.append(round(float(g.area))); continue  # not a DSM-flattened water body: flooded field / shadow / wet season
        touch = [b for b in core_list if b.kind != 'river' and g.buffer(80).intersects(b.poly)]
        shore = g.boundary.difference(core.boundary.buffer(1))
        if touch:
            level = float(touch[0].level(np.zeros((1, 2)))[0]); how = 'core body %s level' % touch[0].id
            dist = np.maximum.reduce([bounds[0] - v[:, 0], v[:, 0] - bounds[2], bounds[1] - v[:, 1], v[:, 1] - bounds[3], np.zeros(len(v))])
            ramp = np.clip(dist / 200, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
            v[:, 2] = level + 0.04 + (CTX_FREEBOARD_M - 0.04) * ramp  # meets the core plane at the seam
        elif p90 - p10 > 2.0:
            sp = np.asarray([shore.interpolate(i, normalized=True).coords[0][:2] for i in np.linspace(0, 1, max(16, int(shore.length / 40)))])
            sz, _ = barycentric_sample(lv[:, :3], lf, sp, np.nan); sz = sz + blend_curv(np.column_stack((sp, np.zeros(len(sp)))))
            ok = np.isfinite(sz)
            axis, _ = axis_param(g if g.geom_type == 'Polygon' else max(shapely.get_parts(g), key=lambda q: q.area), [])
            tt = shapely.line_locate_point(axis, shapely.points(sp[ok]))
            c, fit, _ = flow_profile(tt, sz[ok], 200.0, None, pct=20, sigma_m=400.0)
            if float(np.median(np.abs(sz[ok] - np.interp(tt, c, fit)))) > 1.5:
                rejected.append(round(float(g.area))); continue  # shore heights do not follow one water surface
            v[:, 2] = np.interp(shapely.line_locate_point(axis, shapely.points(v[:, :2])), c, fit) + CTX_FREEBOARD_M; how = 'sloping component: shore p20 flow profile'
        else:
            # plane just above the flattened DSM so the 60 m land lattice does not poke through
            level = min(float(np.percentile(hz, 75)), med + 1.0) + CTX_FREEBOARD_M
            v[:, 2] = level; how = 'context land mesh interior p75 (flattened DSM), curvature removed'
        v[:, 2] -= blend_curv(v)
        fade = np.clip(shapely.distance(shore, shapely.points(v[:, :2])) / 4.0, 0, 1) if not shore.is_empty else np.ones(len(v))
        total_v += len(v)
        ident = 'context_water_%02d' % k
        out.append(dict(id=ident, kind='context_lake', area_m2=round(float(g.area), 1), mesh_step_m=step, level_rule=how,
                        land_interior_p10_p50_p90_m=[round(p10, 2), round(med, 2), round(p90, 2)],
                        mesh=write_blob(ident, ttc1(v, f, fade)), vertices=int(len(v)), triangles=int(len(f))))
    notes.append({'context_evidence': used, 'context_lakes': len(out), 'context_vertices': total_v,
                  'context_rejected_not_flat': len(rejected), 'context_rejected_area_m2': int(sum(rejected))})
    return out, None


def load_raw(scene):
    from prepare_scene import from_xml
    payload = Path(scene['source']['raw_file']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != scene['source']['raw_sha256']:
        raise ValueError('OSM source hash mismatch')
    return json.loads(payload) if payload.lstrip().startswith(b'{') else from_xml(payload)


def apply(scene, stem, preview=None, dry_run=False):
    from grade_roads import render_terrain
    raw = load_raw(scene)
    rendered = render_terrain(scene)
    t = rendered
    domain = box(t['west_m'], t['south_m'], t['east_m'], t['north_m'])
    notes, skipped = [], []
    bodies, lines = core_bodies(scene, raw, rendered, domain, notes)
    inferred, items = inferred_waterways(scene, lines, bodies, rendered, domain, notes, skipped)
    all_bodies = bodies + inferred
    layer = {'schema_version': SCHEMA, 'generator': 'tools/prepare_inland_water_v3.py',
             'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'source_terrain_sha256': hashlib.sha256(np.asarray(t['heights_m'], '<f8').tobytes()).hexdigest(),
             'source_inland_water_bodies': [b['id'] for b in (scene.get('inland_water') or {}).get('bodies', [])],
             'replaces_bodies': [i for b in all_bodies for i in b.replaces], 'surfaces': [], 'notes': notes, 'skipped': skipped}
    heights = BankHeights(rendered, None)
    if all_bodies:
        bank, patch = banks(scene, rendered, all_bodies, domain)
        if bank:
            bank['policy'] = ('Quads touching mapped water or within %.0f m of its shore: %.0f m sub-grid, bed = L + %.2f - '
                              'depth(s)) (depth 0.25 s up to 2 m then 0.08 m/m, <= %.1f m, inside water regardless of the DSM), bank = min(DSM, L + %.2f + %.2f s) blended to '
                              'the DSM by %.0f m, low DSM lifted <= %.1f m; protected buildings/roads outside water and shared edges keep '
                              'the DSM. Unmeasured display banks.') % (BANK_M, SUB_M, SHORE_LIP_M, DEPTH_MAX, SHORE_LIP_M, BANK_SLOPE, BANK_M, RAISE_MAX)
            layer['banks'] = bank
            heights = BankHeights(rendered, patch)
        for b in all_bodies:
            if b.kind != 'river':
                continue
            step = 2.0 if b.id == 'inferred_waterways' else max(2.0, min(4.0, math.sqrt(b.poly.area / 60000)))
            m = surface_mesh(b, domain, step)
            if m is None:
                continue
            v, f, fade = m
            layer['surfaces'].append(dict(id=b.id + '#v3', kind='river', source=b.source, area_m2=round(float(b.poly.area), 1), mesh_step_m=step,
                                          level_min_m=round(float(v[:, 2].min()), 3), level_max_m=round(float(v[:, 2].max()), 3),
                                          mesh=write_blob(stem + '_' + b.id.replace('#', '_'), ttc1(v, f, fade)), vertices=int(len(v)), triangles=int(len(f))))
        wb = wet_band(scene, all_bodies, heights, domain)
        if wb:
            layer['wet_band'] = wb
        groups, why = sedge(scene, all_bodies, heights, 0, domain)
        if groups:
            layer['shore_vegetation'] = {'species': 'grass_wetland_sedge', 'groups': groups,
                                         'rule': 'jittered 0.85 m lattice in the -0.6..3.5 m shore band, presence exp(-((s-0.6)/1.4)^2) x vegetated-ground share; colour = sqrt(stand-model colour for the local tint)'}
        elif why:
            skipped.append({'id': 'shore_vegetation', 'reason': why})
    ctx, why = context_lakes(scene, all_bodies, notes)
    layer['surfaces'] += ctx
    if why:
        skipped.append({'id': 'context_lakes', 'reason': why})
    optics = next((b['optics'] for b in (scene.get('inland_water') or {}).get('bodies', []) if (b.get('optics') or {}).get('status') == 'inferred'), None)
    if optics:
        layer['optics'] = optics
    layer['limitations'] = ['Display banks and beds are shaped from the mapped shoreline, not surveyed; the DSM is kept beyond the bank band.',
                            'River levels are monotone smoothed fits to DSM shore / channel samples (no gauge, no flow animation).',
                            'Centre-line widths are class/order priors unless WorldCover/SCL resolves the channel.',
                            'Context lakes come from one Sentinel-2 SCL overpass (WorldCover inside the feature radius); seasonal water may differ.']
    if not layer['surfaces'] and 'banks' not in layer:
        scene.pop('inland_water_v3', None)
        return {'inland_water_v3': 'nothing to do', 'skipped': skipped}
    if not dry_run:
        scene['inland_water_v3'] = layer
    if preview:
        make_preview(scene, rendered, all_bodies, layer, preview)
    return {'inland_water_v3': {k: v for k, v in layer.items() if k not in ('notes',)}, 'notes': notes}


def make_preview(scene, rendered, bodies, layer, path):
    t = rendered; W = 600
    H = int(W * (t['north_m'] - t['south_m']) / (t['east_m'] - t['west_m']))
    xs = np.linspace(t['west_m'], t['east_m'], W); ys = np.linspace(t['north_m'], t['south_m'], H)
    gx, gy = np.meshgrid(xs, ys); xy = np.column_stack((gx.ravel(), gy.ravel()))
    z0 = triangle_heights(t, xy)
    img = np.zeros((H, W, 3), np.uint8)
    if bodies:
        s, which = assign(bodies, xy)
        img[..., 2] = (s < 0).reshape(H, W) * 200
        img[..., 1] = np.clip(255 - np.abs(s) * 20, 0, 255).reshape(H, W) * (s >= 0).reshape(H, W)
    zr = (z0 - z0.min()) / max(1e-6, np.ptp(z0))
    img[..., 0] = (zr * 255).reshape(H, W).astype(np.uint8)
    Image.fromarray(img).save(path)


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--dry-run', action='store_true'); p.add_argument('--preview')
    a = p.parse_args()
    path = Path(a.scene)
    if not path.exists():
        path = ROOT / 'data/scenes' / (a.scene + '.json')
    if not path.stem.endswith('_classes_v3'):
        raise SystemExit('inland_water_v3 writes derived *_classes_v3 scenes only')
    scene = json.loads(path.read_text(encoding='utf-8'))
    result = apply(scene, path.stem, a.preview, a.dry_run)
    if not a.dry_run:
        path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(result, indent=1, default=str)[:20000])


if __name__ == '__main__':
    main()
