"""MIT. Roof generator v2 (roof7): straight-skeleton roofs that honour the measured / regional pitch.

The legacy generators stay byte-identical (generate_building_details.py / building_roof_forms.py are hash-locked by
building_diversity_generation); this module writes NEW roof_detail records (generator 'building_roof_forms_v2') in the
same native schema (vertices / triangles / wall_ring / eaves_height_m), so the native builder, the facade generators and the
validators consume them unchanged.

Forms (tools/roof_skeleton_v2.py, weighted straight skeleton; any simple footprint, concave included, and footprints with
courtyards):
  * hipped: every edge pitched (weight 1);
  * gabled: gable ends are edges with weight 0 (vertical gable walls; the wall ring carries the gable profile). Ends =
    edges whose hip face is a triangle (wing ends; never two adjacent ones), or with a measured ridge bearing on a
    near-rectangular footprint the edges across the ridge (terraced houses with ridges along the short side);
  * truncated hip / mansard: the skeleton stops at t_m (flat deck); mansard when the lower slope is >= 50 deg;
Roof height z = eaves + slope * t (t = skeleton time = inward distance of the moving edges): one slope everywhere, so the
pitch is exactly the measured (nDSM fit) or regional one; no height-fraction cap (the legacy gable capped the rise at
0.32-0.45 x height). Regional (unmeasured) roofs keep a sanity bound: rise <= max(1 m, 0.9 x wall height), <= 15 m.

fit(): roof models on the nDSM sample of a building (step 3c): for each candidate skeleton the t-field at the sample cells
gives a linear model v = eaves + slope * t (robust least squares, same trimming as buildings_ndsm_v1); the truncated
variant fits v = eaves + slope * min(t, t_m). The candidate with the smallest robust residual wins.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon

import roof_skeleton_v2 as rs

VERSION = 'building_roof_forms_v2'
MAX_VERTICES = 120          # skeleton cost grows ~n^3; larger outlines keep the legacy generators
PITCH_MIN = 0.22            # m/m (~12 deg), as buildings_ndsm_v1
PITCH_MAX = math.tan(math.radians(70))
MANSARD_MIN = math.tan(math.radians(50))
PERP_SIN = math.sin(math.radians(25))


# ------------------------------------------------------------------------------------------------ geometry
def prepare(footprint, holes=()):
    outer = rs.clean_ring(footprint)
    if len(outer) > MAX_VERTICES:
        raise rs.SkeletonError('outline too complex for the skeleton budget')
    if not Polygon(outer).exterior.is_ccw:
        outer = outer[::-1]
    hs = []
    for h in holes or ():
        r = rs.clean_ring(h)
        if Polygon(r).exterior.is_ccw:
            r = r[::-1]
        hs.append(r)
    p = Polygon(outer, hs)
    if not p.is_valid or p.area < 1.0:
        raise rs.SkeletonError('invalid outline')
    return [outer] + hs


def skeleton(loops, weights=None, t_stop=None):
    return rs.Skeleton(loops, weights, t_stop)


def gable_weights(loops, bearing_deg=None, sk_hip=None):
    """Per-edge weights (0 = gable end) for a gabled roof; None when the outline has no sensible gable end."""
    outer = loops[0]; n = len(outer)
    weights = [[1.0] * len(r) for r in loops]
    if n < 4:
        return None
    pts = np.asarray(outer)
    d = np.roll(pts, -1, axis=0) - pts
    L = np.hypot(d[:, 0], d[:, 1]); du = d / L[:, None]
    pv = np.roll(du, 1, axis=0)
    cross = pv[:, 0] * du[:, 1] - pv[:, 1] * du[:, 0]   # corner at vertex i (> 0: convex, CCW ring)
    convex_start = cross > 1e-9                      # corner at the start vertex of edge i
    convex_end = np.roll(convex_start, -1)
    poly = Polygon(outer)
    rect = poly.minimum_rotated_rectangle
    chosen = []
    if bearing_deg is not None and poly.area / max(rect.area, 1e-9) >= 0.85 and n <= 8:
        r = np.array([math.sin(math.radians(bearing_deg)), math.cos(math.radians(bearing_deg))])   # ridge direction (bearing from north)
        for i in range(n):
            if abs(float(du[i] @ r)) < PERP_SIN and convex_start[i] and convex_end[i]:
                chosen.append(i)
    if not chosen:
        sk = sk_hip or rs.Skeleton(loops)
        tri = []
        for f, F in enumerate(sk.faces):
            if F['loop'] != 0:
                continue
            try:
                ring = sk.face_polygon(f)
            except rs.SkeletonError:
                continue
            if len(ring) == 3 and convex_start[F['index']] and convex_end[F['index']]:
                tri.append(F['index'])
        for i in sorted(tri, key=lambda i: -L[i]):
            if (i - 1) % n in chosen or (i + 1) % n in chosen:
                continue
            chosen.append(i)
    if not chosen or n - len(chosen) < 2:
        return None
    for i in chosen:
        weights[0][i] = 0.0
    return weights


def _dedupe(verts, tris):
    key = {}; out_v = []; remap = []
    for v in verts:
        k = (round(v[0], 6), round(v[1], 6), round(v[2], 5))
        if k not in key:
            key[k] = len(out_v); out_v.append([float(v[0]), float(v[1]), float(v[2])])
        remap.append(key[k])
    out_t = []
    for i in range(0, len(tris), 3):
        a, b, c = remap[tris[i]], remap[tris[i + 1]], remap[tris[i + 2]]
        if len({a, b, c}) == 3:
            out_t += [a, b, c]
    return out_v, out_t


def roof_mesh(loops, weights, eaves, slope, t_deck=None):
    """Vertices / triangles of the roof (absolute local metres) + the skeleton (gable profiles) + top height."""
    sk = rs.Skeleton(loops, weights, t_deck)
    V, T = rs.mesh(sk, lambda t: eaves + slope * t)
    V, T = _dedupe(V, T)
    if not T:
        raise rs.SkeletonError('empty roof')
    top = max(v[2] for v in V)
    return V, T, sk, top


def watertight(V, T, loops):
    """Projected roof area == outline area and every open triangle edge lies on the outline (no cracks)."""
    import collections
    poly = Polygon(loops[0], loops[1:])
    area = 0.0; E = collections.Counter()
    for i in range(0, len(T), 3):
        a, b, c = T[i:i + 3]
        area += abs(rs._area([V[a][:2], V[b][:2], V[c][:2]]))
        for e in ((a, b), (b, c), (c, a)):
            E[tuple(sorted(e))] += 1
    if max(E.values()) > 2 or abs(area - poly.area) > 1e-3 * poly.area + 1e-3:
        return False
    blen = sum(math.dist(V[a][:2], V[b][:2]) for (a, b), c in E.items() if c == 1)
    return abs(blen - poly.length) <= 1e-3 * poly.length + 1e-3


def wall_ring(footprint, sk, eaves, slope, tol=0.05):
    """Footprint order (as the legacy generators: facade edge i = footprint edge i) with gable profile points inserted on
    gable-end edges; wall tops on gable lines follow the profile, all other points sit at the eaves."""
    profiles = []
    for f, F in enumerate(sk.faces):
        if F['w'] > 0 or F['loop'] != 0:
            continue
        prof = sk.gable_profile(f)
        if len(prof) < 3:
            continue
        a = np.array(sk.nodes[F['a0']][:2]); d = F['d']
        profiles.append((a, d, F['n'], [(s, t) for s, t, _ in prof]))

    def gable_z(p):
        for a, d, nn, prof in profiles:
            q = np.asarray(p) - a
            if abs(float(q @ nn)) < tol:
                s = float(q @ d)
                ss = [x for x, _ in prof]
                if ss[0] - tol <= s <= ss[-1] + tol:
                    return eaves + slope * float(np.interp(s, ss, [t for _, t in prof]))
        return eaves
    ring = [tuple(map(float, p[:2])) for p in footprint]
    out = []
    for i, p in enumerate(ring):
        q = ring[(i + 1) % len(ring)]
        out.append([p[0], p[1], gable_z(p)])
        pv, qv = np.array(p), np.array(q); e = qv - pv; L = float(np.hypot(*e))
        if L < 1e-9:
            continue
        e = e / L; ins = []
        for a, d, nn, prof in profiles:
            if abs(float((pv - a) @ nn)) > tol or abs(float((qv - a) @ nn)) > tol:
                continue
            for s, t in prof:
                if t <= 1e-6:
                    continue
                x = a + d * s
                u = float((x - pv) @ e)
                if 0.05 < u < L - 0.05:
                    ins.append((u, float(x[0]), float(x[1]), eaves + slope * t))
        for u, x, y, z in sorted(ins):
            if not out or math.dist(out[-1][:2], (x, y)) > 0.05:
                out.append([x, y, z])
    return out


def build(footprint, form, eaves, slope, weights=None, holes=(), t_deck=None):
    """roof_detail fields for one outline: form 'hipped' / 'gabled' (weights from gable_weights) / truncated (t_deck)."""
    loops = prepare(footprint, holes)
    if form == 'gabled' and weights is None:
        weights = gable_weights(loops)
        if weights is None:
            raise rs.SkeletonError('no gable end')
    V, T, sk, top = roof_mesh(loops, weights if form == 'gabled' else None, eaves, slope, t_deck)
    if not watertight(V, T, loops):
        raise rs.SkeletonError('roof not watertight')
    ring = wall_ring(footprint, sk, eaves, slope)
    return dict(vertices=V, triangles=T, wall_ring=ring, top=top, t_max=sk.t_max, skeleton=sk, loops=loops)


# ------------------------------------------------------------------------------------------------ records
def detail(building, form, eaves, slope, weights=None, t_deck=None, source=None, extra=None, planar=None):
    """New roof_detail record (copy semantics as building_roof_forms.detail: tags / height untouched by this function)."""
    if planar:
        g = planar_gable_build(building['footprint'], eaves, slope, planar); form = 'gabled'
    else:
        g = build(building['footprint'], form, eaves, slope, weights, building.get('footprint_holes') or (), t_deck)
    shape = 'gabled' if form == 'gabled' else 'hipped'
    rec = dict(shape=shape, source=source or 'roof7', generator=VERSION, eaves_height_m=round(float(eaves), 3),
               roof_height_m=round(g['top'] - eaves, 3), total_envelope_height_m=round(g['top'], 3),
               pitch_deg=round(math.degrees(math.atan(slope)), 1),
               vertices=[[round(v[0], 4), round(v[1], 4), round(v[2], 4)] for v in g['vertices']], triangles=g['triangles'],
               wall_ring=[[round(p[0], 4), round(p[1], 4), round(p[2], 4)] for p in g['wall_ring']],
               form_v2=dict(form='directional_gable' if planar else 'mansard' if t_deck and slope >= MANSARD_MIN else ('truncated_hip' if t_deck else form),
                            planar=planar,
                            gable_edges=[i for i, w in enumerate((weights or [[]])[0]) if w == 0] if form == 'gabled' else [],
                            deck_t_m=round(t_deck, 3) if t_deck else None, skeleton=rs.VERSION),
               limits='Straight-skeleton planar faces (weighted: gable ends vertical); no overhangs, dormers or chimneys.')
    if extra:
        rec['form_v2'].update(extra)
    return rec


def regional_slope(building, form, angle_deg, loops):
    """Pitch for an unmeasured roof: mapped roof:height / roof:angle win, else the regional angle; sanity-bounded rise."""
    from prepare_scene import number
    tags = building.get('tags') or {}
    sk = rs.Skeleton(loops, gable_weights(loops) if form == 'gabled' else None)
    tmax = sk.t_max
    if tmax <= 1e-6:
        raise rs.SkeletonError('degenerate roof extent')
    height = float(building['height_m']); total = building.get('height_source') == 'osm_height'
    raw = number(tags.get('roof:height'), math.nan)
    if math.isfinite(raw) and 0 < raw <= 100 and not (total and raw >= height - 0.5):
        rise = raw; src = 'mapped_roof_height'
    else:
        ang = number(tags.get('roof:angle'), math.nan)
        src = 'mapped_roof_angle' if math.isfinite(ang) else 'regional_angle'
        if not math.isfinite(ang):
            ang = float(angle_deg) if angle_deg else 30.0
        ang = min(65.0, max(5.0, ang))
        rise = tmax * math.tan(math.radians(ang))
    if src != 'mapped_roof_height':   # inferred pitch: sanity bound on the rise (huge footprints, low walls)
        wall = height * 0.6 if total else height
        bound = min(15.0, max(1.0, 0.9 * wall))
        if rise > bound:
            rise = bound; src += '+bounded'
    if total and height - rise < 2.0:
        rise = max(0.3, height - 2.0)
    eaves = height - rise if total else height
    return eaves, rise / tmax, src, tmax


def regional_detail(building, form, angle_deg):
    """Regional / mapped pitched roof via the skeleton (3b and the 3c fallback). Raises on unsupported outlines."""
    loops = prepare(building['footprint'], building.get('footprint_holes') or ())
    weights = gable_weights(loops) if form == 'gabled' else None
    if form == 'gabled' and weights is None:
        raise rs.SkeletonError('no gable end')
    eaves, slope, src, tmax = regional_slope(building, form, angle_deg, loops)
    rec = detail(building, form, eaves, slope, weights, source='inferred_form_prior', extra=dict(slope_source=src))
    rec['height_semantics'] = 'mapped_total_including_roof' if building.get('height_source') == 'osm_height' else 'wall_height_plus_roof'
    rec['roof_height_source'] = src
    return rec



# ------------------------------------------------------------------------------------------------ directional gable
def planar_gable_fit(footprint, xy, v, step_deg=3):
    """Two planes meeting at a ridge of any direction / offset (the buildings_ndsm_v1 gable model, refit with the offset
    returned): v = eaves + slope * (half - |u - u0|), u = (xy - c) . n(theta), half = farthest outline point from the ridge."""
    poly = Polygon([p[:2] for p in footprint]).buffer(0)
    c = np.asarray(poly.centroid.coords[0]); q = np.asarray(xy, float) - c; v = np.asarray(v, float)
    fp = np.asarray(poly.exterior.coords)[:-1] - c
    best = None
    for th in np.radians(np.arange(0, 180, step_deg)):
        nn = np.array([math.cos(th), math.sin(th)]); u = q @ nn
        for u0 in np.quantile(u, np.linspace(0.15, 0.85, 15)):
            X = -np.abs(u - u0); vx = float(np.var(X))
            if vx < 1e-6:
                continue
            sl = float(np.mean((X - X.mean()) * (v - v.mean()))) / vx
            sse = float(np.sum((v - v.mean() - sl * (X - X.mean())) ** 2))
            if sl > 0 and (best is None or sse < best[0]):
                best = (sse, th, u0)
    if best is None:
        return None
    _, th, u0 = best
    nn = np.array([math.cos(th), math.sin(th)]); u = q @ nn
    half = float(np.max(np.abs(fp @ nn - u0)))
    coef, mad, keep = _robust(np.column_stack((np.ones(len(v)), half - np.abs(u - u0))), v)
    return dict(model='gabled_planar', weights=None, eaves=float(coef[0]), slope=float(coef[1]), mad=mad, t_deck=None, t_max=half,
                keep=keep, tt=half - np.abs(u - u0), vv=v, planar=dict(centre=[float(c[0]), float(c[1])], theta_deg=round(math.degrees(th), 2),
                                                                     u0=float(u0), half=half))


def planar_gable_build(footprint, eaves, slope, planar):
    """Roof + wall ring of a directional gable: footprint split along the ridge, each side one plane; walls follow the roof
    where it meets the outline above the eaves (gable ends), ridge crossings inserted (as the legacy generator)."""
    from shapely.ops import split
    from roof_skeleton_v2 import triangulate_polygon
    c = np.asarray(planar['centre']); th = math.radians(planar['theta_deg']); nn = np.array([math.cos(th), math.sin(th)])
    u0, half = planar['u0'], planar['half']

    def z(p):
        return eaves + slope * max(0.0, half - abs(float((np.asarray(p[:2]) - c) @ nn) - u0))
    ring = [tuple(map(float, p[:2])) for p in footprint]
    poly = Polygon(ring)
    if not poly.is_valid:
        raise rs.SkeletonError('invalid outline')
    d = np.array([-nn[1], nn[0]]); r0 = c + nn * u0; L = 4 * (poly.length + 10)
    ridge = LineString([r0 - d * L, r0 + d * L])
    pieces = [g for g in split(poly, ridge).geoms if g.geom_type == 'Polygon']
    V = []; T = []
    for g in pieces:
        for tri in triangulate_polygon(list(g.exterior.coords)[:-1], [list(h.coords)[:-1] for h in g.interiors]):
            pts = [list(p) for p in tri]
            if rs._area(pts) < 0:
                pts = [pts[0], pts[2], pts[1]]
            base = len(V)
            V += [[x, y, z((x, y))] for x, y in pts]; T += [base, base + 1, base + 2]
    V, T = _dedupe(V, T)
    wall = []
    for i, a in enumerate(ring):
        b = ring[(i + 1) % len(ring)]
        wall.append([a[0], a[1], z(a)])
        da = float((np.asarray(a) - c) @ nn) - u0; db = float((np.asarray(b) - c) @ nn) - u0
        if da * db < -1e-8:
            t = da / (da - db); x = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if math.dist(x, a) > 0.05 and math.dist(x, b) > 0.05:
                wall.append([x[0], x[1], z(x)])
    top = max(p[2] for p in V)
    return dict(vertices=V, triangles=T, wall_ring=wall, top=top)


# ------------------------------------------------------------------------------------------------ nDSM fit
def _fin(x, nd=3):
    """JSON-safe residual (scene files are strict JSON: never Infinity / NaN)."""
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _robust(X, y, iters=3):
    keep = np.ones(len(y), bool); coef = np.zeros(X.shape[1])
    for _ in range(iters):
        if keep.sum() < X.shape[1] + 2:
            break
        coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        r = y - X @ coef
        mad = float(np.median(np.abs(r[keep] - np.median(r[keep])))) * 1.4826 + 1e-3
        keep = np.abs(r) <= max(0.35, 2.5 * mad)
    r = y - X @ coef
    mad = float(np.median(np.abs(r[keep]))) * 1.4826 if keep.any() else float('inf')
    return coef, mad, keep


def fit(footprint, xy, v, bearing_deg=None, holes=(), prefer=None):
    """Best skeleton roof for nDSM samples (xy local metres, v heights above ground). Returns a decision dict or None."""
    try:
        loops = prepare(footprint, holes)
        sk_h = rs.Skeleton(loops)
    except (rs.SkeletonError, ValueError, np.linalg.LinAlgError):
        return None
    cands = [('hipped', None, sk_h)]
    for label, bear in (('gabled', None), ('gabled_bearing', bearing_deg)):
        if label == 'gabled_bearing' and bear is None:
            continue
        w = gable_weights(loops, bear, sk_h)
        if w is None or any(w == c[1] for c in cands):
            continue
        try:
            cands.append((label, w, rs.Skeleton(loops, w)))
        except (rs.SkeletonError, ValueError, np.linalg.LinAlgError):
            pass
    xy = np.asarray(xy, float); v = np.asarray(v, float)
    p = {q: float(np.percentile(v, q)) for q in (5, 50, 97)}
    best = None; tried = []
    for label, w, sk in cands:
        try:
            t = rs.t_field(sk, xy)
        except rs.SkeletonError:
            continue
        ok = np.isfinite(t)
        if ok.sum() < 8:
            continue
        tt, vv = t[ok], v[ok]
        tm_max = sk.t_max
        coef, mad, keep = _robust(np.column_stack((np.ones(len(tt)), tt)), vv)
        rec = dict(model=label, weights=w, eaves=float(coef[0]), slope=float(coef[1]), mad=mad, t_deck=None, t_max=tm_max, keep=keep, tt=tt, vv=vv)
        tried.append(rec)
        # truncated hip / mansard: flat deck above t_m
        if label == 'hipped' and tm_max > 1.5:
            for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                tmv = f * tm_max
                c2, m2, k2 = _robust(np.column_stack((np.ones(len(tt)), np.minimum(tt, tmv))), vv)
                if c2[1] * tmv >= 1.0:
                    tried.append(dict(model='truncated', weights=None, eaves=float(c2[0]), slope=float(c2[1]), mad=m2, t_deck=tmv, t_max=tm_max,
                                      keep=k2, tt=tt, vv=vv))
    if not holes:
        pg = planar_gable_fit(footprint, xy, v)
        if pg is not None:
            tried.append(pg)
    valid = [r for r in tried if PITCH_MIN <= r['slope'] <= PITCH_MAX and math.isfinite(r['mad'])]
    # a hip t-field with ~zero slope is a flat roof (buildings_ndsm_v1 can label such roofs 'hipped' with a ~0 deg pitch)
    flat = [r for r in tried if r['model'] == 'hipped' and abs(r['slope']) < PITCH_MIN and math.isfinite(r['mad'])]
    fmad = min((r['mad'] for r in flat), default=math.inf)
    if fmad <= 0.6 and (not valid or fmad < 0.8 * min(r['mad'] for r in valid)):
        return dict(status='flat', mad_m=round(fmad, 3), eaves_m=round(float(np.percentile(v, 60)), 2),
                    tried={r['model']: _fin(r['mad']) for r in tried})
    if not valid:
        return dict(status='no_pitched_model', tried={r['model']: _fin(r['mad']) for r in tried})
    simple = [r for r in valid if r['model'] != 'truncated']
    best = min(valid, key=lambda r: r['mad'])
    if best['model'] == 'truncated' and simple and best['mad'] > 0.75 * min(r['mad'] for r in simple):
        best = min(simple, key=lambda r: r['mad'])   # a deck must explain the roof clearly better than a full hip / gable
    skel = [r for r in simple if r['model'] != 'gabled_planar']
    if best['model'] == 'gabled_planar' and skel and min(r['mad'] for r in skel) <= best['mad'] * 1.1 + 0.03:
        best = min(skel, key=lambda r: r['mad'])   # same evidence: the skeleton form has clean hips / gable ends
    if prefer and simple:
        pref = [r for r in simple if r['model'].startswith(prefer)]
        if pref and min(r['mad'] for r in pref) <= best['mad'] * 1.05 + 0.02:
            best = min(pref, key=lambda r: r['mad'])
    top_t = best['t_deck'] if best['t_deck'] else best['t_max']
    ridge_model = best['eaves'] + best['slope'] * top_t
    inl = best['vv'][best['keep']] if best['keep'].sum() >= 6 else best['vv']
    ridge_meas = float(np.percentile(inl, 97))
    eaves = float(np.clip(best['eaves'], p[5] - 0.4, max(p[5] - 0.4, ridge_meas - 0.8)))
    # ridge: the inliers' p97 (1 m nDSM rounds the ridge peak, the eroded sample extrapolates to the eaves) unless the
    # model disagrees by more than a metre
    ridge = ridge_meas if abs(ridge_meas - ridge_model) <= 1.0 else ridge_model
    slope = (ridge - eaves) / top_t if top_t > 1e-6 else best['slope']
    slope = float(np.clip(slope, PITCH_MIN, PITCH_MAX))
    return dict(status='ok', model=best['model'], form='gabled' if best['model'].startswith('gabled') else 'hipped',
                weights=best['weights'], eaves_m=round(eaves, 2), slope=round(slope, 4), pitch_deg=round(math.degrees(math.atan(slope)), 1),
                t_deck_m=round(best['t_deck'], 3) if best['t_deck'] else None, t_max_m=round(best['t_max'], 3),
                ridge_m=round(eaves + slope * top_t, 2), ridge_p97_m=round(ridge_meas, 2), mad_m=round(best['mad'], 3),
                inliers=int(best['keep'].sum()), samples=int(len(best['vv'])), planar=best.get('planar'),
                tried={(r['model'] + (f"@{r['t_deck']:.1f}" if r['t_deck'] else '')): _fin(r['mad']) for r in tried})


# ------------------------------------------------------------------------------------------------ courtyard groups
def clip_to_piece(V, T, piece, eaves):
    """Triangles of a group roof (V, T) clipped to one piece polygon; z from each triangle's plane. Returns V, T."""
    from roof_skeleton_v2 import triangulate_polygon
    import shapely
    out_v = []; out_t = []
    piece = piece.buffer(0)
    for i in range(0, len(T), 3):
        a, b, c = (np.asarray(V[k], float) for k in T[i:i + 3])
        tri = Polygon([a[:2], b[:2], c[:2]])
        if not tri.is_valid or tri.area < 1e-10 or not tri.intersects(piece):
            continue
        g = tri.intersection(piece)
        geoms = [x for x in getattr(g, 'geoms', [g]) if x.geom_type == 'Polygon' and x.area > 1e-8]
        M = np.array([[a[0], a[1], 1], [b[0], b[1], 1], [c[0], c[1], 1]])
        coef = np.linalg.solve(M, np.array([a[2], b[2], c[2]]))
        for x in geoms:
            for t3 in triangulate_polygon(list(x.exterior.coords)[:-1], [list(h.coords)[:-1] for h in x.interiors]):
                base = len(out_v)
                pts = [list(p) for p in t3]
                if rs._area(pts) < 0:
                    pts = [pts[0], pts[2], pts[1]]
                for px, py in pts:
                    out_v.append([px, py, float(coef[0] * px + coef[1] * py + coef[2])])
                out_t += [base, base + 1, base + 2]
    return _dedupe(out_v, out_t)


def piece_wall_ring(footprint, V, T, eaves, boundary, tol=0.05):
    """Footprint order; points on the group outline at the eaves, points on cut edges (inside the group) follow the roof
    surface, with the roof creases crossing each cut edge inserted."""
    ring = [tuple(map(float, p[:2])) for p in footprint]
    Va = np.asarray(V, float); Ta = np.asarray(T, int).reshape(-1, 3)

    def z_at(pts):
        z = rs.surface(Va, Ta, np.asarray(pts, float))
        return np.where(np.isfinite(z), z, eaves)

    def on_boundary(p, q):
        return boundary.distance(Point(p)) < tol and boundary.distance(Point(q)) < tol and boundary.distance(Point((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)) < tol
    edges = set()
    for k in range(len(Ta)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            i, j = sorted((Ta[k, a], Ta[k, b])); edges.add((i, j))
    out = []
    for i, p in enumerate(ring):
        q = ring[(i + 1) % len(ring)]
        if on_boundary(p, p):
            out.append([p[0], p[1], eaves])
        else:
            inner = Polygon(ring).buffer(-0.02)
            # sample slightly inside the piece (the surface is defined there)
            c = np.array(inner.exterior.interpolate(inner.exterior.project(Point(p))).coords[0]) if not inner.is_empty else np.array(p)
            out.append([p[0], p[1], float(z_at([c])[0])])
        if on_boundary(p, q):
            continue
        seg = LineString([p, q]); L = seg.length
        if L < 0.2:
            continue
        ins = []
        for i0, j0 in edges:
            e = LineString([Va[i0, :2], Va[j0, :2]])
            x = seg.intersection(e)
            if x.geom_type == 'Point':
                u = seg.project(x)
                if 0.05 < u < L - 0.05:
                    ins.append(u)
        if not ins:
            continue
        ins = sorted(set(round(u, 4) for u in ins))
        pts = [seg.interpolate(u).coords[0] for u in ins]
        inner = Polygon(ring).buffer(-0.02)
        probe = [inner.exterior.interpolate(inner.exterior.project(Point(xy))).coords[0] if not inner.is_empty else xy for xy in pts]
        zs = z_at(probe)
        for (x, y), z in zip(pts, zs):
            out.append([float(x), float(y), float(z)])
    # drop collinear (in the wall plane) inserted points
    clean = []
    n = len(out)
    orig = {(round(p[0], 6), round(p[1], 6)) for p in ring}
    for k, p in enumerate(out):
        if (round(p[0], 6), round(p[1], 6)) in orig:
            clean.append(p); continue
        a = out[k - 1]; b = out[(k + 1) % n]
        da = math.dist(a[:2], p[:2]); db = math.dist(p[:2], b[:2])
        if da + db < 1e-9:
            continue
        zi = a[2] + (b[2] - a[2]) * da / (da + db)
        if abs(zi - p[2]) > 0.02:
            clean.append(p)
    return clean
