"""MIT. Shape labels v1: the actual shape of every labelled object, not just a box, and a choice of when ground truth
exists (always, or only while the object is in line of sight of the camera and/or the radar). docs/SHAPE_LABELS_V1.md.

Runs after tools/labels_v1.py on a run rendered with -TTLabels (the label pass also writes labels/shapes/meshes.*, and
labels/radar_view/*.json when -TTRadarGeometry / -TTRadarLook is given). CPU only, no Unreal.

Usage: shape_labels_v1.py <run> [--visibility always|camera|radar|either|both] [--min-camera-px 1] [--min-radar-px 1]
                               [--frames N] [--sar-plane-up M] [--no-hull] [--vis DIR]

Per object and label frame (labels/shapes/<frame>.json, format truthtracks_shapes_v1):
  camera.modal      polygons (pixel-corner / COCO convention) + COCO compressed RLE of the rendered instance mask
  camera.amodal     polygons of the full silhouette (object mesh projected and rasterised; above the water surface for
                    boats), unclipped bbox, pixels in / outside the image
  world.hull_enu    convex hull vertices of the posed mesh (oriented 3D hull, ENU m); world.box3d = posed mesh box
  world.footprint   plan-view outline of the posed mesh (ENU m polygons + lon/lat)
  radar.view        modal / amodal silhouettes seen from the radar (metres in the plane normal to the line of sight)
  radar.sar_layover where the object's echoes land on the SAR ground plane (same range + same Doppler as each mesh point)
  radar.sar_shadow  ground region hidden from the radar by the object (mesh projected along the line of sight)
  visibility        in_frame_fraction, camera_visible_fraction (= modal / amodal pixels), radar_visible_fraction,
                    camera_los, radar_los
plus shapes/visibility.csv (one row per target and frame, every target whatever the mode) and shapes/index.json.

Targets ("always" mode) are every tracked object of the clip (native group / track id: lane and ground vehicles, fleet
ships and aircraft, riders, wildlife, crowd people matched to their crowd track), whether or not they are seen.
Untracked scenery instances (trees, signs...) only exist where labels_v1 saw them, so they appear in camera-visible
frames only.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from numba import njit
except Exception:  # pragma: no cover - numba is in the project venv; pure-python fallback is slow but identical
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

ROOT = Path(__file__).resolve().parents[1]
FORMAT = 'truthtracks_shapes_v1'
A_WGS, E2_WGS = 6378137.0, 6.69437999014e-3
TARGET_CLASSES = {'person', 'rider', 'car', 'van', 'truck', 'bus', 'motorcycle', 'other_vehicle', 'bicycle', 'boat',
                  'aircraft', 'train', 'trailer', 'bird', 'dog', 'cat', 'cattle', 'sheep', 'goat', 'horse', 'camel',
                  'water_buffalo', 'deer', 'reindeer', 'antelope', 'zebra', 'giraffe', 'elephant', 'kangaroo', 'monkey',
                  'donkey', 'pig', 'squirrel'}
WATER_CLASSES = ('water_sea', 'water_inland', 'water_lake', 'water_river')
MODES = ('always', 'camera', 'radar', 'either', 'both')
NEAR_M = 0.05
BOX_TRIS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                     [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)
BOX_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


# ------------------------------------------------------------------------------------------------ io helpers
def read_csv(path):
    if not Path(path).is_file():
        return []
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_pieces(path):
    """pieces_*.csv -> {frame: dict of arrays} (frame -1 = static pieces)."""
    by = defaultdict(list)
    for r in read_csv(path):
        by[int(r['frame'])].append(r)
    out = {}
    for f, rs in by.items():
        out[f] = dict(
            comp=np.array([int(r['component']) for r in rs]), inst=np.array([int(r['instance']) for r in rs]),
            cls=np.array([int(r['class_id']) for r in rs]), group=[r['group'] for r in rs],
            c=np.array([[float(r['center_e_m']), float(r['center_n_m']), float(r['center_u_m'])] for r in rs]),
            ax=np.array([[[float(r[f'a{a}_{k}']) for k in 'enu'] for a in 'xyz'] for r in rs]),
            h=np.array([[float(r['half_x_m']), float(r['half_y_m']), float(r['half_z_m'])] for r in rs]))
    return out


class Meshes:
    """labels/shapes/meshes.json + meshes.bin (written by the label pass): component -> local triangle mesh + box."""

    def __init__(self, labels_dir):
        self.comp = {}
        self.cache = {}
        idx = Path(labels_dir) / 'shapes/meshes.json'
        if not idx.is_file():
            self.available = False
            return
        self.available = True
        j = load_json(idx)
        self.bin = np.memmap(Path(labels_dir) / 'shapes/meshes.bin', dtype=np.uint8, mode='r')
        self.meshes = {m['id']: m for m in j['meshes']}
        for c in j['components']:
            self.comp[int(c['component'])] = (int(c['mesh']), np.array(c['box_center_m'], float), np.array(c['box_extent_m'], float))
        self.max_triangles = j.get('max_triangles')

    def mesh(self, mid):
        if mid not in self.cache:
            m = self.meshes[mid]
            v = np.frombuffer(self.bin, np.float32, m['vertices'] * 3, int(m['vertex_offset'])).reshape(-1, 3).astype(float)
            t = np.frombuffer(self.bin, np.uint32, m['triangles'] * 3, int(m['index_offset'])).reshape(-1, 3).astype(np.int64)
            self.cache[mid] = (v, t)
        return self.cache[mid]

    def posed(self, comp, c, ax, h):
        """Posed ENU vertices + triangles of one piece; the oriented box itself when the component has no mesh."""
        e = self.comp.get(int(comp))
        if e is None:
            return c + (BOX_CORNERS * h) @ ax, BOX_TRIS, 'box'
        v, t = self.mesh(e[0])
        s = h / np.maximum(e[2], 1e-9)
        return c + ((v - e[1]) * s) @ ax, t, 'mesh'


class LocalGeo:
    """Scene ENU <-> lon/lat (inverse of tools/prepare_scene.py local_point, as tools/track_export_v1.py Geo)."""

    def __init__(self, man):
        o = man.get('origin') or {}
        self.lat0 = float(o.get('latitude', man.get('latitude', 0.0)))
        self.lon0 = float(o.get('longitude', man.get('longitude', 0.0)))
        phi = math.radians(self.lat0)
        den = 1 - E2_WGS * math.sin(phi) ** 2
        self.M = A_WGS * (1 - E2_WGS) / den ** 1.5
        self.N = A_WGS / math.sqrt(den)
        self.cos0 = max(1e-9, math.cos(phi))

    def lonlat(self, en):
        en = np.asarray(en, float)
        return np.stack([self.lon0 + np.degrees(en[:, 0] / (self.N * self.cos0)), self.lat0 + np.degrees(en[:, 1] / self.M)], 1)


# ------------------------------------------------------------------------------------------------ raster / vector
@njit(cache=True)
def raster_triangles(xy, tris, h, w, out):
    """Mark pixels whose centre (x + 0.5, y + 0.5 in pixel-corner coordinates) is inside any triangle."""
    for k in range(tris.shape[0]):
        a, b, c = tris[k, 0], tris[k, 1], tris[k, 2]
        ax, ay, bx, by, cx, cy = xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1], xy[c, 0], xy[c, 1]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area == 0.0:
            continue
        x0 = max(0, int(math.floor(min(ax, min(bx, cx)) - 0.5)))
        x1 = min(w - 1, int(math.ceil(max(ax, max(bx, cx)) - 0.5)))
        y0 = max(0, int(math.floor(min(ay, min(by, cy)) - 0.5)))
        y1 = min(h - 1, int(math.ceil(max(ay, max(by, cy)) - 0.5)))
        for py in range(y0, y1 + 1):
            fy = py + 0.5
            for px in range(x0, x1 + 1):
                fx = px + 0.5
                w0 = (bx - ax) * (fy - ay) - (by - ay) * (fx - ax)
                w1 = (cx - bx) * (fy - by) - (cy - by) * (fx - bx)
                w2 = (ax - cx) * (fy - cy) - (ay - cy) * (fx - cx)
                if area > 0:
                    if w0 >= 0 and w1 >= 0 and w2 >= 0:
                        out[py, px] = 1
                elif w0 <= 0 and w1 <= 0 and w2 <= 0:
                    out[py, px] = 1


def mask_polygons(mask, transform=None, simplify=0.0, digits=2):
    """Binary mask -> list of {'exterior': [[x, y], ...], 'holes': [[[x, y], ...], ...]} (exact pixel edges, then an
    optional topology-preserving simplification). transform: rasterio Affine (default: pixel-corner coordinates)."""
    from rasterio import features
    from rasterio.transform import Affine
    from shapely.geometry import shape
    if not mask.any():
        return []
    tr = transform or Affine.identity()
    parts = []
    for geom, val in features.shapes(mask.astype(np.uint8), mask=mask.astype(bool), connectivity=8, transform=tr):
        if not val:
            continue
        g = shape(geom)
        if simplify > 0:
            g = g.simplify(simplify, preserve_topology=True)
        if g.is_empty:
            continue
        for p in getattr(g, 'geoms', [g]):
            parts.append({'exterior': np.round(np.asarray(p.exterior.coords), digits).tolist(),
                          'holes': [np.round(np.asarray(r.coords), digits).tolist() for r in p.interiors]})
    parts.sort(key=lambda p: -len(p['exterior']))
    return parts


def coco_polygons(parts):
    """COCO 'segmentation' polygon list: flat exterior rings (holes are only exact in the RLE)."""
    return [[c for xy in p['exterior'][:-1] for c in xy] for p in parts if len(p['exterior']) >= 4]


def rle_encode(mask):
    """COCO compressed RLE ({'size': [h, w], 'counts': str}) of a binary mask, pycocotools-compatible."""
    h, w = mask.shape
    m = np.asarray(mask, bool).ravel(order='F')
    d = np.flatnonzero(np.diff(m.astype(np.int8))) + 1
    runs = np.diff(np.concatenate([[0], d, [m.size]]))
    counts = list(runs) if (m.size and not m[0]) else [0] + list(runs)
    s = []
    for i, x in enumerate(counts):
        x = int(x)
        if i > 2:
            x -= int(counts[i - 2])
        more = True
        while more:
            c = x & 0x1f
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            s.append(chr(c + 48))
    return {'size': [int(h), int(w)], 'counts': ''.join(s)}


def rle_decode(rle):
    h, w = rle['size']
    counts, p, s = [], 0, rle['counts']
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    m = np.zeros(h * w, bool)
    pos, val = 0, False
    for c in counts:
        m[pos:pos + c] = val
        pos += c
        val = not val
    return m.reshape((h, w), order='F')


def ground_outline(xy, tris, res=None):
    """Union of 2D triangles (metres) -> polygons, via a raster at `res` metres (default: extent / 400, 5-50 cm)."""
    from rasterio.transform import Affine
    if len(tris) == 0:
        return [], 0.0
    used = np.zeros(len(xy), bool)   # vertices referenced by triangles (O(n); np.unique was the hot spot)
    used[tris.ravel()] = True
    lo, hi = xy[used].min(0), xy[used].max(0)
    ext = float(max(hi - lo))
    res = res or min(0.5, max(0.05, ext / 400.0))
    e0, n1 = lo[0] - 2 * res, hi[1] + 2 * res
    w = int(math.ceil((hi[0] - lo[0]) / res)) + 4
    h = int(math.ceil((hi[1] - lo[1]) / res)) + 4
    pix = np.stack([(xy[:, 0] - e0) / res, (n1 - xy[:, 1]) / res], 1)
    m = np.zeros((h, w), np.uint8)
    raster_triangles(pix, tris, h, w, m)
    parts = mask_polygons(m, Affine(res, 0, e0, 0, -res, n1), simplify=res, digits=3)
    return parts, float(m.sum()) * res * res


# ------------------------------------------------------------------------------------------------ geometry
def clip_above(v, t, z):
    """Triangles clipped to up >= z (water surface). Returns (vertices, triangles)."""
    above = v[:, 2] >= z
    keep = above[t].all(1)
    part = above[t].any(1) & ~keep
    out_v = [v]
    out_t = [t[keep]]
    nv = len(v)
    for tri in t[part]:
        poly = []
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            pa, pb = v[a], v[b]
            if pa[2] >= z:
                poly.append(pa)
            if (pa[2] >= z) != (pb[2] >= z):
                s = (z - pa[2]) / (pb[2] - pa[2])
                poly.append(pa + s * (pb - pa))
        if len(poly) >= 3:
            base = nv
            out_v.append(np.array(poly))
            nv += len(poly)
            out_t.append(np.array([[base, base + i, base + i + 1] for i in range(1, len(poly) - 1)], np.int64))
    return np.concatenate(out_v), np.concatenate([x for x in out_t if len(x)] or [np.zeros((0, 3), np.int64)])


def convex_hull(v):
    from scipy.spatial import ConvexHull, QhullError
    try:
        hull = ConvexHull(v)
        return v[hull.vertices]
    except (QhullError, ValueError):
        lo, hi = v.min(0), v.max(0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def oriented_box(v, ax_hint):
    """Box of posed vertices in the main piece's axes (centre, axes, half extents)."""
    loc = v @ ax_hint.T
    lo, hi = loc.min(0), loc.max(0)
    return {'center': np.round(((lo + hi) / 2) @ ax_hint, 4).tolist(), 'axes': np.round(ax_hint, 6).tolist(),
            'half': np.round((hi - lo) / 2, 4).tolist()}


def sar_ground(p, S, V, z0):
    """Ground point (up = z0) at the same range and the same Doppler (along-track coordinate) as each point p, seen
    from radar position S moving with velocity V: where a SAR image formed on that plane puts the echo (layover)."""
    vh = V / max(np.linalg.norm(V), 1e-9)
    d = p - S
    R2 = (d * d).sum(1)
    D = d @ vh
    dz = z0 - S[2]
    # unknown horizontal (dx, dy): vh_x dx + vh_y dy = D - vh_z dz ; dx^2 + dy^2 = R^2 - dz^2
    a = np.array([vh[0], vh[1]])
    na = max(np.linalg.norm(a), 1e-9)
    an = a / na
    perp = np.array([-an[1], an[0]])
    c = (D - vh[2] * dz) / na
    r2 = np.maximum(R2 - dz * dz - c * c, 0.0)
    r = np.sqrt(r2)
    base = S[:2] + an * c[:, None]
    g1, g2 = base + perp * r[:, None], base - perp * r[:, None]
    pick = ((g1 - p[:, :2]) ** 2).sum(1) <= ((g2 - p[:, :2]) ** 2).sum(1)
    return np.where(pick[:, None], g1, g2)


def los_project(p, los, z0):
    """Points slid along the radar line of sight down to up = z0 (shadow cast on the ground plane)."""
    s = (p[:, 2] - z0) / max(los[2], 1e-6)
    return p[:, :2] - los[None, :2] * s[:, None]


# ------------------------------------------------------------------------------------------------ run inputs
class RadarGeometry:
    def __init__(self, labels_dir):
        self.samples = []
        p = Path(labels_dir) / 'radar_geometry.json'
        if p.is_file():
            j = load_json(p)
            self.samples = sorted((float(s['time_s']), np.array(s['radar_enu_m'], float),
                                   np.array(s['radar_velocity_enu_mps'], float) if 'radar_velocity_enu_mps' in s else None)
                                  for s in j.get('samples', []))

    def at(self, t):
        if not self.samples:
            return None, None
        ts = np.array([s[0] for s in self.samples])
        P = np.array([s[1] for s in self.samples])
        if len(ts) == 1:
            return P[0], self.samples[0][2]
        pos = np.array([np.interp(t, ts, P[:, k]) for k in range(3)])
        if self.samples[0][2] is not None:
            Vs = np.array([s[2] for s in self.samples])
            return pos, np.array([np.interp(t, ts, Vs[:, k]) for k in range(3)])
        i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        return pos, (P[i] - P[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)


def crowd_lookup(run_dir):
    rows = read_csv(Path(run_dir) / 'crowd_tracks.csv')
    by_t = defaultdict(list)
    for r in rows:
        by_t[round(float(r['time_s']), 6)].append(r)
    times = np.array(sorted(by_t))
    return by_t, times


def crowd_keys(pieces, person_id, by_t, times, t):
    """Instanced crowd bodies (no native group): nearest crowd track at the label time (<= 0.6 m), as labels_v1."""
    keys = list(pieces['group'])
    if not len(times):
        return keys
    k = int(np.argmin(np.abs(times - t)))
    rows = by_t[times[k]]
    cand = [i for i in range(len(keys)) if pieces['cls'][i] == person_id and not keys[i]]
    if not cand or not rows:
        return keys
    from scipy.spatial import cKDTree
    xy = np.array([[float(r['east_m']), float(r['north_m'])] for r in rows])
    d, j = cKDTree(xy).query(pieces['c'][cand][:, :2])
    for i, dd, jj in zip(cand, d, j):
        if dd < 0.6:
            keys[i] = rows[jj]['target_id']
    return keys


def camera_rows(labels_dir):
    out = {}
    for r in read_csv(Path(labels_dir) / 'label_samples.csv'):
        K = np.array([[float(r['fx']), 0, float(r['cx'])], [0, float(r['fy']), float(r['cy'])], [0, 0, 1]])
        M = np.array([[float(r[f'world_to_camera_{i}{j}']) for j in range(4)] for i in range(3)])
        out[int(r['frame'])] = dict(K=K, R=M[:, :3], t=M[:, 3], time_s=float(r['time_s']))
    return out


def project(v, cam):
    pc = v @ cam['R'].T + cam['t']
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = cam['K'][0, 0] * pc[:, 0] / z + cam['K'][0, 2] + 0.5   # +0.5: pixel-corner (COCO) coordinates
        w = cam['K'][1, 1] * pc[:, 1] / z + cam['K'][1, 2] + 0.5
    return np.stack([u, w], 1), z


def water_level(mask, semantic, depth, cam, water_ids, ring=4):
    """Median height of the water pixels around a visible object (None if none are visible)."""
    if depth is None or semantic is None or not mask.any():
        return None
    from scipy.ndimage import binary_dilation
    near = binary_dilation(mask, iterations=ring) & ~mask & np.isin(semantic, list(water_ids)) & np.isfinite(depth)
    ys, xs = np.nonzero(near)
    if len(xs) < 8:
        return None
    z = depth[ys, xs].astype(float)
    K = cam['K']
    pc = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    pw = (pc - cam['t']) @ cam['R']
    return float(np.median(pw[:, 2]))


def radar_view_polys(t, simplify=True):
    """Radar view masks (row-major run lengths in the crop) -> polygons in metres in the plane normal to the line of
    sight: x = along `right_enu`, y = along `up_enu`, origin = the target centre's projection."""
    from rasterio.transform import Affine
    if 'crop_xywh' not in t:
        return {}
    x0, y0, cw, ch = t['crop_xywh']
    n, res = t['size_px'], t['pixel_m']
    tr = Affine(res, 0, (x0 - n / 2) * res, 0, -res, (n / 2 - y0) * res)
    out = {}
    for name in ('amodal', 'modal'):
        runs = t.get(name + '_rle') or []
        m = np.zeros(cw * ch, np.uint8)
        pos, val = 0, 0
        for r in runs:
            if val:
                m[pos:pos + r] = 1
            pos += r
            val ^= 1
        out[name] = mask_polygons(m.reshape(ch, cw), tr, simplify=res if simplify else 0, digits=3)
    return out


# ------------------------------------------------------------------------------------------------ main pass
def process(run, mode='always', min_camera_px=1, min_radar_px=1, max_frames=None, sar_plane_up=None, hull=True,
            simplify_px=0.75, vis_dir=None, log=print):
    run = Path(run)
    L = run / 'labels'
    out_dir = L / 'shapes'
    out_dir.mkdir(parents=True, exist_ok=True)
    tax = load_json(ROOT / 'data/labels/labels_v1.json') if (ROOT / 'data/labels/labels_v1.json').is_file() else load_json(L / 'labels_v1.json')
    cls_name = {c['id']: c['name'] for c in tax['classes']}
    by_name = {c['name']: c['id'] for c in tax['classes']}
    water_ids = {by_name[w] for w in WATER_CLASSES if w in by_name}
    man = load_json(run / 'manifest.json') if (run / 'manifest.json').is_file() else {}
    geo = LocalGeo(man)
    meshes = Meshes(L)
    cams = camera_rows(L)
    lab_man = load_json(L / 'labels_manifest.json') if (L / 'labels_manifest.json').is_file() else {}
    W, H = int(lab_man.get('image_width', 0)), int(lab_man.get('image_height', 0))
    static = load_pieces(L / 'pieces_static.csv').get(-1)
    if static is not None and (run / 'scene.json').is_file():
        # same static track ids as labels_v1 (parked lot cars parked_<n>, re-populated static vehicles static_<id>)
        import sys
        sys.path.insert(0, str(ROOT / 'tools'))
        import industrial_labels_v1, removed_objects_labels_v1
        scene = json.loads((run / 'scene.json').read_text(encoding='utf-8-sig'))
        industrial_labels_v1.assign_parked(static, scene, by_name)
        removed_objects_labels_v1.assign_static(static, scene, by_name)
    dynamic = load_pieces(L / 'pieces_dynamic.csv')
    radar_geo = RadarGeometry(L)
    has_radar = (L / 'radar_view').is_dir() and any((L / 'radar_view').glob('*.json'))
    if mode in ('radar', 'both', 'either') and not has_radar:
        raise SystemExit('visibility mode %r needs a radar line-of-sight pass (render with -TTRadarGeometry or -TTRadarLook)' % mode)
    crowd_t, crowd_times = crowd_lookup(run)
    person = by_name.get('person', -1)
    target_ids = {by_name[c] for c in TARGET_CLASSES if c in by_name}
    frames = sorted(cams)
    if max_frames:
        frames = frames[:max_frames]
    static_groups = defaultdict(list)
    if static is not None:
        for i, g in enumerate(static['group']):
            if g and static['cls'][i] in target_ids:
                static_groups[g].append(i)
    vis_rows, totals = [], defaultdict(int)
    static_cache = {}   # static targets (parked cars...) do not move: posed mesh, world shapes, look-direction SAR outlines
    log('shape labels: %d frames, meshes=%s (%d components), radar view=%s, mode=%s' %
        (len(frames), meshes.available, len(meshes.comp), has_radar, mode))
    for f in frames:
        cam = cams[f]
        t = cam['time_s']
        boxes = load_json(L / ('boxes/%06d.json' % f)) if (L / ('boxes/%06d.json' % f)).is_file() else {'instances': []}
        inst_img = np.array(Image.open(L / ('instance/%06d.png' % f))) if (L / ('instance/%06d.png' % f)).is_file() else None
        sem = np.array(Image.open(L / ('semantic/%06d.png' % f))) if (L / ('semantic/%06d.png' % f)).is_file() else None
        npz = L / ('frames/%06d.npz' % f)
        depth = None
        if npz.is_file():
            with np.load(npz) as z:
                depth = z['depth_m']
        if not W and inst_img is not None:
            H, W = inst_img.shape
        rv = load_json(L / ('radar_view/%06d.json' % f)) if (L / ('radar_view/%06d.json' % f)).is_file() else None
        rv_by = {x['group']: x for x in (rv or {}).get('targets', [])}
        S, V = radar_geo.at(t)
        dyn = dynamic.get(f)
        # ---- target registry for this frame: key -> list of (pieces dict, row index)
        members = defaultdict(list)
        if dyn is not None:
            keys = crowd_keys(dyn, person, crowd_t, crowd_times, t)
            for i, k in enumerate(keys):
                if k and dyn['cls'][i] in target_ids:
                    members[k].append((dyn, i))
        for g, idx in static_groups.items():
            members[g].extend((static, i) for i in idx)
        lab_by_track = {}
        lab_untracked = []
        for inst in boxes['instances']:
            if inst.get('track_id'):
                lab_by_track.setdefault(inst['track_id'], []).append(inst)
            else:
                lab_untracked.append(inst)
        objects = []

        def shape_for(key, parts, labs):
            # posed geometry
            main = max(parts, key=lambda pr: float(np.prod(pr[0]['h'][pr[1]])))
            is_static = static is not None and all(P is static for P, _ in parts)
            sc = static_cache.get(key) if is_static else None
            if sc is None:
                vs, ts, src, off = [], [], set(), 0
                for P, i in parts:
                    v, tri, s = meshes.posed(P['comp'][i], P['c'][i], P['ax'][i], P['h'][i])
                    vs.append(v)
                    ts.append(tri + off)
                    off += len(v)
                    src.add(s)
                v = np.concatenate(vs)
                tri = np.concatenate(ts)
                if is_static:
                    sc = static_cache[key] = {'v': v, 'tri': tri, 'src': src}
            else:
                v, tri, src = sc['v'], sc['tri'], sc['src']
            cid = int(main[0]['cls'][main[1]])
            cname = cls_name.get(cid, str(cid))
            if labs:
                cname = labs[0].get('class_name', cname)
            o = {'target_id': key, 'class': cname, 'track_id': key if key in members or labs and labs[0].get('track_id') else None,
                 'instance_ids': [x['id'] for x in labs], 'shape_source': 'mesh' if src == {'mesh'} else ('box' if src == {'box'} else 'mesh+box')}
            # world shapes
            world = sc.get('world') if sc is not None else None
            if world is None:
                world = {'box3d_enu': oriented_box(v, main[0]['ax'][main[1]])}
                if hull:
                    world['hull_enu'] = np.round(convex_hull(v), 3).tolist()
                fp, area = ground_outline(v[:, :2], tri)
                world['footprint_enu'] = fp
                world['footprint_lonlat'] = [{'exterior': np.round(geo.lonlat(np.array(p['exterior'])), 9).tolist(),
                                              'holes': [np.round(geo.lonlat(np.array(h)), 9).tolist() for h in p['holes']]} for p in fp]
                world['footprint_area_m2'] = round(area, 3)
                if sc is not None:
                    sc['world'] = world
            o['world'] = world
            # camera: modal from the rendered instance mask
            modal = np.zeros((H, W), bool) if H and W else None
            if inst_img is not None:
                for x in labs:
                    modal |= inst_img == x['id']
            camera_px = int(modal.sum()) if modal is not None else 0
            cam_o = {}
            if camera_px:
                ys, xs = np.nonzero(modal)
                cam_o['modal'] = {'polygons': mask_polygons(modal, simplify=simplify_px), 'rle': rle_encode(modal),
                                  'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], 'pixels': camera_px}
                cam_o['modal']['coco_polygons'] = coco_polygons(cam_o['modal']['polygons'])
            # camera: amodal from the posed mesh (above the water surface for boats when the water around is seen)
            wl = None
            if cname == 'boat' and camera_px:
                wl = water_level(modal, sem, depth, cam, water_ids)
            va, ta = (clip_above(v, tri, wl) if wl is not None else (v, tri))
            uv, z = project(va, cam)
            front = (z[ta] > NEAR_M).all(1)
            amodal_px = in_px = 0
            in_frame = 0.0
            if front.any() and W and H:
                tf = ta[front]
                used = np.zeros(len(uv), bool)
                used[tf.ravel()] = True
                lo, hi = uv[used].min(0), uv[used].max(0)
                gx0, gy0 = max(math.floor(lo[0]), -W), max(math.floor(lo[1]), -H)
                gx1, gy1 = min(math.ceil(hi[0]), 2 * W), min(math.ceil(hi[1]), 2 * H)
                if gx1 > gx0 and gy1 > gy0:
                    m = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
                    raster_triangles(uv - [gx0, gy0], tf, m.shape[0], m.shape[1], m)
                    amodal_px = int(m.sum())
                    ix0, iy0 = max(0, -gx0), max(0, -gy0)
                    ix1, iy1 = min(m.shape[1], W - gx0), min(m.shape[0], H - gy0)
                    in_px = int(m[iy0:iy1, ix0:ix1].sum()) if ix1 > ix0 and iy1 > iy0 else 0
                    in_frame = in_px / amodal_px if amodal_px else 0.0
                    if amodal_px:
                        from rasterio.transform import Affine
                        polys = mask_polygons(m, Affine(1, 0, gx0, 0, 1, gy0), simplify=simplify_px)
                        cam_o['amodal'] = {'polygons': polys, 'coco_polygons': coco_polygons(polys),
                                           'bbox_xyxy_unclipped': [round(float(lo[0]), 2), round(float(lo[1]), 2), round(float(hi[0]), 2), round(float(hi[1]), 2)],
                                           'pixels': amodal_px, 'pixels_in_image': in_px,
                                           'canvas_clipped': bool(lo[0] < -W or lo[1] < -H or hi[0] > 2 * W or hi[1] > 2 * H),
                                           'near_clipped': bool(not front.all()), 'water_level_up_m': None if wl is None else round(wl, 3)}
            cam_vis = min(1.0, camera_px / amodal_px) if amodal_px else (1.0 if camera_px else 0.0)
            o['camera'] = cam_o
            # radar
            r = rv_by.get(key)
            radar_px = int(r.get('modal_px', 0)) if r else 0
            rad_o = {}
            if r is not None:
                rad_o['visible_fraction'] = round(float(r.get('visible_fraction', 0.0)), 4)
                rad_o['amodal_px'], rad_o['modal_px'] = int(r.get('amodal_px', 0)), radar_px
                rad_o['submerged_px'] = int(r.get('submerged_px', 0))
                rad_o['los_enu'] = r.get('los_enu')
                if r.get('below_horizon'):
                    rad_o['below_horizon'] = True
                else:
                    rad_o['view'] = dict(radar_view_polys(r), pixel_m=r.get('pixel_m'), right_enu=r.get('right_enu'), up_enu=r.get('up_enu'))
            los = np.array(r['los_enu'], float) if r and r.get('los_enu') else (None if S is None else (S - v.mean(0)) / np.linalg.norm(S - v.mean(0)))
            if los is not None and los[2] > 0.0017:
                z0 = sar_plane_up if sar_plane_up is not None else (wl if wl is not None else float(v[:, 2].min()))
                if S is not None and V is not None and np.linalg.norm(V) > 1e-3:
                    lay = sar_ground(v, S, V, z0)
                    rr = np.linalg.norm(v - S, axis=1)
                    at = (v - S) @ (V / np.linalg.norm(V))
                    rad_o['slant_range_m'] = [round(float(rr.min()), 3), round(float(rr.max()), 3)]
                    rad_o['along_track_m'] = [round(float(at.min()), 3), round(float(at.max()), 3)]
                    rad_o['layover_model'] = 'iso_range_doppler'
                else:  # radar infinitely far along the look direction: layover = height x tan(elevation) toward the radar
                    hz = los[:2] / max(np.linalg.norm(los[:2]), 1e-9)
                    lay = None
                    rad_o['layover_model'] = 'far_field_look_direction'
                rad_o['sar_plane_up_m'] = round(float(z0), 3)
                ck = (tuple(np.round(los, 9)), round(float(z0), 6))   # constant look + plane: reuse for static targets
                if lay is None and sc is not None and sc.get('sar_key') == ck:
                    rad_o['sar_layover_enu'], rad_o['sar_shadow_enu'] = sc['sar']
                else:
                    if lay is None:
                        lay = v[:, :2] + hz[None] * ((v[:, 2] - z0) * los[2] / max(np.linalg.norm(los[:2]), 1e-9))[:, None]
                        cacheable = sc is not None
                    else:
                        cacheable = False
                    rad_o['sar_layover_enu'], _ = ground_outline(lay, tri)
                    rad_o['sar_shadow_enu'], _ = ground_outline(los_project(v, los, z0), tri)
                    if cacheable:
                        sc['sar_key'], sc['sar'] = ck, (rad_o['sar_layover_enu'], rad_o['sar_shadow_enu'])
            o['radar'] = rad_o
            o['visibility'] = {'in_frame_fraction': round(in_frame, 4), 'camera_px': camera_px, 'camera_amodal_px': amodal_px,
                               'camera_visible_fraction': round(cam_vis, 4),
                               'radar_visible_fraction': rad_o.get('visible_fraction'), 'radar_px': radar_px if r else None,
                               'camera_los': camera_px >= min_camera_px, 'radar_los': bool(r) and radar_px >= min_radar_px}
            return o

        for key in sorted(members):
            o = shape_for(key, members[key], lab_by_track.get(key, []))
            objects.append(o)
        seen_keys = set(members)
        for tid, labs in lab_by_track.items():   # tracked instances without pieces this frame (should not happen)
            if tid not in seen_keys:
                lab_untracked.extend(labs)
        for inst in lab_untracked:   # untracked scenery: shapes only where labels_v1 saw it
            parts = []
            k = inst.get('key', '')
            if k[:1] in 'sd' and '_' in k:
                try:
                    comp, ii = int(k[1:].split('_')[0]), int(k.split('_')[1])
                    P = static if k[0] == 's' else dyn
                    if P is not None:
                        sel = np.flatnonzero((P['comp'] == comp) & (P['inst'] == ii))
                        parts = [(P, int(j)) for j in sel[:1]]
                except ValueError:
                    parts = []
            if parts:
                o = shape_for(k, parts, [inst])
                o['track_id'] = None
            else:   # no pieces (buildings): modal shape only
                modal = inst_img == inst['id'] if inst_img is not None else None
                o = {'target_id': k, 'class': inst.get('class_name'), 'track_id': None, 'instance_ids': [inst['id']],
                     'shape_source': 'mask', 'camera': {}, 'world': {}, 'radar': {}}
                px = int(modal.sum()) if modal is not None else 0
                if px:
                    ys, xs = np.nonzero(modal)
                    pol = mask_polygons(modal, simplify=simplify_px)
                    o['camera']['modal'] = {'polygons': pol, 'coco_polygons': coco_polygons(pol), 'rle': rle_encode(modal),
                                            'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], 'pixels': px}
                o['visibility'] = {'in_frame_fraction': None, 'camera_px': px, 'camera_amodal_px': None, 'camera_visible_fraction': None,
                                   'radar_visible_fraction': None, 'radar_px': None, 'camera_los': px >= min_camera_px, 'radar_los': False}
            objects.append(o)
        # ---- visibility table (every object) + mode filter
        kept = []
        for o in objects:
            vv = o['visibility']
            vis_rows.append([f, '%.6f' % t, o['target_id'], o['class'], o['track_id'] or '', ';'.join(map(str, o['instance_ids'])),
                             vv['in_frame_fraction'] if vv['in_frame_fraction'] is not None else '', vv['camera_px'],
                             vv['camera_amodal_px'] if vv['camera_amodal_px'] is not None else '',
                             vv['camera_visible_fraction'] if vv['camera_visible_fraction'] is not None else '',
                             vv['radar_px'] if vv['radar_px'] is not None else '',
                             vv['radar_visible_fraction'] if vv['radar_visible_fraction'] is not None else '',
                             int(vv['camera_los']), int(vv['radar_los'])])
            c, rr = vv['camera_los'], vv['radar_los']
            keep = {'always': o['track_id'] is not None or c, 'camera': c, 'radar': rr, 'either': c or rr, 'both': c and rr}[mode]
            if keep:
                kept.append(o)
            totals['objects'] += 1
            totals['kept'] += int(keep)
            totals['camera_los'] += int(c)
            totals['radar_los'] += int(rr)
        doc = {'format': FORMAT, 'frame': f, 'time_s': t, 'visibility_mode': mode, 'image_size': [W, H],
               'radar': None if rv is None else {'source': rv.get('source'), 'radar_enu_m': None if S is None else np.round(S, 3).tolist(),
                                                 'radar_velocity_enu_mps': None if V is None else np.round(V, 4).tolist()},
               'objects': kept}
        (out_dir / ('%06d.json' % f)).write_text(json.dumps(doc, separators=(',', ':')), encoding='utf-8')
        if vis_dir:
            visualise(run, f, doc, Path(vis_dir))
        log('frame %d: %d objects (%d kept), camera los %d, radar los %d' %
            (f, len(objects), len(kept), sum(o['visibility']['camera_los'] for o in objects), sum(o['visibility']['radar_los'] for o in objects)))
    with open(out_dir / 'visibility.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 'time_s', 'target_id', 'class', 'track_id', 'instance_ids', 'in_frame_fraction', 'camera_px',
                    'camera_amodal_px', 'camera_visible_fraction', 'radar_px', 'radar_visible_fraction', 'camera_los', 'radar_los'])
        w.writerows(vis_rows)
    index = {'format': FORMAT, 'visibility_mode': mode, 'min_camera_px': min_camera_px, 'min_radar_px': min_radar_px,
             'frames': len(frames), 'mesh_shapes': meshes.available, 'mesh_components': len(meshes.comp), 'radar_view': has_radar,
             'counts': dict(totals),
             'conventions': {
                 'camera': 'pixel-corner (COCO) coordinates: pixel (col, row) covers [col, col+1] x [row, row+1]; RLE = COCO compressed, column-major',
                 'world': 'scene ENU metres (labels_v1 / pieces frame); lon/lat by the inverse scene projection (tools/track_export_v1.py Geo)',
                 'radar_view': 'metres in the plane normal to the line of sight; x along right_enu, y along up_enu, origin = target centre',
                 'sar_layover': 'ground plane up = sar_plane_up_m (per object: water level around boats, else the object lowest point, unless --sar-plane-up); same slant range and along-track coordinate as each mesh point (radar position + velocity), or height x tan(elevation) toward the radar for a look-direction-only pass',
                 'sar_shadow': 'mesh slid along the line of sight onto the same plane (region the object hides from the radar; overlaps its own layover)',
                 'visibility_modes': {'always': 'every tracked target every frame + visible scenery', 'camera': 'camera_px >= min_camera_px',
                                      'radar': 'radar modal px >= min_radar_px', 'either': 'camera or radar', 'both': 'camera and radar'}}}
    (out_dir / 'index.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    return index


# ------------------------------------------------------------------------------------------------ preview
def visualise(run, f, doc, out):
    from PIL import ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    p = Path(run) / ('images/rgb/%06d.png' % f)
    W, H = doc['image_size']
    img = Image.open(p).convert('RGB') if p.is_file() else Image.new('RGB', (W, H), (40, 40, 40))
    if img.size != (W, H):
        img = img.resize((W, H))
    d = ImageDraw.Draw(img, 'RGBA')
    for o in doc['objects']:
        cam = o.get('camera', {})
        hue = (hash(o['target_id']) % 360)
        col = tuple(int(255 * c) for c in __import__('colorsys').hsv_to_rgb(hue / 360, 0.8, 1.0))
        for poly in cam.get('amodal', {}).get('polygons', []):
            pts = [tuple(x) for x in poly['exterior']]
            for a, b in zip(pts[::2], pts[1::2]):   # dashed outline
                d.line([a, b], fill=col + (255,), width=1)
        for poly in cam.get('modal', {}).get('polygons', []):
            d.polygon([tuple(x) for x in poly['exterior']], fill=col + (90,), outline=col + (255,))
    img.save(out / ('shapes_%06d.png' % f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--visibility', choices=MODES, default='always')
    ap.add_argument('--min-camera-px', type=int, default=1)
    ap.add_argument('--min-radar-px', type=int, default=1)
    ap.add_argument('--frames', type=int)
    ap.add_argument('--sar-plane-up', type=float, help='SAR ground plane height (ENU up, m); default per object: the water level seen around a boat, else its lowest point')
    ap.add_argument('--no-hull', action='store_true')
    ap.add_argument('--simplify-px', type=float, default=0.75)
    ap.add_argument('--vis', type=Path)
    a = ap.parse_args()
    idx = process(a.run, a.visibility, a.min_camera_px, a.min_radar_px, a.frames, a.sar_plane_up, not a.no_hull, a.simplify_px, a.vis)
    print(json.dumps({k: idx[k] for k in ('format', 'visibility_mode', 'frames', 'mesh_shapes', 'radar_view', 'counts')}, indent=1))


if __name__ == '__main__':
    main()
