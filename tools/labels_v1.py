"""MIT. Dataset labels v1 post-processor: raw label pass of a run (Saved/Runs/<run>/labels, written by the opt-in
-TTLabels pass in Source/TruthTracks/TruthLabels.cpp) -> per-frame ground truth.

Inputs (labels/): raw/<layer>/<frame>.exr (float32: label_data = stencil, scene depth cm, custom depth cm; normal = world
normal UE axes; velocity = NDC screen delta current - previous), label_samples.csv (per-frame camera at the label time),
components.json (component -> class), pieces_static.csv / pieces_dynamic.csv (oriented boxes per component instance, ENU m),
vehicle_states.csv, signal_states.csv; run files scene.json, crowd_tracks.csv, tracks.csv.

Outputs (labels/):
  semantic/<frame>.png      uint8 class id (data/labels/labels_v1.json; 0 = unlabeled, 1 = sky)
  instance/<frame>.png      uint16 instance id (0 = none; ids index instances.json)
  frames/<frame>.npz        depth_m (float32, view z, inf = sky), normal_enu (float16), flow_px (float32 x right / y down,
                            previous -> current, pixels), gpu_flow_px, snow (bool, snow-covered geometry), stencil
                            v1.1 (truthtracks_labels_v1_1, superset): glass (uint8 0 none / 1 facade glazing / 2 vehicle window /
                            3 other glass), depth_behind_glass_m (float32, first opaque surface behind a pane, NaN elsewhere),
                            wet / puddle / snow_cover / slush (float16 0..1, weather decal functions per pixel; snow_cover = 1
                            on snow geometry), precipitation (float16 opacity of falling snow / spray / rain sprites)
  glass/<frame>.png         v1.1 uint8 glass kind (as above)
  surface/<frame>.png       v1.1 RGBA8: wet, puddle, snow_cover, slush (x 255)
  precipitation/<frame>.png v1.1 uint8 precipitation opacity x 255
  boxes/<frame>.json        per visible instance: class, track id, parent, modal box (from mask), amodal box (projected 3D box),
                            pixels, visibility, truncation, 3D box (ENU centre/axes/half extents), attributes
  instances.json            clip registry: id -> key, class, track id, parent, attributes (stable over the clip)
  frames.json               per-frame metadata: label time, intrinsics, world->camera, sun altitude, exposure, weather,
                            signal states, vehicle lamp states
Usage: labels_v1.py <run directory> [--vis DIR] [--frames N]
"""
import argparse
import csv
import json
import math
import os
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SKY_DEPTH_CM = 5e6          # 50 km: beyond every rendered surface of a scene (context rings end well inside)
DEPTH_MATCH_REL = 0.005
NORMAL_OFFSET = 1.0         # M_TTLabel_normal / _velocity store value + offset: MRQ post-process outputs clamp negatives to 0
VELOCITY_OFFSET = 4.0     # custom depth must equal scene depth: otherwise an opaque surface outside custom depth occludes
FORMAT_V11 = 'truthtracks_labels_v1_1'
NO_DECALS = ('sky', 'sky_dome', 'precipitation', 'water_sea', 'water_inland', 'water_lake', 'water_river', 'person', 'rider')
BUILDING_GLASS = ('building', 'building_context', 'open_structure', 'floating_home')
VEHICLE_GLASS = ('car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'other_vehicle', 'boat', 'aircraft', 'train')


def glass_normals(P, glass, cam):
    """Pane normals from the reconstructed pane points (neighbour differences inside the glass mask, smaller of the two
    one-sided differences, as UE's faceted depth normal), oriented towards the camera; NaN where no neighbour exists."""
    H, W = glass.shape; n = np.full(P.shape, np.nan)
    if not glass.any():
        return n
    def diff(axis):
        fwd = np.full(P.shape, np.nan); bwd = np.full(P.shape, np.nan)
        sl = [slice(None)] * 2; a = [slice(None)] * 2; b = [slice(None)] * 2
        a[axis] = slice(1, None); b[axis] = slice(None, -1)
        ok = glass[tuple(a)] & glass[tuple(b)]
        d = np.where(ok[..., None], P[tuple(a)] - P[tuple(b)], np.nan)
        fwd[tuple(b)] = d; bwd[tuple(a)] = d
        nf = np.linalg.norm(fwd, axis=-1); nb = np.linalg.norm(bwd, axis=-1)
        use_b = np.isnan(nf) | (~np.isnan(nb) & (nb < nf))
        return np.where(use_b[..., None], bwd, fwd)
    dx = diff(1); dy = diff(0)
    c = np.cross(dx, dy); ln = np.linalg.norm(c, axis=-1, keepdims=True)
    c = c / np.where(ln > 1e-9, ln, np.nan)
    flip = ((cam - P) * c).sum(-1) < 0
    c[flip] *= -1
    n[glass] = c[glass]
    return n


def precipitation_opacity(path, K, R, t, depth, H, W):
    """Per-pixel opacity of the exported precipitation sprite triangles (labels/precipitation_geometry/<frame>.f32):
    soft-disc profile of M_WeatherFlakeV1 (1 - smoothstep(0.25, 1, r) on the quad UV) x vertex alpha, depth-tested
    against the labelled surface; sub-pixel triangles contribute alpha x mean profile x covered area."""
    out = np.zeros((H, W), np.float64)
    if not Path(path).is_file():
        return None, 0
    a = np.fromfile(path, '<f4')
    if a.size == 0:
        return out.astype(np.float16), 0
    v = a.reshape(-1, 3, 7).astype(np.float64)
    u, vv, z = project(v[..., :3], K, R, t)
    alpha = v[..., 3].mean(1); disc = v[:, 0, 6] > 0.5
    ok = (z > 0.05).all(1) & (alpha > 1e-4)
    tau = np.zeros((H, W))
    def profile(uv):
        d = uv * 2 - 1; r = np.sqrt((d ** 2).sum(-1)); x = np.clip((r - 0.25) / 0.75, 0, 1)
        return np.clip(1 - x * x * (3 - 2 * x), 0, 1)
    g = (np.arange(64) + 0.5) / 64; gu, gv = np.meshgrid(g, g); tri = gu + gv <= 1
    mean_disc = float(profile(np.stack([gu, gv], -1))[tri].mean())
    x0 = np.floor(u.min(1)); x1 = np.floor(u.max(1)); y0 = np.floor(vv.min(1)); y1 = np.floor(vv.max(1))
    area = 0.5 * np.abs((u[:, 1] - u[:, 0]) * (vv[:, 2] - vv[:, 0]) - (u[:, 2] - u[:, 0]) * (vv[:, 1] - vv[:, 0]))
    small = ok & (x1 - x0 <= 1) & (y1 - y0 <= 1)
    if small.any():
        cx = np.clip(u[small].mean(1).astype(int), -1, W); cy = np.clip(vv[small].mean(1).astype(int), -1, H); zz = z[small].mean(1)
        inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        cx, cy, zz = cx[inside], cy[inside], zz[inside]
        eff = (alpha[small] * np.where(disc[small], mean_disc, 1.0) * np.minimum(1.0, area[small]))[inside]
        vis = zz < depth[cy, cx]
        np.add.at(tau, (cy[vis], cx[vis]), -np.log1p(-np.minimum(eff[vis], 0.999)))
    for i in np.nonzero(ok & ~small)[0]:
        xa, xb = int(max(0, x0[i])), int(min(W - 1, x1[i])); ya, yb = int(max(0, y0[i])), int(min(H - 1, y1[i]))
        if xa > xb or ya > yb:
            continue
        py, px = np.mgrid[ya:yb + 1, xa:xb + 1]; px = px + 0.5; py = py + 0.5
        (ax, bx, cx_), (ay, by, cy_) = u[i], vv[i]
        den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
        if abs(den) < 1e-12:
            continue
        l1 = ((by - cy_) * (px - cx_) + (cx_ - bx) * (py - cy_)) / den; l2 = ((cy_ - ay) * (px - cx_) + (ax - cx_) * (py - cy_)) / den; l3 = 1 - l1 - l2
        m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not m.any():
            continue
        zz = l1 * z[i, 0] + l2 * z[i, 1] + l3 * z[i, 2]
        uv = l1[..., None] * v[i, 0, 4:6] + l2[..., None] * v[i, 1, 4:6] + l3[..., None] * v[i, 2, 4:6]
        eff = alpha[i] * (profile(uv) if disc[i] else np.ones(m.shape))   # non-disc sprites (rain streaks): per-pixel array too
        yy, xx = py.astype(int), px.astype(int)
        m &= zz < depth[yy, xx]
        tau[yy[m], xx[m]] += -np.log1p(-np.minimum(eff[m], 0.999))
    return (1 - np.exp(-tau)).astype(np.float16), int(len(v))


# ---------------------------------------------------------------- EXR (scanline, uncompressed / ZIP)
def _exr_cstring_end(data, pos):
    end = data.find(b'\0', pos)
    if end < 0:
        raise ValueError('unterminated EXR header string')
    return end


def read_exr(path):
    """Memory-map the container; only header fields and the current scanline chunk are copied."""
    import mmap
    with open(path, 'rb') as fh:
        if os.fstat(fh.fileno()).st_size == 0:
            raise AssertionError(f'not an EXR: {path}')
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _read_exr_data(data, path)


def _read_exr_data(data, path):
    assert data[:4] == b'\x76\x2f\x31\x01', f'not an EXR: {path}'
    pos = 8; attrs = {}
    while True:
        end = _exr_cstring_end(data, pos); name = data[pos:end].decode(); pos = end + 1
        if not name:
            break
        end = _exr_cstring_end(data, pos); kind = data[pos:end].decode(); pos = end + 1
        size = struct.unpack_from('<i', data, pos)[0]; pos += 4
        attrs[name] = (kind, data[pos:pos + size]); pos += size
    channels = []; raw = attrs['channels'][1]; q = 0
    while raw[q] != 0:
        end = raw.index(b'\0', q); cname = raw[q:end].decode(); q = end + 1
        ptype = struct.unpack_from('<i', raw, q)[0]; q += 16
        channels.append((cname, ptype))
    x0, y0, x1, y1 = struct.unpack('<4i', attrs['dataWindow'][1]); w, h = x1 - x0 + 1, y1 - y0 + 1
    comp = attrs['compression'][1][0]
    lines = {0: 1, 2: 1, 3: 16}.get(comp)
    if lines is None:
        raise ValueError(f'unsupported EXR compression {comp} in {path}')
    nchunks = (h + lines - 1) // lines
    offsets = struct.unpack_from(f'<{nchunks}Q', data, pos)
    dt = {0: np.uint32, 1: np.float16, 2: np.float32}
    out = {c: np.zeros((h, w), dt[t]) for c, t in channels}
    for off in offsets:
        y, size = struct.unpack_from('<ii', data, off); block = data[off + 8: off + 8 + size]
        n = min(lines, y1 + 1 - y)
        expect = sum(n * w * np.dtype(dt[t]).itemsize for _, t in channels)
        if comp != 0 and size < expect:
            block = zlib.decompress(block); b = np.frombuffer(block, np.uint8).astype(np.int64)
            # predictor: t[i] = t[i-1] + b[i] - 128; then de-interleave halves
            acc = np.cumsum(np.concatenate([[b[0]], b[1:] - 128])) % 256
            u = acc.astype(np.uint8); half = (len(u) + 1) // 2
            res = np.empty_like(u); res[0::2] = u[:half]; res[1::2] = u[half:]
            block = res.tobytes()
        p = 0
        for r in range(n):
            for c, t in channels:
                sz = w * np.dtype(dt[t]).itemsize
                out[c][y - y0 + r] = np.frombuffer(block, dt[t], w, p); p += sz
    return out


# ---------------------------------------------------------------- run inputs
def read_csv(path):
    if not Path(path).is_file():
        return []
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_taxonomy():
    t = json.loads((ROOT / 'data/labels/labels_v1.json').read_text(encoding='utf-8'))
    classes = {c['id']: c for c in t['classes']}
    return t, classes, {c['name']: c['id'] for c in t['classes']}


def load_pieces(path):
    rows = read_csv(path)
    if not rows:
        return {}
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[int(r['frame'])].append(r)
    out = {}
    for f, rs in by_frame.items():
        out[f] = dict(
            comp=np.array([int(r['component']) for r in rs]), inst=np.array([int(r['instance']) for r in rs]),
            cls=np.array([int(r['class_id']) for r in rs]), group=[r['group'] for r in rs],
            c=np.array([[float(r['center_e_m']), float(r['center_n_m']), float(r['center_u_m'])] for r in rs]),
            ax=np.array([[[float(r[f'a{a}_{k}']) for k in 'enu'] for a in 'xyz'] for r in rs]),
            h=np.array([[float(r['half_x_m']), float(r['half_y_m']), float(r['half_z_m'])] for r in rs]))
    return out


def concat(a, b):
    if not a:
        return b
    if not b:
        return a
    return {k: (a[k] + b[k] if isinstance(a[k], list) else np.concatenate([a[k], b[k]])) for k in a}


def camera(row):
    K = np.array([[float(row['fx']), 0, float(row['cx'])], [0, float(row['fy']), float(row['cy'])], [0, 0, 1]])
    M = np.array([[float(row[f'world_to_camera_{r}{c}']) for c in range(4)] for r in range(3)])
    return K, M[:, :3], M[:, 3]


def project(points, K, R, t):
    pc = points @ R.T + t
    z = pc[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * pc[..., 0] / z + K[0, 2]; v = K[1, 1] * pc[..., 1] / z + K[1, 2]
    return u, v, z


CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


# ---------------------------------------------------------------- scene polygons (buildings, water)
def ring_xy(ring):
    return np.array([[float(p[0]), float(p[1])] for p in ring], float)


def building_polygons(scene):
    polys = []
    def add(obj, key, parent_key):
        detail = obj.get('roof_detail') or {}
        ring = detail.get('wall_ring') or obj.get('footprint')
        if not ring or len(ring) < 3:
            return
        polys.append(dict(key=parent_key, ring=ring_xy(ring), height=float(obj.get('height_m', 10) or 10), obj=obj))
    for i, b in enumerate(scene.get('buildings', [])):
        key = 'building/' + str(b.get('id', i))
        parts = (b.get('massing_v1') or {}).get('parts') or []
        if parts:
            for p in parts:
                add(p, key, key)
            if (b.get('massing_v1') or {}).get('replaces_outline'):
                continue
        add(b, key, key)
    return polys


def points_in_polygon(xy, ring):
    x, y = xy[:, 0], xy[:, 1]; inside = np.zeros(len(xy), bool)
    xj, yj = ring[-1]
    for xi, yi in ring:
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= cond; xj, yj = xi, yi
    return inside


def distance_to_ring(xy, ring):
    a = ring; b = np.roll(ring, -1, axis=0); d = b - a
    t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(-1) / ((d * d).sum(-1)[None] + 1e-12), 0, 1)
    proj = a[None] + t[..., None] * d[None]
    return np.sqrt(((xy[:, None, :] - proj) ** 2).sum(-1)).min(1)


def water_polygons(scene):
    """Inland water bodies (inland_water / inland_water_v4 'bodies': water_type + regions[].exterior), ENU metres."""
    out = []
    for key in ('inland_water', 'inland_water_v4', 'wetland_water'):
        block = scene.get(key)
        if not isinstance(block, dict):
            continue
        for b in block.get('bodies', []) or []:
            kind = str(b.get('water_type') or b.get('kind') or b.get('type') or '').lower()
            for r in b.get('regions', []) or []:
                ring = r.get('exterior') if isinstance(r, dict) else None
                if ring and len(ring) >= 3:
                    out.append((kind, ring_xy(ring)))
    return out



def trail_treads(scene):
    """trails_barriers_v1 treads -> [(class name, prepared shapely geometry)]: the visible trail is a DBuffer decal
    (no custom depth), so ground pixels inside a tread take its class here (path / unpaved_road / sidewalk / road)."""
    tb = scene.get('trails_barriers_v1') or {}
    import shapely
    from shapely.geometry import LineString
    by = {}
    for c in tb.get('clearance') or []:
        p = np.asarray(c.get('p') or [], float).reshape(-1, 2)
        if len(p) < 2 or not c.get('label'):
            continue
        g = LineString(p).buffer(float(c['hw']), cap_style='flat')
        if float(c.get('strip') or 0) > .05:
            g = g.difference(LineString(p).buffer(float(c['strip']), cap_style='flat'))
        by.setdefault(c['label'], []).append(g)
    out = []
    for k, v in by.items():
        u = shapely.union_all(v); shapely.prepare(u); out.append((k, u))
    return out

def ground_surface(scene):
    """surface_classes_v3 weights (4 RGBA8 rasters, 16 classes, row 0 = north) -> (names, HxWx16 uint8, extent)."""
    sc = ((scene.get('ground_materials') or {}).get('surface_classes_v3')) or None
    if not sc:
        return None
    try:
        layers = [np.array(Image.open(ROOT / w['file']).convert('RGBA')) for w in sc['weights']]
    except OSError:
        return None
    return [c['name'] for c in sc['classes']], np.concatenate(layers, 2), sc['extent_m']


# ---------------------------------------------------------------- main processing
def process(run, vis_dir=None, max_frames=None, log=print):
    run = Path(run); L = run / 'labels'
    tax, classes, by_name = load_taxonomy()
    lm = json.loads((L / 'labels_manifest.json').read_text(encoding='utf-8'))
    comps = json.loads((L / 'components.json').read_text(encoding='utf-8'))['components']
    samples = read_csv(L / 'label_samples.csv')
    static = load_pieces(L / 'pieces_static.csv').get(-1, {})
    dynamic = load_pieces(L / 'pieces_dynamic.csv')
    scene = json.loads((run / 'scene.json').read_text(encoding='utf-8-sig'))
    import industrial_labels_v1   # industrial v1: parked lot cars get stable track ids (parked_<n>)
    industrial_labels_v1.assign_parked(static, scene, by_name)
    import removed_objects_labels_v1   # imagery de-ghosting: re-populated static vehicles / aircraft / boats (static_<id>)
    removed_objects_labels_v1.assign_static(static, scene, by_name)
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig'))
    W, H = int(lm['image_width']), int(lm['image_height'])
    comp_attr = {c['index']: c for c in comps}
    merge_classes = {c['id'] for c in tax['classes'] if c.get('merge') == 'touching'}
    attach = {c['index']: c['attr'].split('attach=')[1].split(';')[0] for c in comps if 'attach=' in c.get('attr', '')}
    piece_classes = {c['id'] for c in tax['classes'] if c['instance'] == 'pieces'}
    building_classes = {c['id'] for c in tax['classes'] if c['instance'] == 'building'}
    polys = building_polygons(scene); waters = water_polygons(scene)
    surface = ground_surface(scene)
    treads = trail_treads(scene)
    # ---- static assemblies: union pieces of merge classes from DIFFERENT components whose boxes touch
    static_key = []
    if static:
        n = len(static['cls']); parent = list(range(n))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        idx = [i for i in range(n) if static['cls'][i] in merge_classes]
        if idx:
            cs = static['c'][idx]; rad = np.linalg.norm(static['h'][idx], axis=1) + 0.15
            cell = 2.0; grid = defaultdict(list)
            for k, i in enumerate(idx):
                grid[tuple((cs[k, :2] // cell).astype(int))].append(k)
            for k, i in enumerate(idx):
                gx, gy = (cs[k, :2] // cell).astype(int)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for m in grid.get((gx + dx, gy + dy), []):
                            j = idx[m]
                            if m <= k or static['comp'][i] == static['comp'][j] or static['cls'][i] != static['cls'][j]:
                                continue
                            if obb_touch(static, i, static, j, 0.12):
                                parent[find(j)] = find(i)
        for i in range(n):
            r = find(i)
            static_key.append(static['group'][r] or f"s{static['comp'][r]}_{static['inst'][r]}")
    # ---- crowd tracks for identity/attributes of instanced people
    crowd = read_csv(run / 'crowd_tracks.csv'); crowd_by_time = defaultdict(list)
    for r in crowd:
        crowd_by_time[round(float(r['time_s']), 6)].append(r)
    crowd_times = np.array(sorted(crowd_by_time))
    # wildlife v1: instance ids are the animal track ids (per-instance groups from the runtime); static attributes per track
    wild_attr = {}
    for r in read_csv(run / 'wildlife_tracks.csv'):
        if r['target_id'] not in wild_attr:
            wild_attr[r['target_id']] = {k: r[k] for k in ('species', 'class', 'variant', 'scale', 'group_key', 'owner_id') if r.get(k)}
    veh_states = defaultdict(dict)
    for r in read_csv(L / 'vehicle_states.csv'):
        veh_states[int(r['frame'])][r['target_id']] = r
    sig_states = defaultdict(list)
    for r in read_csv(L / 'signal_states.csv'):
        sig_states[int(r['frame'])].append(dict(group=int(r['signal_group']), state=r['state']))
    tracks = read_csv(run / 'tracks.csv'); track_class = {r['target_id']: r['class'] for r in tracks}
    registry = {}; frames_meta = []
    v11 = lm.get('format') == FORMAT_V11
    out_dirs = {k: L / k for k in ('semantic', 'instance', 'frames', 'boxes') + (('glass', 'surface', 'precipitation') if v11 else ())}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    raw = L / 'raw'
    layer_dir = {p.name.lower(): p for p in raw.iterdir() if p.is_dir()} if raw.is_dir() else {}
    def layer(name, f, required=True):
        for k, p in layer_dir.items():
            if name in k:
                cand = sorted(p.glob(f'*{f:06d}*.exr'))
                if cand:
                    return read_exr(cand[0])
        if not required:
            return None
        raise FileNotFoundError(f'{name} frame {f}')
    glass_kind = np.zeros(256, np.uint8)
    for nm in BUILDING_GLASS:
        glass_kind[by_name[nm]] = 1
    for nm in VEHICLE_GLASS:
        glass_kind[by_name[nm]] = 2
    no_decal = np.zeros(256, bool)
    for nm in NO_DECALS:
        no_decal[by_name[nm]] = True
    stats = dict(frames=0)
    prev = None
    for si, s in enumerate(samples):
        if max_frames is not None and si >= max_frames:
            break
        f = int(s['frame']); K, R, t = camera(s)
        ld = layer('label_data', f); nr = layer('normal', f); vl = layer('velocity', f)
        stencil_f = ld['R'].astype(np.float64); depth_cm = ld['G'].astype(np.float64); cdepth_cm = ld['B'].astype(np.float64)
        stencil = np.rint(stencil_f).astype(np.int32)
        stencil_nonint = int((np.abs(stencil_f - stencil) > 1e-3).sum())
        snow = stencil >= 128; cls = (stencil & 127).astype(np.uint8)
        # v1.1 glass: a pane (translucent custom-depth proxy) in front of the first opaque surface owns the pixel
        glass = (v11 & (stencil > 0) & (cls != by_name['sky_dome']) & (cdepth_cm < SKY_DEPTH_CM) & (cdepth_cm < depth_cm - np.maximum(2.0, DEPTH_MATCH_REL * cdepth_cm))) if v11 else np.zeros_like(snow)
        sky = (depth_cm > SKY_DEPTH_CM) & ~glass   # nothing opaque in the pixel (sky dome / atmosphere / volumetric clouds)
        mismatch = ~sky & ~glass & (stencil > 0) & (np.abs(cdepth_cm - depth_cm) > np.maximum(2.0, DEPTH_MATCH_REL * depth_cm))
        cls[sky] = by_name['sky']; cls[mismatch] = 0
        cls[cls == by_name['sky_dome']] = by_name['sky']
        behind = np.where(glass, np.where(depth_cm > SKY_DEPTH_CM, np.inf, depth_cm / 100.0), np.nan).astype(np.float32)
        depth = np.where(sky, np.inf, np.where(glass, cdepth_cm, depth_cm) / 100.0).astype(np.float32)
        # world points
        v, u = np.mgrid[0:H, 0:W]
        z = np.where(np.isfinite(depth), depth, 0)
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
        P = (pc - t) @ R          # R^T (pc - t) for row vectors
        n_ue = np.stack([nr['R'], nr['G'], nr['B']], -1).astype(np.float64) - NORMAL_OFFSET
        n_enu = n_ue * np.array([1, -1, 1]); nn = np.linalg.norm(n_enu, axis=-1, keepdims=True); n_enu = n_enu / np.maximum(nn, 1e-6)
        gpu_flow = np.stack([(vl['R'] - VELOCITY_OFFSET) * W / 2.0, -(vl['G'] - VELOCITY_OFFSET) * H / 2.0], -1).astype(np.float32)
        if glass.any():   # renderer normal / velocity describe the surface behind a pane: pane normal from its points, no GPU velocity
            gn = glass_normals(P, glass, -R.T @ t)
            fill = glass & ~np.isfinite(gn).all(-1)
            ray = -(P - (-R.T @ t)); ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-9)
            gn[fill] = ray[fill]
            n_enu = np.where(glass[..., None], gn, n_enu)
            gpu_flow[glass] = np.nan
        # v1.1 weather surface masks (decal functions per pixel) and precipitation opacity
        sf = layer('surface', f, required=False) if v11 else None
        zeros16 = np.zeros((H, W), np.float16)
        if sf is not None:
            recv = ~sky & ~glass & ~no_decal[cls]
            b = sf['B'].astype(np.float64); sl_q = np.floor(b / 2.0)
            wet = np.where(recv, np.clip(sf['R'], 0, 1), 0).astype(np.float16); puddle = np.where(recv, np.clip(sf['G'], 0, 1), 0).astype(np.float16)
            snow_cover = np.where(recv, np.clip(b - 2 * sl_q, 0, 1), 0); slush = np.where(recv, np.clip(sl_q / 1000.0, 0, 1), 0).astype(np.float16)
            snow_cover = np.where(snow & ~sky, 1.0, snow_cover).astype(np.float16)
        else:
            wet = puddle = snow_cover = slush = zeros16
        precip, precip_tris = (precipitation_opacity(L / 'precipitation_geometry' / f'{f:06d}.f32', K, R, t, depth, H, W) if v11 else (None, 0))
        if precip is None:
            precip = zeros16        # water refinement (inland -> lake / river by scene water polygons)
        inland = cls == by_name['water_inland']
        if inland.any() and waters:
            pts = P[inland][:, :2]; lab = np.full(len(pts), by_name['water_inland'], np.uint8)
            for kind, ring in waters:
                inside = points_in_polygon(pts, ring)
                if 'river' in kind or 'stream' in kind or 'canal' in kind:
                    lab[inside] = by_name['water_river']
                elif kind:
                    lab[inside & (lab == by_name['water_inland'])] = by_name['water_lake']
            cls[inland] = lab
        # terrain surface type from the scene's ground surface classes (same rasters the terrain material blends)
        terr = cls == by_name['terrain']
        if terr.any() and surface is not None:
            names, wmap, ext = surface
            e = P[terr][:, 0]; nn_ = P[terr][:, 1]; Hh, Ww = wmap.shape[:2]
            j = np.clip(((e - ext['west_m']) / (ext['east_m'] - ext['west_m']) * Ww).astype(int), 0, Ww - 1)
            i = np.clip(((ext['north_m'] - nn_) / (ext['north_m'] - ext['south_m']) * Hh).astype(int), 0, Hh - 1)
            w = wmap[i, j]; k = w.argmax(1); has = w.sum(1) > 0
            gmap = tax.get('ground_surface_classes', {})
            lut = np.array([by_name.get(gmap.get(nm, 'terrain'), by_name['terrain']) for nm in names], np.uint8)
            cls[terr] = np.where(has, lut[k], by_name['terrain'])
        # trails & barriers v1: ground pixels inside a mapped trail tread take its class (path / unpaved_road / ...)
        if treads:
            gnd = np.isin(cls, [by_name[n] for n in ('terrain', 'ground_grass', 'sand', 'rock_surface', 'crop_field', 'snow_cover', 'paved_area') if n in by_name])
            if gnd.any():
                import shapely
                pts = P[gnd][:, :2]; lab = cls[gnd]
                for name, geom in treads:
                    if name in by_name:
                        lab = np.where(shapely.contains_xy(geom, pts[:, 0], pts[:, 1]), by_name[name], lab)
                cls[gnd] = lab
        # instances
        inst_key = np.full((H, W), -1, np.int64); keys = []; key_index = {}
        def key_id(k):
            if k not in key_index:
                key_index[k] = len(keys); keys.append(k)
            return key_index[k]
        pieces = concat(static, dynamic.get(f, {}))
        nstatic = len(static['cls']) if static else 0
        piece_key = []
        if pieces:
            for i in range(len(pieces['cls'])):
                if i < nstatic:
                    piece_key.append(static_key[i])
                else:
                    g = pieces['group'][i]; piece_key.append(g or f"d{pieces['comp'][i]}_{pieces['inst'][i]}")
            # crowd: match instanced people to crowd tracks by position at the label time
            piece_key, crowd_rows = match_crowd(pieces, piece_key, comp_attr, attach, crowd_by_time, crowd_times, float(s['time_s']), by_name)
            piece_key = attach_pieces(pieces, piece_key, attach, by_name)
        best = np.full((H, W), np.inf)
        piece_px = np.full((H, W), -1, np.int64)   # piece index of each instance pixel (per-part rigid flow)
        P_in = P - n_enu * 0.03
        for c in np.unique(cls):
            if c not in piece_classes or not pieces:
                continue
            sel = np.nonzero(pieces['cls'] == c)[0]
            if not len(sel):
                continue
            mask = cls == c
            corners = np.einsum('nk,mk,mkj->mnj', CORNERS, pieces['h'][sel] + 0.25, pieces['ax'][sel]) + pieces['c'][sel][:, None, :]
            uu, vv, zz = project(corners, K, R, t)
            for k, i in enumerate(sel):
                if (zz[k] <= 0.05).all():
                    continue
                vis = zz[k] > 0.05
                if vis.all():
                    x0, x1 = int(max(0, np.floor(uu[k].min()))), int(min(W - 1, np.ceil(uu[k].max())))
                    y0, y1 = int(max(0, np.floor(vv[k].min()))), int(min(H - 1, np.ceil(vv[k].max())))
                else:
                    x0, x1, y0, y1 = 0, W - 1, 0, H - 1
                if x0 > x1 or y0 > y1:
                    continue
                sub = mask[y0:y1 + 1, x0:x1 + 1]
                if not sub.any():
                    continue
                ys, xs = np.nonzero(sub); ys += y0; xs += x0
                loc = np.einsum('pj,kj->pk', P_in[ys, xs] - pieces['c'][i], pieces['ax'][i])
                h = pieces['h'][i]
                margin = 0.08 + 0.04 * h
                score = np.max(np.abs(loc) / (h + margin), axis=1)
                far = np.max(np.abs(loc) - h, axis=1)            # metres outside the box
                score = np.where(score <= 1.0, score, 1.0 + far)  # fallback: nearest within 0.6 m
                ok = (score < best[ys, xs]) & ((score <= 1.0) | (far < 0.6))
                if ok.any():
                    best[ys[ok], xs[ok]] = score[ok]; inst_key[ys[ok], xs[ok]] = key_id(piece_key[i]); piece_px[ys[ok], xs[ok]] = i
        # buildings: footprint polygons (step 0.3 m inward along the surface normal)
        bmask = np.isin(cls, list(building_classes))
        if bmask.any() and polys:
            pts = P_in[bmask] - np.concatenate([n_enu[bmask][:, :2] * 0.27, np.zeros((bmask.sum(), 1))], 1)
            assign = np.full(len(pts), -1); dist = np.full(len(pts), np.inf)
            lo, hi = pts[:, :2].min(0) - 5, pts[:, :2].max(0) + 5
            for pi, poly in enumerate(polys):
                r = poly['ring']
                if (r.max(0) < lo).any() or (r.min(0) > hi).any():
                    continue
                inside = points_in_polygon(pts[:, :2], r)
                d = np.where(inside, 0.0, distance_to_ring(pts[:, :2], r) if (~inside).any() and len(r) < 400 else np.inf)
                better = (d < dist) & (d < 2.5)
                assign[better] = pi; dist[better] = d[better]
            ids = np.array([key_id(polys[a]['key']) if a >= 0 else -1 for a in assign])
            inst_key[bmask] = ids
        # registry + per-frame instance outputs
        boxes = []
        frame_keys = np.unique(inst_key[inst_key >= 0])
        inst_img = np.zeros((H, W), np.uint16)
        piece_by_key = defaultdict(list)
        for i, k in enumerate(piece_key):
            piece_by_key[k].append(i)
        for ki in frame_keys:
            key = keys[ki]; m = inst_key == ki
            vals, counts = np.unique(cls[m], return_counts=True); c = int(vals[np.argmax(counts)])
            entry = registry.get(key)
            if entry is None:
                entry = registry[key] = dict(id=len(registry) + 1, key=key, class_id=c, class_name=classes[c]['name'], track_id=None, parent=None, attributes={}, frames=0)
                entry.update(describe(key, comp_attr, pieces, piece_by_key.get(key, []), crowd_rows, polys, by_name, classes, piece_key, wild_attr))
            entry['frames'] += 1
            if entry['id'] > 65535:
                continue
            inst_img[m] = entry['id']
            ys, xs = np.nonzero(m)
            rec = dict(id=entry['id'], key=key, class_id=entry['class_id'], class_name=entry['class_name'], track_id=entry['track_id'], parent=entry['parent'],
                       pixels=int(m.sum()), modal_box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
            if v11:
                rec['glass_pixels'] = int((m & glass).sum())
            idx = piece_by_key.get(key, [])
            if idx:
                box3 = union_box(pieces, idx)
                corners = np.einsum('nk,k,kj->nj', CORNERS, box3['half'], np.array(box3['axes'])) + np.array(box3['center'])
                uu, vv, zz = project(corners, K, R, t)
                if (zz > 0.05).all():
                    a = [float(uu.min()), float(vv.min()), float(uu.max()), float(vv.max())]
                    rec['amodal_box'] = [round(x, 2) for x in a]
                    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
                    ia = max(0, min(a[2], W) - max(a[0], 0)) * max(0, min(a[3], H) - max(a[1], 0))
                    rec['truncation'] = round(1 - ia / area, 4)
                rec['box3d_enu'] = box3
            if key in veh_states.get(f, {}):
                rec['vehicle_state'] = {k: v for k, v in veh_states[f][key].items() if k not in ('frame', 'time_s', 'target_id')}
            if entry.get('attributes'):
                rec['attributes'] = entry['attributes']
            boxes.append(rec)
        # flow (previous label frame -> this one, pixels): exact camera reprojection of the depth for everything that does
        # not move; moving instances: rigid motion of the PIECE each pixel belongs to (vehicle body, each wheel, bike parts:
        # a union box of body + steered / spinning wheels does not move rigidly with the body), falling back to the instance
        # box; deforming bodies (VAT people / riders) take the renderer's per-vertex velocity (gpu_flow) where it is defined.
        # Instances entering the view use their pieces of the previous label frame (pieces are recorded whether visible or not).
        flow = np.full((H, W, 2), np.nan, np.float32); box_now = {}
        for rec in boxes:
            if 'box3d_enu' in rec:
                box_now[rec['key']] = rec['box3d_enu']
        dyn_now = {}
        if pieces:
            for i in range(nstatic, len(pieces['cls'])):
                dyn_now[(int(pieces['comp'][i]), int(pieces['inst'][i]))] = (pieces['c'][i], pieces['ax'][i])
        if prev is not None:
            R0, t0, prev_boxes, prev_dyn = prev
            u0, v0, z0 = project(P, K, R0, t0)
            flow[..., 0] = u - u0; flow[..., 1] = v - v0
            deforming = [by_name[n] for n in ('person', 'rider') if n in by_name] + [c['id'] for c in tax['classes'] if c.get('group') == 'animal']   # VAT people / animals
            for rec in boxes:
                b1 = box_now.get(rec['key']); b0 = prev_boxes.get(rec['key'])
                ys, xs = np.nonzero(inst_key == key_index[rec['key']])
                pid = piece_px[ys, xs]; done = np.zeros(len(ys), bool)
                for i in np.unique(pid[pid >= nstatic]):
                    ck = (int(pieces['comp'][i]), int(pieces['inst'][i])); old = prev_dyn.get(ck)
                    if old is None:
                        continue
                    sel = pid == i; c1, a1 = pieces['c'][i], pieces['ax'][i]; c0, a0 = old
                    done |= sel
                    if np.allclose(c1, c0, atol=1e-5) and np.allclose(a1, a0, atol=1e-7):
                        continue
                    loc = (P[ys[sel], xs[sel]] - c1) @ a1.T
                    up, vp, _ = project(c0 + loc @ a0, K, R0, t0)
                    flow[ys[sel], xs[sel], 0] = xs[sel] - up; flow[ys[sel], xs[sel], 1] = ys[sel] - vp
                rest = ~done
                if rest.any() and b1 is not None and b0 is not None and not (np.allclose(b1['center'], b0['center'], atol=1e-4) and np.allclose(b1['axes'], b0['axes'], atol=1e-6)):
                    yy, xx = ys[rest], xs[rest]
                    loc = (P[yy, xx] - np.array(b1['center'])) @ np.array(b1['axes']).T
                    up, vp, _ = project(np.array(b0['center']) + loc @ np.array(b0['axes']), K, R0, t0)
                    flow[yy, xx, 0] = xx - up; flow[yy, xx, 1] = yy - vp
                if rec['class_id'] in deforming:
                    g = gpu_flow[ys, xs]; ok = np.isfinite(g).all(1)
                    flow[ys[ok], xs[ok]] = g[ok]
            flow[sky] = np.nan
        prev = (R, t, box_now, dyn_now)
        # final semantic: instance-level class refinement (riders of crowd bicycles, open structures, floating homes)
        for rec in boxes:
            e = registry[rec['key']]
            if e.get('refined_class') is not None:
                cls[inst_img == e['id']] = e['refined_class']; rec['class_id'] = e['refined_class']; rec['class_name'] = classes[e['refined_class']]['name']
        sem_img = cls.astype(np.uint8)
        name = f'{f:06d}'
        Image.fromarray(sem_img, 'L').save(out_dirs['semantic'] / f'{name}.png', optimize=True)
        Image.fromarray(inst_img.astype(np.uint16)).save(out_dirs['instance'] / f'{name}.png')
        extra = {}
        if v11:
            gk = np.where(glass, np.where(glass_kind[sem_img] > 0, glass_kind[sem_img], 3), 0).astype(np.uint8)
            extra = dict(glass=gk, depth_behind_glass_m=behind, wet=wet, puddle=puddle, snow_cover=snow_cover, slush=slush, precipitation=precip)
            Image.fromarray(gk, 'L').save(out_dirs['glass'] / f'{name}.png', optimize=True)
            q = lambda x: np.clip(np.rint(x.astype(np.float32) * 255), 0, 255).astype(np.uint8)
            Image.fromarray(np.stack([q(wet), q(puddle), q(snow_cover), q(slush)], -1), 'RGBA').save(out_dirs['surface'] / f'{name}.png', optimize=True)
            Image.fromarray(q(precip), 'L').save(out_dirs['precipitation'] / f'{name}.png', optimize=True)
        np.savez_compressed(out_dirs['frames'] / f'{name}.npz', depth_m=depth, normal_enu=n_enu.astype(np.float16), flow_px=flow, gpu_flow_px=gpu_flow, snow=snow,
                            stencil=stencil.astype(np.uint8), **extra)
        (out_dirs['boxes'] / f'{name}.json').write_text(json.dumps(dict(frame=f, time_s=float(s['time_s']), instances=boxes), separators=(',', ':')), encoding='utf-8')
        meta = dict(frame=f, time_s=float(s['time_s']), intrinsics=K.tolist(), world_to_camera=np.concatenate([R, t[:, None]], 1).tolist(),
                    sun_altitude_deg=float(s['sun_altitude_deg']), exposure_s=float(s['exposure_s']), iso=float(s['iso']), f_number=float(s['f_number']),
                    signals=sig_states.get(f, []),
                    stats=dict(stencil_non_integer=stencil_nonint, sky=int(sky.sum()), unlabeled=int((cls == 0).sum()), custom_depth_mismatch=int(mismatch.sum()),
                               unclassified=int((cls == by_name['unclassified']).sum()), snow=int(snow.sum())))
        if v11:
            meta['stats'].update(glass=int(glass.sum()), glass_facade=int((extra['glass'] == 1).sum()), glass_vehicle=int((extra['glass'] == 2).sum()),
                                 glass_other=int((extra['glass'] == 3).sum()), surface_layer=sf is not None,
                                 wet_mean=round(float(wet.astype(np.float32).mean()), 5), puddle_mean=round(float(puddle.astype(np.float32).mean()), 5),
                                 snow_cover_mean=round(float(snow_cover.astype(np.float32).mean()), 5), slush_mean=round(float(slush.astype(np.float32).mean()), 5),
                                 precipitation_mean=round(float(precip.astype(np.float32).mean()), 6), precipitation_max=round(float(precip.astype(np.float32).max()), 4),
                                 precipitation_triangles=precip_tris)
        frames_meta.append(meta)
        stats['frames'] += 1
        log(f'frame {f}: instances={len(boxes)} unlabeled={meta["stats"]["unlabeled"]} unclassified={meta["stats"]["unclassified"]} mismatch={meta["stats"]["custom_depth_mismatch"]} nonint={stencil_nonint}')
        if vis_dir is not None:
            visualise(run, f, sem_img, inst_img, depth, flow, boxes, classes, Path(vis_dir))
    weather = dict(manifest_weather=manifest.get('weather_profile'), surface=lm.get('weather_surface'), utc=manifest.get('environment_utc'))
    fmt = FORMAT_V11 if v11 else 'truthtracks_labels_v1'
    (L / 'instances.json').write_text(json.dumps(dict(format=fmt, instances=sorted(registry.values(), key=lambda e: e['id'])), indent=1), encoding='utf-8')
    (L / 'frames.json').write_text(json.dumps(dict(format=fmt, compatible_with='truthtracks_labels_v1', weather=weather, frames=frames_meta), indent=1), encoding='utf-8')
    return dict(frames=stats['frames'], instances=len(registry), format=fmt)


def obb_touch(A, i, B, j, margin):
    """Separating-axis test on the 15 axes of two oriented boxes, both inflated by margin."""
    ca, cb = A['c'][i], B['c'][j]; aa, ab = A['ax'][i], B['ax'][j]; ha, hb = A['h'][i] + margin, B['h'][j] + margin
    d = cb - ca
    axes = list(aa) + list(ab) + [np.cross(x, y) for x in aa for y in ab]
    for L in axes:
        n = np.linalg.norm(L)
        if n < 1e-6:
            continue
        L = L / n
        ra = np.abs(aa @ L) @ ha; rb = np.abs(ab @ L) @ hb
        if abs(d @ L) > ra + rb:
            return False
    return True


def match_crowd(pieces, piece_key, comp_attr, attach, crowd_by_time, crowd_times, time_s, by_name):
    """Instanced crowd bodies (no native key): nearest crowd track at the label time (<= 0.6 m) -> track id."""
    rows = []
    if not len(crowd_times):
        return piece_key, rows
    k = int(np.argmin(np.abs(crowd_times - time_s))); t0 = crowd_times[k]
    k2 = min(len(crowd_times) - 1, k + 1) if time_s >= t0 else max(0, k - 1); t1 = crowd_times[k2]
    ra = {r['target_id']: r for r in crowd_by_time[t0]}; rb = {r['target_id']: r for r in crowd_by_time[t1]}
    a = 0.0 if t1 == t0 else (time_s - t0) / (t1 - t0)
    ids = list(ra); xy = []
    for tid in ids:
        p = np.array([float(ra[tid]['east_m']), float(ra[tid]['north_m'])])
        if tid in rb:
            p = p + a * (np.array([float(rb[tid]['east_m']), float(rb[tid]['north_m'])]) - p)
        xy.append(p)
    xy = np.array(xy); rows = ra
    person = by_name['person']
    cand = [i for i in range(len(piece_key)) if pieces['cls'][i] == person and not pieces['group'][i] and int(pieces['comp'][i]) not in attach]
    if cand and len(xy):
        from scipy.spatial import cKDTree
        tree = cKDTree(xy); d, j = tree.query(pieces['c'][cand][:, :2])
        for i, dd, jj in zip(cand, d, j):
            if dd < 0.6:
                piece_key[i] = ids[jj]
    return piece_key, rows


def attach_pieces(pieces, piece_key, attach, by_name):
    """Accessory pieces (hats, bags, umbrellas, bike wheels...) join the nearest main piece of their target class."""
    for target in set(attach.values()):
        cid = by_name.get(target)
        main = [i for i in range(len(piece_key)) if pieces['cls'][i] == cid and int(pieces['comp'][i]) not in attach]
        acc = [i for i in range(len(piece_key)) if int(pieces['comp'][i]) in attach and attach[int(pieces['comp'][i])] == target]
        if not main or not acc:
            continue
        from scipy.spatial import cKDTree
        tree = cKDTree(pieces['c'][main]); d, j = tree.query(pieces['c'][acc])
        for i, dd, jj in zip(acc, d, j):
            if dd < 2.0:
                piece_key[i] = piece_key[main[jj]]
    return piece_key


def describe(key, comp_attr, pieces, idx, crowd_rows, polys, by_name, classes, piece_key=(), wild_attr=None):
    out = dict(attributes={})
    if wild_attr and key in wild_attr:   # wildlife v1 animal (track id = instance key)
        out['track_id'] = key; out['attributes'] = dict(wild_attr[key])
        if idx:
            out['attributes']['mesh'] = comp_attr.get(int(pieces['comp'][idx[0]]), {}).get('mesh', '').rsplit('/', 1)[-1].split('.')[0]
        return out
    if key in crowd_rows:
        r = crowd_rows[key]; out['track_id'] = key
        out['attributes'] = {k: r[k] for k in ('state', 'locomotion', 'group', 'stature_m', 'outfit', 'child', 'hat', 'bag', 'umbrella', 'sex', 'age_class', 'seat', 'queue_stop') if k in r}  # crowd v5: per-frame locomotion mode
        if r.get('state') in ('ride', 'cycle', 'riding'):
            out['refined_class'] = by_name['rider']
            bikes = [i for i in range(len(piece_key)) if pieces['cls'][i] == by_name['bicycle']]
            if bikes and idx:   # link the rider to the bicycle it sits on (nearest bicycle piece)
                d = np.linalg.norm(pieces['c'][bikes][:, :2] - pieces['c'][idx[0]][:2], axis=1); k = int(np.argmin(d))
                if d[k] < 1.5:
                    out['parent'] = piece_key[bikes[k]]
        return out
    if key.startswith('building/'):
        for p in polys:
            if p['key'] == key:
                o = p['obj']; out['attributes'] = {k: o[k] for k in ('id', 'height_m') if k in o}
                tags = o.get('tags') or {}
                for k in ('building', 'amenity', 'shop', 'building:levels'):
                    if k in tags:
                        out['attributes'][k] = tags[k]
                use = (o.get('facade_detail') or {}).get('use')
                if use:
                    out['attributes']['use'] = use
                if o.get('floating_v1'):
                    out['refined_class'] = by_name['floating_home']
                elif o.get('open_structure_v1') or use == 'canopy':
                    out['refined_class'] = by_name['open_structure']
                break
        return out
    if idx:
        comp = comp_attr.get(int(pieces['comp'][idx[0]]), {})
        attr = comp.get('attr', '')
        kv = dict(x.split('=', 1) for x in attr.split(';') if '=' in x)
        if comp.get('parent'):
            out['parent'] = comp['parent']
        g = pieces['group'][idx[0]]
        if g:
            out['track_id'] = g
        kv['mesh'] = comp.get('mesh', '').rsplit('/', 1)[-1].split('.')[0]
        out['attributes'] = kv
    return out


def union_box(pieces, idx):
    """Box of an instance: axes of its largest piece, extents covering all of its pieces."""
    vol = [np.prod(pieces['h'][i]) for i in idx]; m = idx[int(np.argmax(vol))]
    ax = pieces['ax'][m]; pts = []
    for i in idx:
        pts.append(np.einsum('nk,k,kj->nj', CORNERS, pieces['h'][i], pieces['ax'][i]) + pieces['c'][i])
    pts = np.concatenate(pts); loc = (pts - pieces['c'][m]) @ ax.T
    lo, hi = loc.min(0), loc.max(0); centre = pieces['c'][m] + ((lo + hi) / 2) @ ax
    return dict(center=[round(float(x), 4) for x in centre], axes=[[round(float(x), 6) for x in a] for a in ax], half=[round(float(x), 4) for x in (hi - lo) / 2])


# ---------------------------------------------------------------- visualisation
def palette(classes):
    lut = np.zeros((256, 3), np.uint8)
    for cid, c in classes.items():
        lut[cid] = c.get('color', [255, 0, 255])
    return lut


def visualise(run, f, sem, inst, depth, flow, boxes, classes, out):
    out.mkdir(parents=True, exist_ok=True)
    from PIL import ImageDraw
    rgb_path = Path(run) / 'images/rgb' / f'{f:06d}.png'
    rgb = np.array(Image.open(rgb_path).convert('RGB')) if rgb_path.is_file() else np.zeros(sem.shape + (3,), np.uint8)
    lut = palette(classes); semc = lut[sem]
    rng = np.random.default_rng(7); ic = rng.integers(40, 255, (65536, 3), dtype=np.uint8); ic[0] = 0
    instc = ic[inst]
    d = np.where(np.isfinite(depth), depth, np.nan); lg = np.log(np.clip(d, 0.5, 2000)); lg = (lg - np.log(0.5)) / (np.log(2000) - np.log(0.5))
    dc = np.nan_to_num((np.stack([1 - lg, 0.5 + 0 * lg, lg], -1) * 255), nan=0).astype(np.uint8)
    flow = np.nan_to_num(flow); mag = np.linalg.norm(flow, axis=-1); ang = np.arctan2(flow[..., 1], flow[..., 0])
    fl = np.stack([0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.cos(ang - 2.1), 0.5 + 0.5 * np.cos(ang + 2.1)], -1) * np.clip(mag / 8, 0, 1)[..., None]
    fc = (fl * 255).astype(np.uint8)
    blend = (0.45 * rgb + 0.55 * semc).astype(np.uint8)
    top = np.concatenate([rgb, blend], 1); bot = np.concatenate([instc, np.concatenate([dc[:, : dc.shape[1] // 2], fc[:, fc.shape[1] // 2:]], 1)], 1)
    img = Image.fromarray(np.concatenate([top, bot], 0)); dr = ImageDraw.Draw(img)
    W = sem.shape[1]
    for b in boxes:
        x0, y0, x1, y1 = b['modal_box']
        if b['pixels'] < 60:
            continue
        col = tuple(int(x) for x in lut[b['class_id']])
        dr.rectangle([x0, y0, x1, y1], outline=col); dr.rectangle([x0 + W, y0, x1 + W, y1], outline=(255, 255, 255))
        if b.get('track_id') and b['class_id'] >= 70:
            dr.text((x0 + W, max(0, y0 - 10)), f"{b['class_name']} {b['track_id']}", fill=(255, 255, 255))
    img.save(out / f'labels_{Path(run).name}_{f:06d}.png')


def visualise_masks(run, f, sem, out, name=None):
    """v1.1 masks over the RGB frame: glass (cyan facade / magenta vehicle / yellow other), wet (blue), puddle (green),
    snow cover (white), slush (orange); precipitation opacity as a grey panel."""
    L = Path(run) / 'labels'; z = np.load(L / 'frames' / f'{f:06d}.npz')
    if 'glass' not in z:
        return None
    rgb_path = Path(run) / 'images/rgb' / f'{f:06d}.png'
    rgb = np.array(Image.open(rgb_path).convert('RGB')).astype(np.float32) if rgb_path.is_file() else np.zeros(sem.shape + (3,), np.float32)
    g = z['glass']; gl = rgb.copy()
    for k, col in ((1, (0, 255, 255)), (2, (255, 0, 255)), (3, (255, 255, 0))):
        m = g == k; gl[m] = 0.35 * gl[m] + 0.65 * np.array(col)
    wx = rgb * 0.5
    for key, col in (('wet', (40, 90, 255)), ('puddle', (0, 255, 80)), ('snow_cover', (255, 255, 255)), ('slush', (255, 140, 0))):
        a = z[key].astype(np.float32)[..., None]
        wx = wx * (1 - 0.6 * a) + 0.6 * a * np.array(col)
    pr = np.repeat((z['precipitation'].astype(np.float32) * 255)[..., None], 3, -1)
    top = np.concatenate([rgb, gl], 1); bot = np.concatenate([wx, pr], 1)
    img = Image.fromarray(np.clip(np.concatenate([top, bot], 0), 0, 255).astype(np.uint8))
    out.mkdir(parents=True, exist_ok=True); path = out / f'labels_masks_{name or Path(run).name}_{f:06d}.png'; img.save(path)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('run', type=Path); ap.add_argument('--vis', type=Path); ap.add_argument('--frames', type=int)
    a = ap.parse_args()
    print(json.dumps(process(a.run, a.vis, a.frames)))
