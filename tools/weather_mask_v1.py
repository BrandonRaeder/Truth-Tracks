"""MIT. Per-scene weather surface mask (weather v1): where water ponds, where a surface is sealed, where traffic runs.

    weather_mask_v1.py <scene.json> [--out FILE]   -> data/rasters/weather_v1/<stem>_<scene sha16>.bin (cached)

Generic, derived only from the prepared scene (no location constants):
  Mask (RGBA8): R impervious share (GroundClassV3 asphalt + concrete + paving weights, road/sidewalk meshes, building
                footprints), G carriageway (road asphalt mesh, else OSM road centre lines x width), B lane phase (0 lane
                centre, 1 lane edge / off road; wheel tracks at 0.5), A puddle potential (closed
                depressions of the rendered terrain by priority flood, gutter band along carriageway edges, small
                concave curvature).
  Aux  (RGBA8): R open water (core water mesh / inland bodies / coast water polygons), G tree canopy (scene
                tree instances, crown disc), B building footprint (flat roofs pond), A 255.
File: b'TTWX0001', uint32 W, uint32 H, float64 west, east, south, north (local metres), zlib(Mask BGRA | Aux BGRA),
rows north -> south. Read by Source/TruthTracks/TruthWeather.cpp (sha256 passed on the command line).
"""
import argparse
import hashlib
import heapq
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/rasters/weather_v1'
VERSION = 2
MAX_PX = 2048
CARRIAGEWAY = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'living_street',
               'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link', 'road', 'busway'}


def scene_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


class Grid:
    def __init__(self, west, east, south, north, step):
        self.west, self.east, self.south, self.north, self.step = west, east, south, north, step
        self.w = max(2, int(round((east - west) / step))); self.h = max(2, int(round((north - south) / step)))

    def px(self, e, n):
        return ((e - self.west) / (self.east - self.west) * self.w, (self.north - n) / (self.north - self.south) * self.h)

    def layer(self):
        return Image.new('F', (self.w, self.h), 0.)


def draw_triangles(grid, verts, tris, values=None, img=None):
    """Rasterise a triangle soup (ENU m) into an 'L' image at 4x supersampling of the coverage via max."""
    img = img or Image.new('L', (grid.w, grid.h), 0)
    d = ImageDraw.Draw(img)
    v = np.asarray(verts, dtype=np.float64)
    if v.size == 0:
        return img
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    xs = (v[:, 0] - grid.west) / (grid.east - grid.west) * grid.w
    ys = (grid.north - v[:, 1]) / (grid.north - grid.south) * grid.h
    vals = np.full(len(v), 255.) if values is None else np.clip(np.asarray(values, dtype=np.float64) * 255, 0, 255)
    for a, b, c in t:
        fill = int((vals[a] + vals[b] + vals[c]) / 3)
        if fill <= 0:
            continue
        d.polygon([(xs[a], ys[a]), (xs[b], ys[b]), (xs[c], ys[c])], fill=fill)
    return img


def draw_lines(grid, lines, img=None):
    """lines: [(points [[e,n],...], width_m, value 0..1)]."""
    img = img or Image.new('L', (grid.w, grid.h), 0)
    d = ImageDraw.Draw(img)
    for pts, width, value in lines:
        if len(pts) < 2:
            continue
        xy = [grid.px(p[0], p[1]) for p in pts]
        wpx = max(1, int(round(width / grid.step)))
        d.line(xy, fill=int(255 * value), width=wpx, joint='curve')
    return img


def offset_line(pts, off):
    p = np.asarray([q[:2] for q in pts], dtype=np.float64)
    if len(p) < 2:
        return p
    t = np.gradient(p, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([t[:, 1], -t[:, 0]], axis=1)   # right-hand normal
    return p + nrm * off


def lane_phase(scene, g):
    """|lane-relative across coordinate|: 0 on a lane centre line, 1 on a lane boundary, 1 off carriageways. A continuous
    field (bilinear-safe at 1 m texels); the shader puts the two wheel tracks of every lane at 0.5 (+-1/4 lane width)."""
    out = np.ones((g.h, g.w), np.float32); best = np.full((g.h, g.w), np.inf, np.float32)
    xs = (np.arange(g.w) + .5) * g.step + g.west; ys = g.north - (np.arange(g.h) + .5) * g.step
    for r in scene.get('roads', []):
        tags = r.get('tags') or {}
        if tags.get('highway') not in CARRIAGEWAY:
            continue
        width = float(r.get('width_m') or 6)
        try:
            n = int(str(tags.get('lanes', '')).split(';')[0])
        except ValueError:
            n = 0
        n = n if 1 <= n <= 8 else max(1, int(round(width / 3.3)))
        lw = width / n; pts = np.asarray([q[:2] for q in r['points']], dtype=np.float64)
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a; L = float(np.hypot(*d))
            if L < .05:
                continue
            d /= L; nrm = np.array([d[1], -d[0]]); half = width / 2 + .5
            lo = np.minimum(a, b) - half; hi = np.maximum(a, b) + half
            i0, i1 = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0]); j0, j1 = np.searchsorted(-ys, -hi[1]), np.searchsorted(-ys, -lo[1])
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = np.meshgrid(xs[i0:i1] - a[0], ys[j0:j1] - a[1])
            along = X * d[0] + Y * d[1]; across = X * nrm[0] + Y * nrm[1]
            inside = (along >= -.5) & (along <= L + .5) & (np.abs(across) <= width / 2)
            phase = (across + width / 2) / lw; t = np.abs(phase - np.floor(phase) - .5) * 2
            cur = best[j0:j1, i0:i1]; take = inside & (np.abs(across) < cur)
            cur[take] = np.abs(across)[take]; out[j0:j1, i0:i1][take] = t[take]
    return out


def priority_flood_depth(z):
    """Depth of closed depressions (filled minus original), Barnes et al. 2014 priority flood."""
    h, w = z.shape; filled = z.copy(); done = np.zeros_like(z, dtype=bool); heap = []
    for y in range(h):
        for x in (0, w - 1):
            heapq.heappush(heap, (z[y, x], y, x)); done[y, x] = True
    for x in range(1, w - 1):
        for y in (0, h - 1):
            heapq.heappush(heap, (z[y, x], y, x)); done[y, x] = True
    while heap:
        c, y, x = heapq.heappop(heap)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and not done[yy, xx]:
                done[yy, xx] = True; filled[yy, xx] = max(z[yy, xx], c); heapq.heappush(heap, (filled[yy, xx], yy, xx))
    return filled - z


def resample(img, grid):
    return np.asarray(img.resize((grid.w, grid.h), Image.BILINEAR), dtype=np.float32) / 255.


def class_layers(scene, grid):
    sc = (scene.get('ground_materials') or {}).get('surface_classes_v3')
    if not sc:
        return None
    ext = sc['extent_m']; ws = []
    for item in sc['weights']:
        path = ROOT / item['file']
        if not path.is_file():
            return None
        ws.append(Image.open(path).convert('RGBA'))
    # Crop/resize the class extent onto this grid (class extent normally equals the terrain extent).
    out = []
    for im in ws:
        arr = np.asarray(im, dtype=np.float32) / 255.
        H, W = arr.shape[:2]
        xs = (np.arange(grid.w) + .5) * (grid.east - grid.west) / grid.w + grid.west
        ys = grid.north - (np.arange(grid.h) + .5) * (grid.north - grid.south) / grid.h
        u = np.clip(((xs - ext['west_m']) / (ext['east_m'] - ext['west_m']) * W).astype(int), 0, W - 1)
        v = np.clip(((ext['north_m'] - ys) / (ext['north_m'] - ext['south_m']) * H).astype(int), 0, H - 1)
        out.append(arr[v[:, None], u[None, :]])
    return out  # 4 x (h, w, 4)


def build(scene_path):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    t = scene['terrain']
    span = max(t['east_m'] - t['west_m'], t['north_m'] - t['south_m'])
    step = max(1.0, span / MAX_PX)
    g = Grid(t['west_m'], t['east_m'], t['south_m'], t['north_m'], step)
    imperv = np.zeros((g.h, g.w), np.float32); road = np.zeros_like(imperv); wheel = np.zeros_like(imperv)
    water = np.zeros_like(imperv); canopy = np.zeros_like(imperv); roofs = np.zeros_like(imperv)
    sources = []
    cls = class_layers(scene, g)
    if cls:
        w2 = cls[2]; imperv = np.maximum(imperv, np.clip(w2[..., 0] + w2[..., 1] + w2[..., 2], 0, 1))
        sources.append('ground_materials.surface_classes_v3 weights (asphalt+concrete+paving)')
    rs = scene.get('road_surfaces') or {}
    if rs.get('asphalt', {}).get('triangles'):
        a = resample(draw_triangles(g, rs['asphalt']['vertices'], rs['asphalt']['triangles']), g)
        road = np.maximum(road, a); imperv = np.maximum(imperv, a); sources.append('road_surfaces.asphalt mesh')
    else:
        lines = [(r['points'], float(r.get('width_m') or 6), 1.) for r in scene.get('roads', []) if (r.get('tags') or {}).get('highway') in CARRIAGEWAY]
        a = resample(draw_lines(g, lines), g); road = np.maximum(road, a); imperv = np.maximum(imperv, a); sources.append('roads centre lines x width_m')
    if rs.get('sidewalk', {}).get('triangles'):
        imperv = np.maximum(imperv, resample(draw_triangles(g, rs['sidewalk']['vertices'], rs['sidewalk']['triangles']), g))
    wheel = lane_phase(scene, g); sources.append('lane phase from OSM road centre lines x width / lanes')
    fp = Image.new('L', (g.w, g.h), 0); d = ImageDraw.Draw(fp)
    for b in scene.get('buildings', []):
        ring = b.get('footprint') or []
        if len(ring) >= 3:
            d.polygon([g.px(p[0], p[1]) for p in ring], fill=255)
    roofs = np.asarray(fp, dtype=np.float32) / 255.; imperv = np.maximum(imperv, roofs)
    ws = scene.get('water_surfaces') or {}
    if ws.get('triangles'):
        water = np.maximum(water, resample(draw_triangles(g, ws['vertices'], ws['triangles']), g)); sources.append('water_surfaces mesh')
    wimg = Image.new('L', (g.w, g.h), 0); d = ImageDraw.Draw(wimg)
    for body in (scene.get('inland_water') or {}).get('bodies', []) or []:
        for key in ('polygon', 'outline', 'footprint'):
            ring = body.get(key)
            if ring and len(ring) >= 3 and isinstance(ring[0], (list, tuple)):
                d.polygon([g.px(p[0], p[1]) for p in ring], fill=255); break
    for poly in (scene.get('coast') or {}).get('water_polygons', []) or []:
        ring = poly.get('exterior') if isinstance(poly, dict) else poly
        if ring and len(ring) >= 3 and isinstance(ring[0], (list, tuple)):
            d.polygon([g.px(p[0], p[1]) for p in ring], fill=255)
    water = np.maximum(water, np.asarray(wimg, dtype=np.float32) / 255.)
    cimg = Image.new('L', (g.w, g.h), 0); d = ImageDraw.Draw(cimg)
    for tree in (scene.get('vegetation') or {}).get('instances', []) or []:
        p = tree.get('position'); hgt = float(tree.get('height_m') or 0)
        if p and hgt >= 3:
            r = (.18 * hgt + .8) * float(tree.get('width_scale') or 1) / g.step; x, y = g.px(p[0], p[1])
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    canopy = np.asarray(cimg.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32) / 255.
    # Puddle potential: closed terrain depressions (sampled on this grid), gutters, concavity, flat roofs.
    z = np.asarray(t['heights_m'], dtype=np.float64).reshape(t['height'], t['width'])
    zi = np.asarray(Image.fromarray(z.astype(np.float32)).resize((g.w, g.h), Image.BILINEAR), dtype=np.float64)
    coarse = 4 if g.w * g.h > 1_500_000 else 2
    zc = np.asarray(Image.fromarray(zi.astype(np.float32)).resize((g.w // coarse, g.h // coarse), Image.BILINEAR), dtype=np.float64)
    dep = priority_flood_depth(zc)
    dep = np.asarray(Image.fromarray(dep.astype(np.float32)).resize((g.w, g.h), Image.BILINEAR), dtype=np.float32)
    lap = (np.roll(zi, 1, 0) + np.roll(zi, -1, 0) + np.roll(zi, 1, 1) + np.roll(zi, -1, 1) - 4 * zi) / g.step ** 2
    conc = np.clip(lap / .02, 0, 1).astype(np.float32)
    road_img = Image.fromarray((road * 255).astype(np.uint8))
    inner = np.asarray(road_img.filter(ImageFilter.MinFilter(3 if g.step <= 1 else 3)), dtype=np.float32) / 255.
    gutter = np.clip(road - inner, 0, 1)
    pot = np.clip(.6 * np.clip(dep / .25, 0, 1) + .25 * conc + .55 * gutter + .25 * roofs, 0, 1)
    pot = np.asarray(Image.fromarray((pot * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.
    q = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
    mask = np.stack([q(wheel), q(road), q(imperv), q(pot)], axis=2)   # BGRA: B=wheel, G=road, R=imperv, A=pot
    aux = np.stack([q(roofs), q(canopy), q(water), np.full_like(q(water), 255)], axis=2)
    payload = zlib.compress(mask.tobytes() + aux.tobytes(), 6)
    header = b'TTWX0001' + struct.pack('<II', g.w, g.h) + struct.pack('<4d', g.west, g.east, g.south, g.north)
    stats = dict(width=g.w, height=g.h, step_m=round(step, 3), impervious_mean=float(imperv.mean()), carriageway_share=float((road > .5).mean()),
                 lane_share=float((wheel < .99).mean()), water_share=float((water > .5).mean()), roof_share=float((roofs > .5).mean()),
                 canopy_share=float((canopy > .5).mean()), puddle_potential_mean=float(pot.mean()), sources=sources)
    return header + payload, stats


def ensure(scene_path, out=None):
    scene_path = Path(scene_path); digest = scene_digest(scene_path)
    out = Path(out) if out else OUT / f'{scene_path.stem}_{digest[:16]}.bin'
    meta = out.with_suffix('.json')
    if out.is_file() and meta.is_file():
        info = json.loads(meta.read_text())
        if info.get('scene_sha256') == digest and info.get('version') == VERSION and hashlib.sha256(out.read_bytes()).hexdigest() == info.get('sha256'):
            return out, info
    data, stats = build(scene_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(out)
    info = dict(version=VERSION, generator='tools/weather_mask_v1.py', scene=scene_path.name, scene_sha256=digest,
                sha256=hashlib.sha256(data).hexdigest(), file=out.relative_to(ROOT).as_posix(), **stats)
    meta.write_text(json.dumps(info, indent=1) + '\n')
    return out, info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--out'); ap.add_argument('--preview', action='store_true')
    a = ap.parse_args(); path, info = ensure(a.scene, a.out); print(json.dumps(info, indent=1))
    if a.preview:
        raw = path.read_bytes(); w, h = struct.unpack('<II', raw[8:16]); body = zlib.decompress(raw[48:])
        m = np.frombuffer(body[:w * h * 4], np.uint8).reshape(h, w, 4); x = np.frombuffer(body[w * h * 4:], np.uint8).reshape(h, w, 4)
        rgb = np.stack([m[..., 2], m[..., 1], np.maximum(m[..., 0], x[..., 2])], axis=2)
        Image.fromarray(rgb).save(path.with_suffix('.preview.png'))
        Image.fromarray(np.stack([m[..., 3], x[..., 1], x[..., 0]], axis=2)).save(path.with_suffix('.preview2.png'))
