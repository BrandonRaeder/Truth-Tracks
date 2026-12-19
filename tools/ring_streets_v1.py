"""MIT. Ring streets v1: street surfaces in the surrounding-building ring (between the detailed core and the feature radius).

Why (2026-11-17): a scene is a detailed core (<= 795 m, graded street meshes, kerbs, markings, traffic) plus a ring of
mapped buildings out to the feature radius (2-5 km). The ring had buildings and trees but no street surfaces at all, so
from the air the streets stopped at the core edge and the ring read as buildings standing in bare ground.

This step drapes the mapped carriageways of the ring on the displayed ground (the fine collar of
tools/terrain_collar_v2.py, or whatever surface the scene has). Display only: no lanes, no traffic, no collision.
Generic and data-driven: OSM highway ways already downloaded for the ring (surroundings.features source extract), widths
from width / lanes tags or class priors, colour from the ring imagery clamped to the surface class; nothing place-specific.

  mesh     one lattice (the fine-collar lattice, 3.75 m on the 60 m overview grid) clipped to the union of the carriageway
           outlines: junctions are a single surface (no overlapping ribbons), where the ground mesh is at its finest the
           street triangles are coplanar with the ground triangles.
  height   displayed ground at every vertex + 8 cm, plus a local allowance wherever the ground between vertices stands
           above the street triangle (probed at edge midpoints and centroids, capped), so the ground never shows through.
  omitted  bridges / tunnels / non-zero layers (no deck model in the ring; a draped bridge would dive into the valley),
           footways, paths, cycleways, steps, construction; anything over water; everything inside the core where the core
           has its own street surfaces.
Drawn natively as street-ground layers (kind carriageway -> dataset label road; TruthStreetGround.cpp, no engine change):
the layers are appended to street_ground_v1.layers (a minimal host record is created when the scene has none) and listed
in the scene key ring_streets_v1. Run after tools/prepare_street_ground_v1.py (which rewrites its layer list) and before
the crowd / wildlife steps (they bind the scene hash). Idempotent.

    python tools/ring_streets_v1.py data/scenes/<scene>.json [--dry-run]
"""
import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import street_ground_v1 as SG  # noqa: E402

LATTICE_M = 3.75           # = fine collar lattice (60 m overview cell / 16)
BLOCK_M = 60.
LIFT_M = .08
LIFT_CAP_M = .6
# carriageway width priors (m) when neither width nor lanes is mapped: typical kerb-to-kerb widths per class
WIDTH = {'motorway': 11., 'trunk': 10.5, 'primary': 11., 'secondary': 10., 'tertiary': 9., 'unclassified': 7., 'residential': 7.5,
         'living_street': 5.5, 'service': 4., 'motorway_link': 6., 'trunk_link': 6., 'primary_link': 6., 'secondary_link': 5.5,
         'tertiary_link': 5.5, 'busway': 7., 'road': 7.}
CONCRETE = {'concrete', 'concrete:plates', 'concrete:lanes'}
UNPAVED = {'unpaved', 'gravel', 'fine_gravel', 'compacted', 'dirt', 'earth', 'ground', 'sand', 'pebblestone', 'mud'}


def log(*a):
    print('[ring_streets_v1]', *a, flush=True)


def number(text):
    try:
        v = float(str(text).replace(',', '.').split()[0].rstrip('m'))
        return v if math.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def carriageways(raw, lat, lon):
    """Mapped at-grade carriageways: [{id, line, width, cls, tags}]."""
    from prepare_scene import local_point
    out = []; skipped = {}
    for e in raw.get('elements', []):
        tags = e.get('tags') or {}; hw = tags.get('highway')
        if e.get('type') != 'way' or hw not in WIDTH or len(e.get('geometry') or []) < 2:
            continue
        why = ('area' if tags.get('area') == 'yes' else 'bridge' if tags.get('bridge', 'no') != 'no' else 'tunnel' if tags.get('tunnel', 'no') != 'no' or tags.get('covered') == 'yes'
               else 'layer' if str(tags.get('layer', '0')).lstrip('+') not in ('0', '') else 'private_drive' if hw == 'service' and tags.get('service') in ('driveway', 'parking_aisle', 'drive-through') else None)
        if why:
            skipped[why] = skipped.get(why, 0) + 1; continue
        line = LineString([local_point(p['lat'], p['lon'], lat, lon, None)[:2] for p in e['geometry']])
        if line.length < 2:
            continue
        w = number(tags.get('width')); lanes = number(tags.get('lanes'))
        if not w or not 2 <= w <= 40:
            w = max(WIDTH[hw] * (.6 if tags.get('oneway') == 'yes' and hw in ('residential', 'unclassified', 'tertiary', 'secondary', 'primary') and not lanes else 1.),
                    (lanes * 3.3 + 1.) if lanes and 1 <= lanes <= 10 else 0.)
        surface = tags.get('surface', '')
        cls = 'concrete_road' if surface in CONCRETE else 'gravel' if surface in UNPAVED else 'asphalt_walk'
        out.append(dict(id=f"osm_way_{e['id']}", line=line, width=float(np.clip(w, 3., 30.)), cls=cls, highway=hw))
    return out, skipped


class RingImagery:
    """Ring imagery (surroundings.features collar imagery) -> lit median linear colour along a line."""

    def __init__(self, scene):
        self.ok = False
        f = ((scene.get('surroundings') or {}).get('features') or {})
        path, ext = f.get('collar_imagery_file'), f.get('collar_imagery_extent_m')
        if not path or not ext or not (ROOT / path).is_file():
            return
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(ROOT / path).convert('RGB')
        self.px = (ext['east_m'] - ext['west_m']) / im.size[0]
        if self.px > 2.5:      # too coarse to isolate a carriageway
            return
        self.img = SG.srgb_to_linear(np.asarray(im, np.float64) / 255.); self.ext = ext; self.h, self.w = self.img.shape[:2]; self.ok = True

    def colour(self, line):
        if not self.ok:
            return None
        n = max(4, int(line.length / max(2., self.px)))
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))
        c = np.floor((p[:, 0] - self.ext['west_m']) / self.px).astype(int); r = np.floor((self.ext['north_m'] - p[:, 1]) / self.px).astype(int)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        if ok.sum() < 4:
            return None
        v = self.img[r[ok], c[ok]]; y = SG.lum(v)
        lit = (y >= max(.02, .5 * np.percentile(y, 80))) & (y < .85)          # drop shadows of buildings / trees and glare
        return np.median(v[lit], axis=0) if lit.sum() >= 3 else None


def lattice_mesh(polys, region, radius):
    """Triangles (CCW, xy) of the union of `polys` inside `region`, on the LATTICE_M lattice: whole cells as two triangles
    (diagonal SW-NE, as the ground mesh), outline cells clipped and triangulated."""
    tree = shapely.STRtree(polys)
    n = int(round(2 * radius / BLOCK_M)); edges = -radius + np.arange(n + 1) * BLOCK_M
    bx, by = np.meshgrid(edges[:-1], edges[:-1]); bx = bx.ravel(); by = by.ravel()
    blocks = shapely.box(bx, by, bx + BLOCK_M, by + BLOCK_M)
    pairs = tree.query(blocks, predicate='intersects')
    order = np.argsort(pairs[0], kind='stable'); bi = pairs[0][order]; pi = pairs[1][order]
    starts = np.flatnonzero(np.r_[True, bi[1:] != bi[:-1]]); ends = np.r_[starts[1:], len(bi)]
    k = int(round(BLOCK_M / LATTICE_M)); off = np.arange(k) * LATTICE_M; ox, oy = np.meshgrid(off, off); ox = ox.ravel(); oy = oy.ravel()
    full_xy = []; pieces = []
    shapely.prepare(region)
    for s, e in zip(starts, ends):
        b = bi[s]; local = shapely.intersection(shapely.union_all(polys[pi[s:e]]), blocks[b])
        if not shapely.covered_by(blocks[b], region):
            local = shapely.intersection(local, region)
        if local.is_empty or local.area < .5:
            continue
        x = bx[b] + ox; y = by[b] + oy; tiles = shapely.box(x, y, x + LATTICE_M, y + LATTICE_M)
        shapely.prepare(local)
        full = shapely.covers(local, tiles); part = shapely.intersects(local, tiles) & ~full
        if full.any():
            full_xy.append(np.column_stack((x[full], y[full])))
        if part.any():
            pieces.append(shapely.intersection(tiles[part], local))
    tris = []
    if full_xy:
        a = np.vstack(full_xy); bb = a + [LATTICE_M, 0]; c = a + [LATTICE_M, LATTICE_M]; d = a + [0, LATTICE_M]
        tris += [np.stack((a, bb, c), axis=1), np.stack((a, c, d), axis=1)]
    if pieces:
        parts = shapely.get_parts(np.concatenate(pieces))
        parts = parts[(shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 1e-4)]
        if len(parts):
            t = shapely.get_parts(shapely.constrained_delaunay_triangles(parts))
            t = t[shapely.get_type_id(t) == 3]
            xy = shapely.get_coordinates(shapely.get_exterior_ring(t)).reshape(-1, 4, 2)[:, :3]
            e1 = xy[:, 1] - xy[:, 0]; e2 = xy[:, 2] - xy[:, 0]; cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            xy[cross < 0] = xy[cross < 0][:, ::-1]
            tris.append(xy[np.abs(cross) > 1e-6])
    if not tris:
        return np.empty((0, 2)), np.empty((0, 3), np.int64)
    pts = np.round(np.concatenate(tris).reshape(-1, 2), 4)
    xy, inverse = np.unique(pts, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    return xy, faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]


def build(scene, stem, dry_run=False):
    from context_features import SurfaceSampler
    t0 = time.time(); context = scene.get('surroundings') or {}; features = context.get('features') or {}
    if not features.get('file') or not (ROOT / features['file']).is_file():
        return dict(status='no_ring', reason='scene has no surrounding features')
    source = json.loads((ROOT / features['file']).read_bytes()).get('source', {}).get('osm', {})
    if not source.get('file') or not (ROOT / source['file']).is_file():
        return dict(status='no_source', reason='ring OSM extract not retained')
    raw = json.loads((ROOT / source['file']).read_bytes())
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    ways, skipped = carriageways(raw, lat, lon)
    radius = math.floor(float(features.get('radius_m') or 2000.) / BLOCK_M) * BLOCK_M
    core = box(*context['core_bounds_m'])
    # the core draws its own streets; where it has none within reach (corners beyond its own map extract) the ring's are kept
    region = box(-radius, -radius, radius, radius).difference(core)
    own = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads', []) if len(r.get('points', [])) > 1]
    if own:
        gap = core.difference(shapely.union_all(shapely.buffer(np.array(own, dtype=object), 25.)))
        region = region.union(gap.buffer(-1.).buffer(1.)) if not gap.is_empty else region
    else:
        region = box(-radius, -radius, radius, radius)
    ways = [w for w in ways if w['line'].intersects(region)]
    if not ways:
        return dict(status='no_streets', reason='no mapped at-grade carriageway in the ring', skipped=skipped)
    lines = np.array([w['line'] for w in ways], dtype=object)
    polys = shapely.buffer(lines, np.array([w['width'] / 2 for w in ways]), cap_style='flat', join_style='round', quad_segs=3)
    xy, faces = lattice_mesh(polys, region, radius)
    log(f'{len(ways)} carriageways, lattice mesh {len(xy)} vertices {len(faces)} triangles {time.time() - t0:.1f}s')
    sampler = SurfaceSampler(scene)

    def ground(p):
        z = np.full(len(p), np.nan)
        for s in range(0, len(p), 400000):
            z[s:s + 400000] = sampler.sample(p[s:s + 400000])
        return z
    z = ground(xy)
    faces = faces[np.isfinite(z[faces]).all(axis=1)]                      # off the displayed land (water, outside the ring)
    if not len(faces):
        return dict(status='no_streets', reason='no carriageway on displayed ground', skipped=skipped)
    used = np.unique(faces); remap = np.full(len(xy), -1, np.int64); remap[used] = np.arange(len(used))
    xy = xy[used]; z = z[used]; faces = remap[faces]
    # ground between the vertices: probes at edge midpoints and centroids
    tri = xy[faces]; tz = z[faces]
    probes = np.concatenate(((tri[:, 0] + tri[:, 1]) / 2, (tri[:, 1] + tri[:, 2]) / 2, (tri[:, 2] + tri[:, 0]) / 2, tri.mean(axis=1)))
    flat = np.concatenate(((tz[:, 0] + tz[:, 1]) / 2, (tz[:, 1] + tz[:, 2]) / 2, (tz[:, 2] + tz[:, 0]) / 2, tz.mean(axis=1)))
    gz = ground(probes); above = np.where(np.isfinite(gz), gz - flat, 0.)
    lift = np.zeros(len(xy)); need = np.clip(above, 0., LIFT_CAP_M)
    for corner in range(3):
        np.maximum.at(lift, np.tile(faces[:, corner], 4), need)
    top = z + LIFT_M + lift
    tt = top[faces]
    clear = np.concatenate(((tt[:, 0] + tt[:, 1]) / 2, (tt[:, 1] + tt[:, 2]) / 2, (tt[:, 2] + tt[:, 0]) / 2, tt.mean(axis=1))) - np.where(np.isfinite(gz), gz, -1e9)
    clear = clear[np.isfinite(gz)]
    # class and colour of every triangle / vertex from its nearest carriageway
    tree = shapely.STRtree(lines)
    owner_t = tree.nearest(shapely.points(tri.mean(axis=1))); owner_v = tree.nearest(shapely.points(xy))
    imagery = RingImagery(scene); colours = np.zeros((len(ways), 3)); from_imagery = 0
    for i, w in enumerate(ways):
        c = imagery.colour(w['line'])
        from_imagery += c is not None
        colours[i] = SG.clamp_albedo(c, w['cls']) if c is not None else SG.CLASSES[w['cls']]['albedo']
        # carriageways are near-neutral; the ring imagery under buildings / trees is skylight-blue shadow: keep its
        # brightness, only a third of its chroma
        colours[i] = colours[i].mean() + (colours[i] - colours[i].mean()) * .3
    cls_of = np.array([w['cls'] for w in ways]); library = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text())['assets']
    layers = []; stats = {}
    for cls in sorted(set(cls_of)):
        f = faces[cls_of[owner_t] == cls]
        if not len(f):
            continue
        u = np.unique(f); rm = np.full(len(xy), -1, np.int64); rm[u] = np.arange(len(u))
        P = np.column_stack((xy[u], top[u])); UV = xy[u].copy()               # world-aligned metres: continuous across streets
        rgba = np.column_stack((SG.encode_rgb(colours[owner_v[u]]), np.full(len(u), 255, np.uint8)))
        c = SG.CLASSES[cls]; a = library.get(c['scan'], {})
        material = dict(master='surface', scan=c['scan'], tile_m=c['tile'], pattern=0, joint_u=0., joint_v=0., joint_w=0., slab_var=0.,
                        scan_mean=[round(float(v), 5) for v in (a.get('mean_linear_rgb') or (.2, .2, .2))], hue_keep=.15, rough=c.get('rough', 1.))
        tr = f[:, [0, 1, 2]]
        e1 = xy[tr[:, 1]] - xy[tr[:, 0]]; e2 = xy[tr[:, 2]] - xy[tr[:, 0]]; area = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
        stats[cls] = dict(vertices=int(len(u)), triangles=int(len(f)), area_m2=round(area, 1))
        if dry_run:
            continue
        rel, sha = SG.write_layer(SG.OUT_DIR / f'{stem}_ringroad_{cls}.bin', P, UV, np.zeros((len(u), 2)), rgba, rm[f])
        layers.append(dict(kind='carriageway', cls=cls, ring=True, file=rel, sha256=sha, vertices=int(len(u)), triangles=int(len(f)),
                           material=material, shadow=False, collision=False))
    record = dict(
        schema_version=1, generator='tools/ring_streets_v1.py', generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source=dict(osm=dict(file=source['file'], sha256=source.get('sha256')), land_mesh_sha256=context['meshes']['land']['sha256'],
                    imagery=features.get('collar_imagery_sha256') if imagery.ok else None),
        radius_m=radius, lattice_m=LATTICE_M, lift_m=LIFT_M, layers=layers, classes=stats,
        carriageways=dict(drawn=len(ways), skipped=skipped, length_km=round(float(sum(w['line'].length for w in ways)) / 1000, 2),
                          colour_from_imagery=int(from_imagery)),
        clearance_m=dict(probes=int(len(clear)), minimum=float(clear.min()), p01=float(np.quantile(clear, .01)), median=float(np.median(clear)),
                         share_below_2cm=float((clear < .02).mean()), max_local_allowance=float(lift.max()), share_capped=float((above > LIFT_CAP_M).mean())),
        scope='Display-only street surfaces of the surrounding ring; no lanes, traffic, kerbs, markings or collision. Bridges, tunnels and layered roads omitted.',
        seconds=round(time.time() - t0, 1))
    return dict(status='prepared', record=record)


def empty_hide():
    blob = b'TSH1' + struct.pack('<I', 0); sha = hashlib.sha256(blob).hexdigest()
    path = SG.OUT_DIR / f'ring_host_hide_{sha[:12]}.bin'; path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(blob)
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=sha, counts={})


def apply(scene, stem, dry_run=False):
    """Updates scene in place (ring_streets_v1 + street_ground_v1.layers); returns the report."""
    result = build(scene, stem, dry_run)
    host = scene.get('street_ground_v1')
    if isinstance(host, dict):
        host['layers'] = [L for L in host.get('layers', []) if not L.get('ring')]       # idempotent
    if result['status'] != 'prepared':
        scene['ring_streets_v1'] = dict(schema_version=1, generator='tools/ring_streets_v1.py', status=result['status'], reason=result.get('reason'), layers=[])
        return result
    record = result['record']
    if dry_run:
        return result
    if not isinstance(host, dict):
        host = scene['street_ground_v1'] = dict(schema_version=1, generator='tools/ring_streets_v1.py', layers=[], replaces=[], hide=empty_hide(),
                                                contract='Host record for ring street layers only; the scene has no core street-ground layers.')
    host['layers'] = host['layers'] + record['layers']
    scene['ring_streets_v1'] = dict(record, status='prepared')
    return result


def main():
    a = argparse.ArgumentParser(); a.add_argument('scenes', nargs='+', type=Path); a.add_argument('--dry-run', action='store_true')
    args = a.parse_args()
    import scene_io_v1
    for path in args.scenes:
        scene = json.loads(path.read_text(encoding='utf-8')); before = scene_io_v1.key_hashes(scene)
        result = apply(scene, path.stem, args.dry_run)
        rec = result.get('record') or {}
        log(path.stem, json.dumps({k: rec.get(k) for k in ('classes', 'carriageways', 'clearance_m', 'seconds')} if rec else result))
        if not args.dry_run:
            log('changed keys', scene_io_v1.write_changed_keys(path, scene, before, inputs=('surroundings', 'roads', 'terrain', 'terrain_grading')))


if __name__ == '__main__':
    main()
