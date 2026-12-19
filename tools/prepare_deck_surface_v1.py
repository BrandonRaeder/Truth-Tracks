"""MIT. Measured elevated-surface heights for bridge / viaduct decks (scene key `deck_surface_v1`).

    python tools/prepare_deck_surface_v1.py data/scenes/<scene>.json [--cell 1.0] [--dataset NAME] [--dry-run]

Bare-earth DTMs remove bridge decks, so the infrastructure bridge solver (tools/infra_bridges_v1.py) only has tags and
clearance rules for deck heights. Where open airborne lidar exists this step grids, on the scene's local frame:

  * `deck`  : highest return classified bridge deck (ASPRS class 17) per cell,
  * `hi`    : highest return that is not ground / vegetation / building / water / noise (classes 1, 17, 10-16, 19+):
              decks in projects without class 17, plus vehicles / signs / barriers (the solver uses robust statistics),
  * `ground`: mean ground (class 2) per cell, used once here to check the vertical datum against the scene terrain.

Sources, in order (all generic, chosen by coverage, never by place):
  1. the scene's elevation_ndsm_v1.dsm_local raster (provider DSM, e.g. AHN / LiDAR HD / LINZ) -> `hi` only;
  2. USGS 3DEP point clouds as Entwine Point Tiles on the public AWS bucket `usgs-lidar-public` (public domain): the
     newest dataset whose boundary covers the scene core; all octree nodes intersecting the scene are read (laspy + lazrs).
The vertical datum of the lidar is checked against the scene terrain (median of ground - DTM over cells with ground
returns); offsets up to 5 m are removed and recorded, larger ones abort (wrong datum / units).
Output: data/deck_surface_v1/<scene>_<sha12>.npz and the scene key; nothing else in the scene changes.
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
EPT_INDEX = 'https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson'
CACHE = ROOT / 'data' / 'lidar_lpc_v1'
OUT = ROOT / 'data' / 'deck_surface_v1'
VERSION = 1
HI_EXCLUDE = (2, 3, 4, 5, 6, 7, 8, 9, 18)


def get(url, tries=6, timeout=120):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'truthtracks-deck-surface/1'}), timeout=timeout).read()
        except Exception as e:
            if i == tries - 1:
                raise
            print('retry', url.rsplit('/', 1)[-1], e, flush=True); time.sleep(3 * (i + 1))


def scene_extent(scene):
    t = scene['terrain']
    return float(t['west_m']), float(t['south_m']), float(t['east_m']), float(t['north_m'])


def local_xy(lon, lat, lat0, lon0):
    a, e2 = 6378137.0, 6.69437999014e-3; s = math.sin(math.radians(lat0))
    n = a / math.sqrt(1 - e2 * s * s); m = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    return np.radians(np.asarray(lon) - lon0) * n * math.cos(math.radians(lat0)), np.radians(np.asarray(lat) - lat0) * m


def lonlat_of_local(x, y, lat0, lon0):
    a, e2 = 6378137.0, 6.69437999014e-3; s = math.sin(math.radians(lat0))
    n = a / math.sqrt(1 - e2 * s * s); m = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    return lon0 + np.degrees(np.asarray(x) / (n * math.cos(math.radians(lat0)))), lat0 + np.degrees(np.asarray(y) / m)


def year_of(name):
    ys = [int(y) for y in re.findall(r'(?<!\d)(19\d\d|20\d\d)(?!\d)', name)]
    return max(ys) if ys else 0


def pick_dataset(lon_lat_poly, forced=None):
    from shapely.geometry import Polygon, shape
    CACHE.mkdir(parents=True, exist_ok=True)
    idx = CACHE / 'usgs_ept_resources.geojson'
    if not idx.exists() or time.time() - idx.stat().st_mtime > 30 * 86400:
        idx.write_bytes(get(EPT_INDEX))
    fc = json.loads(idx.read_text())
    core = Polygon(lon_lat_poly)
    best = []
    for f in fc['features']:
        p = f['properties']
        if forced and p['name'] != forced:
            continue
        try:
            g = shape(f['geometry'])
        except Exception:
            continue
        if not g.intersects(core):
            continue
        cov = g.intersection(core).area / core.area
        best.append((cov >= .98, year_of(p['name']), cov, p['name'], p['url']))
    best.sort(reverse=True)
    return best


def ept_nodes(base, bounds3857, info):
    """All hierarchy keys whose cube intersects the query box (x/y only)."""
    b = info['bounds']; x0, y0, x1, y1 = bounds3857
    out = []

    def cube(key):
        d, X, Y, Z = (int(v) for v in key.split('-'))
        n = 2 ** d; sx = (b[3] - b[0]) / n; sy = (b[4] - b[1]) / n
        return b[0] + X * sx, b[1] + Y * sy, b[0] + (X + 1) * sx, b[1] + (Y + 1) * sy

    def walk(page_key):
        h = json.loads(get(f'{base}/ept-hierarchy/{page_key}.json'))
        subs = []
        for k, c in h.items():
            cx0, cy0, cx1, cy1 = cube(k)
            if cx1 < x0 or cx0 > x1 or cy1 < y0 or cy0 > y1:
                continue
            if c == -1:
                if k != page_key:
                    subs.append(k)
            elif c > 0:
                out.append((k, c))
        for s in subs:
            walk(s)
    walk('0-0-0-0')
    return out


def grid_ept(scene, dataset_url, cell, log=print):
    import laspy
    from pyproj import Transformer
    o = scene['origin']; lat0, lon0 = o['latitude'], o['longitude']
    W, S, E, N = scene_extent(scene)
    nx = int(math.ceil((E - W) / cell)); ny = int(math.ceil((N - S) / cell))
    base = dataset_url.rsplit('/', 1)[0]
    info = json.loads(get(dataset_url))
    srs = info.get('srs') or {}
    crs = f"EPSG:{srs['horizontal']}" if srs.get('horizontal') else (srs.get('wkt') or 'EPSG:3857')
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True); to_p = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    lo, la = lonlat_of_local(np.array([W, E, E, W]), np.array([S, S, N, N]), lat0, lon0)
    px, py = to_p.transform(lo, la)
    q = (min(px) - 5, min(py) - 5, max(px) + 5, max(py) + 5)
    nodes = ept_nodes(base, q, info)
    log(f'deck_surface: {len(nodes)} EPT nodes, {sum(c for _, c in nodes) / 1e6:.1f} M points in the node cubes')
    deck = np.full(nx * ny, -np.inf, np.float32); hi = np.full(nx * ny, -np.inf, np.float32)
    gs = np.zeros(nx * ny); gc = np.zeros(nx * ny, np.int32); dn = np.zeros(nx * ny, np.int32)
    cache = CACHE / 'ept' / re.sub(r'[^A-Za-z0-9_]+', '_', base.rsplit('/', 1)[-1]); cache.mkdir(parents=True, exist_ok=True)

    def load(k):
        f = cache / f'{k}.laz'
        if not f.exists() or f.stat().st_size == 0:
            data = get(f'{base}/ept-data/{k}.laz')
            tmp = f.with_suffix('.part'); tmp.write_bytes(data); tmp.replace(f)
        return f
    t0 = time.time(); used = 0
    with ThreadPoolExecutor(8) as ex:
        for i, f in enumerate(ex.map(load, [k for k, _ in nodes])):
            las = laspy.read(f)
            x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z, np.float64)
            c = np.asarray(las.classification)
            k = (x >= q[0]) & (x <= q[2]) & (y >= q[1]) & (y <= q[3])
            if not k.any():
                continue
            lon, lat = to_ll.transform(x[k], y[k]); ex_, ny_ = local_xy(lon, lat, lat0, lon0)
            col = np.floor((ex_ - W) / cell).astype(np.int64); row = np.floor((N - ny_) / cell).astype(np.int64)
            ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
            idx = row[ok] * nx + col[ok]; zz = z[k][ok].astype(np.float32); cc = c[k][ok]
            b = cc == 17; np.maximum.at(deck, idx[b], zz[b]); np.add.at(dn, idx[b], 1)
            h = ~np.isin(cc, HI_EXCLUDE); np.maximum.at(hi, idx[h], zz[h])
            g = cc == 2; np.add.at(gs, idx[g], zz[g]); np.add.at(gc, idx[g], 1)
            used += int(ok.sum())
            if i % 200 == 0:
                log(f'deck_surface: {i + 1}/{len(nodes)} nodes, {used / 1e6:.1f} M points, {time.time() - t0:.0f}s')
    deck[~np.isfinite(deck)] = np.nan; hi[~np.isfinite(hi)] = np.nan
    ground = np.where(gc > 0, gs / np.maximum(gc, 1), np.nan).astype(np.float32)
    meta = dict(provider='USGS 3DEP lidar point cloud (Entwine Point Tiles, AWS usgs-lidar-public)', licence='public domain (USGS)',
                dataset=base.rsplit('/', 1)[-1], url=dataset_url, nodes=len(nodes), points_used=used, srs=srs,
                bridge_deck_cells=int(np.isfinite(deck).sum()))
    return deck.reshape(ny, nx), hi.reshape(ny, nx), ground.reshape(ny, nx), meta, (W, N, nx, ny)


def datum_check(scene, ground, W, N, cell, alt):
    """Median (lidar ground - scene terrain) over cells with ground returns: the scene's terrain is the reference."""
    from scene_qa_v1 import SceneModel
    m = SceneModel(scene)
    ny, nx = ground.shape
    rr, cc = np.nonzero(np.isfinite(ground))
    if len(rr) < 100:
        return None, 0
    sel = np.random.default_rng(0).choice(len(rr), min(len(rr), 200000), replace=False)
    xy = np.column_stack([W + (cc[sel] + .5) * cell, N - (rr[sel] + .5) * cell])
    dz = (ground[rr[sel], cc[sel]] - alt) - m.rendered(xy)
    dz = dz[np.isfinite(dz)]
    return float(np.median(dz)), len(dz)


def prepare(scene_path, cell=1.0, dataset=None, dry=False, log=print):
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    o = scene['origin']; lat0, lon0 = o['latitude'], o['longitude']; alt = float(o.get('altitude_m') or 0.)
    W, S, E, N = scene_extent(scene)
    rec = None
    nd = scene.get('elevation_ndsm_v1') or {}
    if (nd.get('dsm_local') or {}).get('file') and (ROOT / nd['dsm_local']['file']).exists() and not dataset:
        from PIL import Image
        a = np.asarray(Image.open(ROOT / nd['dsm_local']['file']), np.float32)
        a = np.where(a <= -9998, np.nan, a)
        sx, sy = nd['sample_spacing_m']
        rec = dict(source=dict(provider='scene elevation provider DSM (elevation_ndsm_v1.dsm_local)', provider_id=nd.get('provider_id'),
                               licence=nd.get('licence')), west_m=float(nd['west_m']) - sx / 2, north_m=float(nd['north_m']) + sy / 2,
                   cell_m=[float(sx), float(sy)], layers=['hi'], datum_offset_m=0.)
        arrays = dict(hi=a)                      # already local (DSM minus origin altitude)
    else:
        lo, la = lonlat_of_local(np.array([W, E, E, W, W]), np.array([S, S, N, N, S]), lat0, lon0)
        cands = pick_dataset(list(zip(lo, la)), dataset)
        if not cands:
            log('deck_surface: no open point cloud covers this scene; bridge decks keep tag / rule heights')
            return dict(status='no_source')
        full, yr, cov, name, url = cands[0]
        log(f'deck_surface: dataset {name} ({yr}), covers {cov:.0%} of the scene' + (f'; others: {[c[3] for c in cands[1:4]]}' if len(cands) > 1 else ''))
        deck, hi, ground, meta, (W0, N0, nx, ny) = grid_ept(scene, url, cell, log)
        off, n = datum_check(scene, ground, W0, N0, cell, alt)
        log(f'deck_surface: lidar ground - scene terrain median {off if off is None else round(off, 3)} m over {n} cells')
        if off is None:
            off = 0.
        if abs(off) > 5:
            raise SystemExit(f'deck_surface: vertical datum mismatch {off:.2f} m (units / datum): not written')
        arrays = dict(deck=deck - alt - off, hi=hi - alt - off)
        rec = dict(source=dict(meta, coverage=round(cov, 3), year=yr), west_m=W0, north_m=N0, cell_m=[cell, cell], layers=['deck', 'hi'],
                   datum_offset_m=round(off, 3), datum_cells=n)
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO(); np.savez_compressed(buf, **{k: v.astype(np.float32) for k, v in arrays.items()}); data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    f = OUT / f'{scene_path.stem}_{sha[:12]}.npz'
    rec.update(schema_version=VERSION, generator='tools/prepare_deck_surface_v1.py', file=str(f.relative_to(ROOT)).replace('\\', '/'), sha256=sha,
               shape=list(next(iter(arrays.values())).shape), heights='metres above the scene origin altitude (scene local z)',
               prepared_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if dry:
        return dict(status='dry_run', record=rec)
    f.write_bytes(data)
    scene = json.loads(scene_path.read_text(encoding='utf-8'))     # re-read: only this key changes
    scene['deck_surface_v1'] = rec
    scene_path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    log(f'deck_surface: wrote {f} ({len(data) / 1e6:.1f} MB) and scene key deck_surface_v1 -> {scene_path.name}')
    return dict(status='ok', record=rec)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--cell', type=float, default=1.0)
    ap.add_argument('--dataset'); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    r = prepare(a.scene, a.cell, a.dataset, a.dry_run)
    print(json.dumps({k: v for k, v in r.items()}, indent=1, default=str)[:3000])
