"""MIT. Radar scene pack v3 (site-generic): lidar DSM/DTM + Truth Tracks classes/imagery/objects on one local ENU grid.

v3 over v2: lidar CRS and vertical datum read from the LAZ headers; Truth Tracks DTM gaps aligned to the lidar datum by
median offset; water from lidar class-9 / no-return components (inland or coastal, any elevation) with per-body levels;
containers and cranes only inside mapped port land use, other unmapped raised structures are generic buildings.

    radar/venv/Scripts/python.exe -I tools/radar/export_scene_pack_v2.py data/scenes/radar_portla_v2_classes_v3.json \
        $TT_WORK_ROOT/Saved/Runs/radar/scenes/<site> --laz-dir <laz dir> --collect-utc <ISO> --lidar-project <name>

Reads only. Grid: row 0 = north edge, col 0 = west edge, x0/y0 = ENU of pixel (0,0) centre. Arrays hold the lidar's vertical datum (usually NAVD88 orthometric)
heights (metres, GEOID18); ellipsoid height h = H + geoid_undulation_m. Horizontal frame = Truth Tracks local frame
(equirectangular from the origin with WGS84 radii), which matches a true ENU tangent plane to < 1 cm within 600 m.
"""
import argparse
import datetime as dt
import glob
import json
import math
import sys
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene_pack_v1 import TT_CLASSES, osm_features, poly_mask, sample, seg_dist  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[2]
# radar material ids (uint8). TT ground classes keep their names; geometry/lidar evidence overrides them.
MATERIALS = ['unclassified', 'water', 'asphalt', 'concrete', 'pavers', 'gravel', 'soil', 'sand', 'grass', 'dry_grass', 'tree',
             'shrub_forest_floor', 'rock', 'mud_wetland', 'rail_ballast', 'steel_container', 'metal_roof', 'roof_flat', 'roof_pitched',
             'crane_steel', 'storage_tank', 'ship_steel', 'bridge_deck_concrete', 'pier_deck', 'elevated_structure_other', 'snow_ice', 'crop', 'special', 'paved_unclassified']
MID = {n: i for i, n in enumerate(MATERIALS)}
TT_TO = {'grass': 'grass', 'dry_grass': 'dry_grass', 'forest_floor': 'shrub_forest_floor', 'soil': 'soil', 'sand': 'sand', 'rock': 'rock',
         'snow_ice': 'snow_ice', 'gravel': 'gravel', 'asphalt': 'asphalt', 'concrete': 'concrete', 'paving': 'pavers',
         'mud_wetland': 'mud_wetland', 'crop_green': 'crop', 'crop_bare': 'crop', 'pasture': 'grass', 'special': 'special'}
SOURCES = {
    'water': 'OSM coastline sea mask (TT coast.land_polygons complement) with lidar nDSM < 1 m above the water surface',
    'rail_ballast': 'OSM railway=rail centreline, 2.0 m half-width per track, lidar nDSM < 1.5 m',
    'steel_container': 'lidar nDSM 1.5-20 m on land, not a mapped building/tank, not green (port: container stacks; also trucks, chassis, light poles)',
    'metal_roof': 'TT building footprint (OSM) with lidar height; TT roof material metal/steel',
    'roof_flat': 'TT building footprint (OSM), flat roof (membrane/gravel/concrete)', 'roof_pitched': 'TT building footprint (OSM), pitched roof',
    'crane_steel': 'lidar nDSM > 20 m on land or wharf, not a mapped building (ship-to-shore / gantry cranes)',
    'storage_tank': 'TT industrial_v1 storage tank (OSM man_made=storage_tank)', 'ship_steel': 'lidar returns > 1 m above the sea surface inside the sea mask (vessels present at lidar time)',
    'bridge_deck_concrete': 'lidar class 17 (bridge deck)', 'pier_deck': 'OSM man_made=pier', 'tree': 'lidar nDSM > 1.5 m with green NAIP (ExG) or TT tree cover',
    'elevated_structure_other': 'lidar nDSM > 1.5 m not otherwise explained',
    'paved_unclassified': 'land with no Truth Tracks surface class (built-up WorldCover, no OSM surface); in this port mostly asphalt/concrete yard paving',
}


def local_from_lonlat(lon, lat, lat0, lon0):
    a, e2 = 6378137.0, 6.69437999014e-3; s = math.sin(math.radians(lat0))
    rn = a / math.sqrt(1 - e2 * s * s); rm = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    return np.radians(lon - lon0) * rn * math.cos(math.radians(lat0)), np.radians(lat - lat0) * rm


def lidar_crs(laz_files):
    """(horizontal CRS, vertical CRS name or None) from the first LAZ header that declares one."""
    from pyproj import CRS
    for f in laz_files:
        with laspy.open(f) as r:
            crs = r.header.parse_crs()
        if crs is None:
            continue
        if crs.is_compound:
            return CRS.from_user_input(crs.sub_crs_list[0]), crs.sub_crs_list[1].name
        return CRS.from_user_input(crs), None
    raise SystemExit('no CRS in LAZ headers')


def grid_lidar(laz_files, lat0, lon0, half, cell, n):
    hz, _ = lidar_crs(laz_files)
    to_ll = Transformer.from_crs(hz, 'EPSG:4326', always_xy=True)
    to_utm = Transformer.from_crs('EPSG:4326', hz, always_xy=True)
    unit = hz.axis_info[0].unit_conversion_factor if hz.axis_info else 1.0  # US survey feet in state-plane projects
    zunit = unit  # 3DEP state-plane-feet projects also store heights in feet
    cx, cy = to_utm.transform(lon0, lat0); m = (half + 20) / unit
    dsm = np.full(n * n, -np.inf, np.float32); gsum = np.zeros(n * n); gcnt = np.zeros(n * n, np.int32)
    wmax = np.full(n * n, -np.inf, np.float32); bridge = np.zeros(n * n, bool); cnt = np.zeros(n * n, np.int32)
    bld = np.zeros(n * n, np.int32); veg = np.zeros(n * n, np.int32)
    meta = []; cover = np.zeros(n * n, bool)
    spans = []  # nominal tile size: the largest data extent rounded to 100 m (a tile that is mostly water has a smaller extent)
    for f in laz_files:
        with laspy.open(f) as r:
            spans.append(max(r.header.maxs[0] - r.header.mins[0], r.header.maxs[1] - r.header.mins[1]))
    tile = max(100.0, round(max(spans) / 100.0) * 100.0) if spans else 0.0
    for f in laz_files:
        with laspy.open(f) as r:
            meta.append({'file': Path(f).name, 'points': r.header.point_count, 'file_date': str(r.header.date)})
            h = r.header  # tile footprint -> coverage (cells outside every tile have no lidar, which is not 'no return')
            x0 = np.floor(h.mins[0] / tile) * tile; y0 = np.floor(h.mins[1] / tile) * tile  # snap to the tile grid
            gx, gy = np.meshgrid(np.linspace(x0, x0 + tile, 40), np.linspace(y0, y0 + tile, 40))
            lo, la = to_ll.transform(gx.ravel(), gy.ravel()); ex, ny = local_from_lonlat(lo, la, lat0, lon0)
            c0, c1 = np.clip(np.floor((np.array([ex.min(), ex.max()]) + half) / cell).astype(int), 0, n - 1)
            r0, r1 = np.clip(np.floor((half - np.array([ny.max(), ny.min()])) / cell).astype(int), 0, n - 1)
            cover.reshape(n, n)[r0:r1 + 1, c0:c1 + 1] = True
            for ch in r.chunk_iterator(5_000_000):
                x, y, c = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.classification)
                z = (np.asarray(ch.z) * zunit).astype(np.float32)
                k = (np.abs(x - cx) < m * 1.05) & (np.abs(y - cy) < m * 1.05) & ~np.isin(c, (7, 18))
                if not k.any():
                    continue
                lon, lat = to_ll.transform(x[k], y[k]); ex, ny = local_from_lonlat(lon, lat, lat0, lon0)
                col = np.floor((ex + half) / cell).astype(np.int64); row = np.floor((half - ny) / cell).astype(np.int64)
                ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
                idx = row[ok] * n + col[ok]; zz = z[k][ok]; cc = c[k][ok]
                np.maximum.at(dsm, idx, zz); np.add.at(cnt, idx, 1)
                g = cc == 2; np.add.at(gsum, idx[g], zz[g]); np.add.at(gcnt, idx[g], 1)
                w = cc == 9; np.maximum.at(wmax, idx[w], zz[w])
                bridge[idx[cc == 17]] = True
                np.add.at(bld, idx[cc == 6], 1); np.add.at(veg, idx[(cc >= 3) & (cc <= 5)], 1)
    dtm = np.where(gcnt > 0, gsum / np.maximum(gcnt, 1), np.nan).astype(np.float32)
    dsm[~np.isfinite(dsm)] = np.nan; wmax[~np.isfinite(wmax)] = np.nan
    return (dsm.reshape(n, n), dtm.reshape(n, n), wmax.reshape(n, n), bridge.reshape(n, n), cnt.reshape(n, n), meta,
            cover.reshape(n, n), bld.reshape(n, n) > 0, veg.reshape(n, n) > 0)


def fill_nearest(a, mask=None):
    bad = ~np.isfinite(a) if mask is None else mask
    if not bad.any():
        return a
    _, (iy, ix) = ndimage.distance_transform_edt(bad, return_indices=True)
    return a[iy, ix]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene', type=Path); ap.add_argument('out', type=Path); ap.add_argument('--laz-dir', type=Path, required=True)
    ap.add_argument('--half', type=float, default=600); ap.add_argument('--cell', type=float, default=0.5)
    ap.add_argument('--collect-utc', required=True); ap.add_argument('--lidar-project', required=True)
    ap.add_argument('--tide-scene', type=Path, help='scene whose coastal_tides samples to use when this scene has none')
    a = ap.parse_args()
    S = json.loads(a.scene.read_text(encoding='utf-8')); a.out.mkdir(parents=True, exist_ok=True)
    origin, t = S['origin'], S['terrain']; lat0, lon0 = origin['latitude'], origin['longitude']
    n = int(round(2 * a.half / a.cell)); c = a.cell
    xs = -a.half + (np.arange(n) + .5) * c; ys = a.half - (np.arange(n) + .5) * c
    X, Y = np.meshgrid(xs, ys); fx, fy = X.ravel(), Y.ravel()

    laz = sorted(glob.glob(str(a.laz_dir / '*.laz')))
    dsm, dtm_l, wmax, bridge, cnt, lmeta, cover, lbld, lveg = grid_lidar(laz, lat0, lon0, a.half, c, n)
    hz_crs, vert_name = lidar_crs(laz)
    # Truth Tracks DTM where lidar has no ground return, moved onto the lidar's vertical datum by the median difference
    H = np.asarray(t['heights_m'], np.float32).reshape(t['height'], t['width']) + t['origin_source_elevation_m']
    dtm_tt = sample(H, t, fx, fy, nodes=True).reshape(n, n).astype(np.float32)
    both = np.isfinite(dtm_l)
    tt_offset = float(np.median(dtm_l[both] - dtm_tt[both])) if both.sum() > 1000 else 0.0
    dtm_tt = dtm_tt + np.float32(tt_offset)
    # ground: lidar ground cells, small gaps filled from neighbouring ground, large gaps (under stacks/buildings) from 3DEP DTM
    g = np.isfinite(dtm_l)
    near = ndimage.distance_transform_edt(~g) * c <= 1.0
    dtm = np.where(g, dtm_l, np.where(near, fill_nearest(dtm_l), dtm_tt)).astype(np.float32)
    holes = ~np.isfinite(dsm)
    small = holes & (ndimage.distance_transform_edt(holes) * c <= 1.5)
    dsm_f = fill_nearest(dsm)
    dsm = np.where(small, dsm_f, dsm)

    # water (sea) mask and surface level
    land = np.zeros((n, n), bool)
    for poly in S['coast'].get('land_polygons', []):
        land |= poly_mask(poly, X, Y, c)[0]
    # water: lidar class-9 returns plus connected no-return cells inside lidar coverage (water absorbs the laser); a
    # component is kept when it holds class-9 returns or lies mostly in mapped coastal water. Any elevation (rivers, lakes).
    w9 = np.isfinite(wmax)
    cand = (w9 | ((cnt == 0) & cover)) & ~bridge
    cand = ndimage.binary_closing(ndimage.binary_opening(cand, iterations=1), iterations=4)
    mapped_sea = (~land if S['coast'].get('status') == 'resolved' else np.zeros((n, n), bool)) & cover
    lab, nl = ndimage.label(cand)
    keep = np.zeros(nl + 1, bool)
    if nl:
        idx = range(1, nl + 1)
        area = ndimage.sum(cand, lab, idx) * c * c
        n9 = ndimage.sum(w9, lab, idx); nsea = ndimage.sum(mapped_sea, lab, idx)
        keep[1:] = (area > 400) & ((np.asarray(n9) > 20) | (np.asarray(nsea) * c * c > 0.5 * area))
    sea = keep[lab]
    holes = ndimage.binary_fill_holes(sea) & ~sea  # vessels/boats return lidar points: fill small enclosed holes
    lab2, _ = ndimage.label(holes)
    for i, sl in enumerate(ndimage.find_objects(lab2), 1):
        m = lab2[sl] == i
        if m.sum() * c * c < 40000:
            sea[sl][m] = True
    # per-body water level: median class-9 elevation of the body (else median lidar ground on its shore)
    lab, nl = ndimage.label(sea); body_level = np.full(nl + 1, np.nan)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i; w = w9[sl] & m
        if w.sum() > 20:
            body_level[i] = float(np.median(wmax[sl][w]))
        else:
            ring = ndimage.binary_dilation(m, iterations=3) & ~m & np.isfinite(dtm_l[sl])
            body_level[i] = float(np.median(dtm_l[sl][ring])) if ring.any() else float(np.median(dtm_tt[sl][m]))
    wl_lidar = float(np.nanmedian(wmax[sea & np.isfinite(wmax)])) if (sea & np.isfinite(wmax)).any() else None
    utc = dt.datetime.fromisoformat(a.collect_utc.replace('Z', '+00:00')).timestamp()
    tsrc = S if (S.get('coastal_tides') or {}).get('samples') else (json.loads(a.tide_scene.read_text(encoding='utf-8')) if a.tide_scene else S)
    smp = np.asarray((tsrc.get('coastal_tides') or {}).get('samples') or [[0, 0]], float)
    tide = float(np.interp(utc, smp[:, 0], smp[:, 1])) if len(smp) > 1 and smp[0, 0] <= utc <= smp[-1, 0] else None
    level = tide if tide is not None else (wl_lidar if wl_lidar is not None else 0.0)
    lvl = body_level[lab]  # lidar-epoch level per body; mapped coastal bodies use the tide at the collect when known
    if tide is not None and mapped_sea.any():
        lvl = np.where(np.isin(lab, np.unique(lab[sea & mapped_sea])) & sea, tide, lvl)
    above_sea = np.where(np.isfinite(dsm), dsm, -1e9) - np.where(np.isfinite(body_level[lab]), body_level[lab], level)
    vessel = sea & (above_sea > 1.0) & ~bridge
    water = sea & ~vessel & ~bridge
    dsm = np.where(water, lvl, dsm)                             # water surface per body
    dsm = np.where(~np.isfinite(dsm), dtm, np.maximum(dsm, dtm)).astype(np.float32)
    dtm = np.where(sea & np.isfinite(lvl), np.minimum(dtm, lvl), dtm).astype(np.float32)  # no bathymetry: DTM = level
    ndsm = dsm - dtm

    rgb_src = np.asarray(Image.open(ROOT / t['imagery_file']).convert('RGB'))
    rgb = np.clip(np.rint(sample(rgb_src.astype(np.float32), t['imagery_extent_m'], fx, fy, nodes=False)), 0, 255).astype(np.uint8).reshape(n, n, 3)
    r_, g_, b_ = [rgb[..., i].astype(np.float32) for i in range(3)]
    green = (2 * g_ - r_ - b_) > 18

    sc = S['ground_materials']['surface_classes_v3']
    W = np.concatenate([np.asarray(Image.open(ROOT / w['file']).convert('RGBA')) for w in sc['weights']], axis=2)
    gi = sample(np.argmax(W, axis=2).astype(np.float32), sc['extent_m'], fx, fy, nodes=False, order=0).reshape(n, n).astype(int)
    lut = np.array([MID[TT_TO[nm]] for nm in TT_CLASSES], np.uint8)
    mat = lut[gi]
    unk = sample((W.max(axis=2) == 0).astype(np.float32), sc['extent_m'], fx, fy, nodes=False, order=0).reshape(n, n) > 0
    mat[unk] = MID['paved_unclassified']

    objects = []
    feats = osm_features(ROOT / 'data/osm_sources' / (S['source']['raw_sha256'] + '.xml'), origin)
    struct = (ndsm > 1.5) & ~sea
    # port context: any OSM element in this scene's extract tagged as a port / container terminal (Truth Tracks clips
    # multipolygon land use into fragments, so the tag decides for the whole scene; mapped buildings override below)
    def is_port(tags):
        tg = {k: str(v).lower() for k, v in (tags or {}).items()}
        return (tg.get('industrial') in ('port', 'container_terminal') or tg.get('landuse') in ('port', 'harbour')
                or tg.get('harbour') in ('yes', 'port') or 'container terminal' in tg.get('name', ''))
    port_tagged = any(is_port(lc.get('tags')) for lc in S.get('landcover') or []) or any(is_port(f['tags']) for f in feats)
    port = np.full((n, n), port_tagged)
    if lveg.any() or lbld.any():  # the project classifies vegetation / buildings: trust it over NAIP greenness
        green = (lveg & ~lbld) | (green & ~lbld)
    mat[struct & green] = MID['tree']
    mat[struct & ~green & port & (ndsm <= 20)] = MID['steel_container']
    mat[struct & ~green & port & (ndsm > 20)] = MID['crane_steel']
    mat[struct & ~green & ~port] = MID['elevated_structure_other']
    for f in feats:
        tg = f['tags']
        if tg.get('railway') == 'rail':
            m = np.zeros((n, n), bool)
            for p, q in zip(f['pts'][:-1], f['pts'][1:]):
                m |= seg_dist(X, Y, p, q) <= 2.0
            mat[m & ~sea & (ndsm < 1.5)] = MID['rail_ballast']
            objects.append({'id': 'osm_' + f['id'], 'class': 'rail_track', 'polyline_enu': np.round(f['pts'], 3).tolist()})
        elif tg.get('man_made') == 'pier':
            pts = f['pts']
            m = poly_mask(pts, X, Y, c)[0] if pts[0] == pts[-1] and len(pts) > 3 else np.any(
                [seg_dist(X, Y, p, q) <= float(tg.get('width', 6)) / 2 for p, q in zip(pts[:-1], pts[1:])], axis=0)
            mat[m & (ndsm < 1.5)] = MID['pier_deck']
            objects.append({'id': 'osm_' + f['id'], 'class': 'pier', 'footprint_enu': np.round(pts, 3).tolist()})
        elif tg.get('man_made') == 'crane' or tg.get('crane:type'):
            objects.append({'id': 'osm_' + f['id'], 'class': 'crane', 'geometry_enu': np.round(f['pts'], 3).tolist(), 'tags': tg})
    for b in S['buildings']:
        fp = np.asarray(b['footprint'], float); m, box = poly_mask(fp, X, Y, c)
        if box is None or not m.any():
            continue
        rd = b.get('roof_detail') or {}; rm = str((b.get('facade_detail') or {}).get('roof_material') or '').lower()
        shape = rd.get('shape', 'flat')
        name = 'metal_roof' if any(k in rm for k in ('metal', 'steel', 'tin', 'corrug')) else 'roof_flat' if shape == 'flat' else 'roof_pitched'
        mat[m & (ndsm > 1.0)] = MID[name]
        lh = ndsm[m]; top = float(np.nanpercentile(lh, 95)) if lh.size else None
        objects.append({'id': b['id'], 'class': 'building', 'footprint_enu': np.round(fp[:, :2], 3).tolist(), 'base_z_navd88_m': round(float(np.median(dtm[m])), 3),
                        'height_m_lidar_p95': None if top is None else round(top, 2), 'height_m_truth_tracks': b['height_m'], 'roof_type': shape,
                        'roof_material': rm or None, 'material': name, 'tags': b.get('tags', {})})
    for o in (S.get('industrial_v1') or {}).get('objects', []):
        if o['cls'] in ('road_marking', 'street_light'):
            continue
        ox, oy = o['xy']; r = float(o.get('r') or max((p[7] for p in o['parts'] if p[0].startswith('cyl')), default=0))
        rec = {'id': o['id'], 'class': o['cls'], 'kind': o['kind'], 'center_enu': [ox, oy], 'yaw_deg': o['yaw'],
               'top_height_m_truth_tracks': round(max(p[3] + p[9] for p in o['parts']), 2)}
        if o['kind'] == 'tank' and r > 0:
            m = np.hypot(X - ox, Y - oy) <= r; mat[m] = MID['storage_tank']; rec['radius_m'] = round(r, 2)
            if m.any():
                rec['height_m_lidar_p95'] = round(float(np.percentile(ndsm[m], 95)), 2)
        objects.append(rec)
    mat[bridge] = MID['bridge_deck_concrete']; mat[vessel] = MID['ship_steel']; mat[water] = MID['water']

    # crane / container-stack blobs from lidar (connected components on land)
    lab, nl = ndimage.label(~sea & (ndsm > 20) & ~green)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        if m.sum() * c * c < 4:
            continue
        rr, cc = np.nonzero(m); rr = rr + sl[0].start; cc = cc + sl[1].start
        objects.append({'id': f'lidar_tall_{i}', 'class': 'crane_or_tall_structure', 'source': 'lidar nDSM > 20 m component',
                        'bbox_enu': [float(xs[cc.min()]), float(ys[rr.max()]), float(xs[cc.max()]), float(ys[rr.min()])],
                        'top_navd88_m': round(float(dsm[rr, cc].max()), 2), 'area_m2': round(float(m.sum() * c * c), 1)})
    lab, nl = ndimage.label(vessel)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        if m.sum() * c * c < 50:
            continue
        rr, cc = np.nonzero(m); rr = rr + sl[0].start; cc = cc + sl[1].start
        objects.append({'id': f'lidar_vessel_{i}', 'class': 'moored_ship', 'source': 'lidar returns above sea surface (lidar date, not SAR date)',
                        'bbox_enu': [float(xs[cc.min()]), float(ys[rr.max()]), float(xs[cc.max()]), float(ys[rr.min()])],
                        'top_navd88_m': round(float(dsm[rr, cc].max()), 2), 'area_m2': round(float(m.sum() * c * c), 1)})

    np.save(a.out / 'dsm.npy', dsm.astype(np.float32)); np.save(a.out / 'dtm.npy', dtm.astype(np.float32))
    np.save(a.out / 'material.npy', mat.astype(np.uint8)); np.save(a.out / 'rgb.npy', rgb); np.save(a.out / 'water.npy', water)
    counts = np.bincount(mat.ravel(), minlength=len(MATERIALS))
    (a.out / 'material_legend.json').write_text(json.dumps({str(i): nm for i, nm in enumerate(MATERIALS)}, indent=1))
    (a.out / 'material_sources.json').write_text(json.dumps({nm: {'id': i, 'cells': int(counts[i]), 'source': SOURCES.get(nm, f'Truth Tracks surface_classes_v3 ({nm})')}
                                                             for i, nm in enumerate(MATERIALS)}, indent=1))
    (a.out / 'objects.json').write_text(json.dumps({'frame': 'local ENU metres (scene.json); heights in scene.json height_ref', 'objects': objects}, indent=1))

    vn = (vert_name or '').upper()
    if not vert_name:
        vsrc, vref, vnote = None, 'hae', 'lidar heights are ellipsoidal (no vertical CRS in the LAZ header)'
    elif 'NAVD' in vn:
        vsrc, vref, vnote = 'EPSG:4269+5703', 'orthometric', 'NAVD88 (GEOID18 via PROJ: EPSG:4269+5703 -> EPSG:4979)'
    else:  # local / mean-sea-level datums (e.g. Hawaii LMSL): EGM2008 as the nearest global geoid, flagged
        vsrc, vref, vnote = 'EPSG:4326+3855', 'orthometric', f'{vert_name}: approximated with EGM2008 (EPSG:4326+3855) undulation'
    to_hae = Transformer.from_crs(vsrc, 'EPSG:4979', always_xy=True) if vsrc else None
    h0_ortho = float(dtm[n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1].mean())
    N = float(to_hae.transform(lon0, lat0, 0.0)[2]) if to_hae else 0.0
    tdate = sorted(m['file_date'] for m in lmeta)
    scene = {
        'res_m': c, 'origin_lat': lat0, 'origin_lon': lon0, 'origin_h': round(h0_ortho + N, 3), 'origin_h_ref': 'hae',
        'x0': float(xs[0]), 'y0': float(ys[0]), 'shape': [n, n], 'row0': 'north', 'col_axis': 'east',
        'height_ref': vref, 'height_datum': f'{vert_name or "ellipsoid"}, metres; h_hae = H + geoid_undulation_m', 'geoid_undulation_m': round(N, 3),
        'origin_h_orthometric': round(h0_ortho, 3), 'geoid_model': vnote, 'truth_tracks_dtm_offset_m': round(tt_offset, 3),
        'lidar_project': a.lidar_project, 'lidar_date': 'acquired 2023-2024 (B23 project); LAZ file dates ' + ', '.join(tdate),
        'lidar_tiles': lmeta, 'lidar_crs': f'{hz_crs.name} + {vert_name or "ellipsoidal heights"}',
        'horizontal_frame': 'Truth Tracks local frame: equirectangular from origin with WGS84 radii (true ENU tangent plane within <1 cm at 600 m; '
                            'z values are NOT curvature-corrected, true ENU up = H - r^2/(2R), 2.8 cm at 600 m). NAD83(2011)->WGS84 ~1 m shift not applied.',
        'water_level': {'tide_navd88_m_at_collect': tide, 'lidar_water_surface_navd88_m': wl_lidar, 'collect_utc': a.collect_utc,
                        'tide_station': (tsrc.get('coastal_tides') or {}).get('station'),
                        'note': 'dsm over open water = tide prediction at the SAR collect; dtm over sea = same (no bathymetry). Sea mask from lidar (no OSM coastline in this extract)'},
        'imagery': {'source': 'USDA NAIP', 'items': [s['item_id'] for s in t['imagery_source']['sources']], 'acquired': sorted({s['acquisition_datetime'][:10] for s in t['imagery_source']['sources']})},
        'truth_tracks_scene': a.scene.name, 'arrays': ['dsm.npy', 'dtm.npy', 'material.npy', 'rgb.npy', 'water.npy'],
        'port_context': bool(port_tagged),
        'limitations': ['Where the lidar project has no building/vegetation classes, building/tree/container materials are inferred from nDSM + NAIP greenness + OSM (containers/cranes only in mapped port land use)',
                        'Container stacks and moored ships are as at lidar acquisition (2023-24), not the 2025-01-09 SAR collect',
                        'NAIP imagery 2022; Truth Tracks classes from WorldCover 2021 + OSM'],
    }
    (a.out / 'scene.json').write_text(json.dumps(scene, indent=1))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, ListedColormap
    from matplotlib.patches import Patch
    ext = [-a.half, a.half, -a.half, a.half]
    Image.fromarray(rgb).save(a.out / 'quicklook_rgb.png')
    cmap = ListedColormap(plt.get_cmap('tab20').colors + plt.get_cmap('tab20b').colors[:len(MATERIALS) - 20])
    fig, ax = plt.subplots(figsize=(12, 9.5)); ax.imshow(mat, extent=ext, cmap=cmap, vmin=-.5, vmax=len(MATERIALS) - .5, interpolation='nearest')
    ax.legend(handles=[Patch(color=cmap(i), label=f'{i} {nm}') for i, nm in enumerate(MATERIALS) if counts[i]], loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
    ax.set_title('material.npy'); fig.tight_layout(); fig.savefig(a.out / 'quicklook_material.png', dpi=110); plt.close(fig)
    ls = LightSource(azdeg=315, altdeg=45)
    hs = ls.shade(dsm, cmap=plt.get_cmap('terrain'), blend_mode='overlay', vert_exag=2, dx=c, dy=c, vmin=float(np.percentile(dsm, 1)), vmax=float(np.percentile(dsm, 99.8)))
    Image.fromarray((hs[..., :3] * 255).astype(np.uint8)).save(a.out / 'quicklook_dsm_hillshade.png')
    fig, ax = plt.subplots(figsize=(10, 9)); im = ax.imshow(dsm, extent=ext, cmap='terrain', vmin=float(np.percentile(dsm, 1)), vmax=float(np.percentile(dsm, 99.8)))
    fig.colorbar(im, label='DSM m (' + vref + ')'); ax.set_title('dsm.npy'); fig.tight_layout(); fig.savefig(a.out / 'quicklook_dsm.png', dpi=110); plt.close(fig)
    print(json.dumps({'shape': [n, n], 'lidar_cells_with_returns': float((cnt > 0).mean()), 'lidar_ground_frac': float(g.mean()),
                      'dsm_range': [float(dsm.min()), float(dsm.max())], 'water_frac': float(water.mean()), 'vessel_frac': float(vessel.mean()),
                      'tide': tide, 'lidar_water': wl_lidar, 'N': N, 'origin_h_hae': scene['origin_h'], 'objects': len(objects),
                      'materials': {nm: int(counts[i]) for i, nm in enumerate(MATERIALS) if counts[i]}}, indent=1))


if __name__ == '__main__':
    main()
