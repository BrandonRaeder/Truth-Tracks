"""MIT. Export a static radar "scene pack" (rasters on one ENU grid + objects) from a prepared Truth Tracks scene.

    .venv/Scripts/python.exe tools/radar/export_scene_pack_v1.py data/scenes/radar_portla_v1_classes_v3.json \
        $TT_WORK_ROOT/Saved/Runs/radar/scenes/portla_v1 --half 600 --cell 0.5 [--osm data/osm_sources/<sha>.xml]

Reads only; writes dsm/dtm/material/rgb/water .npy, material_legend.json, objects.json, scene.json and quick-look PNGs.
Grid: row 0 = north edge, col 0 = west edge; cell (i, j) centre x = -half + (j + .5) * cell, y = half - (i + .5) * cell.
"""
import argparse
import datetime as dt
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[2]
TT_CLASSES = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete', 'paving',
              'mud_wetland', 'crop_green', 'crop_bare', 'pasture', 'special']
# radar material ids: 1..16 = Truth Tracks ground classes (surface_classes_v3 argmax); 20+ = overrides from geometry
EXTRA = {
    20: ('water_sea', 'coast.land_polygons complement (OSM directed coastline) / water_surfaces'),
    21: ('rail_track_ballast_steel', 'OSM railway=rail centreline, 2.0 m half-width per track (steel rails on ballast)'),
    22: ('concrete_pier_deck', 'OSM man_made=pier polygon/line (deck over water)'),
    23: ('steel_storage_tank', 'industrial_v1 storage tank (OSM man_made=storage_tank)'),
    24: ('roof_metal', 'building roof, Truth Tracks roof material metal/steel'),
    25: ('roof_flat_membrane', 'building roof, flat roof (membrane/gravel/concrete)'),
    26: ('roof_shingle_tile', 'building roof, pitched shingle/tile'),
    27: ('roof_other', 'building roof, other/unknown material'),
    28: ('tree_canopy', 'vegetation instance crown (Truth Tracks inferred tree)'),
}


def sample(arr, ext, xs, ys, nodes, order=1):
    """Sample a north-up raster covering ext (node- or cell-registered) at ENU points."""
    h, w = arr.shape[:2]
    if nodes:
        col = (xs - ext['west_m']) / (ext['east_m'] - ext['west_m']) * (w - 1)
        row = (ext['north_m'] - ys) / (ext['north_m'] - ext['south_m']) * (h - 1)
    else:
        col = (xs - ext['west_m']) / (ext['east_m'] - ext['west_m']) * w - .5
        row = (ext['north_m'] - ys) / (ext['north_m'] - ext['south_m']) * h - .5
    if arr.ndim == 2:
        return map_coordinates(arr, [row, col], order=order, mode='nearest')
    return np.stack([map_coordinates(arr[..., c], [row, col], order=order, mode='nearest') for c in range(arr.shape[2])], -1)


def poly_mask(poly, X, Y, cell):
    poly = np.asarray(poly, float)[:, :2]
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    m = np.zeros(X.shape, bool)
    j0, j1 = np.searchsorted(X[0], [x0 - cell, x1 + cell]); i0, i1 = np.searchsorted(-Y[:, 0], [-y1 - cell, -y0 + cell])
    if j1 <= j0 or i1 <= i0:
        return m, None
    sub = np.c_[X[i0:i1, j0:j1].ravel(), Y[i0:i1, j0:j1].ravel()]
    m[i0:i1, j0:j1] = MPath(poly).contains_points(sub).reshape(i1 - i0, j1 - j0)
    return m, (i0, i1, j0, j1)


def tri_heights(verts, tris, X, Y, out):
    """Max-composite planar roof triangles (local z) into out (nan = none)."""
    v = np.asarray(verts, float)
    for t in np.asarray(tris, int).reshape(-1, 3):
        a, b, c = v[t]
        x0, x1 = min(a[0], b[0], c[0]), max(a[0], b[0], c[0]); y0, y1 = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        j0, j1 = np.searchsorted(X[0], [x0, x1]); i0, i1 = np.searchsorted(-Y[:, 0], [-y1, -y0])
        if j1 <= j0 or i1 <= i0:
            continue
        px, py = X[i0:i1, j0:j1], Y[i0:i1, j0:j1]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
        l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        o = out[i0:i1, j0:j1]
        o[inside] = np.fmax(o[inside], z[inside])


def osm_features(path, origin):
    """Ways from the scene's own OSM extract projected with the scene's equirectangular local approximation."""
    root = ET.parse(path).getroot()
    lat0, lon0 = origin['latitude'], origin['longitude']
    # WGS84 local radii at the origin (same curvature approximation as the scene's local frame)
    a, e2 = 6378137.0, 6.69437999014e-3; s = math.sin(math.radians(lat0))
    rn = a / math.sqrt(1 - e2 * s * s); rm = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    nodes = {n.get('id'): ((float(n.get('lon')) - lon0) * math.radians(1) * rn * math.cos(math.radians(lat0)),
                           (float(n.get('lat')) - lat0) * math.radians(1) * rm) for n in root.iter('node')}
    out = []
    for w in root.iter('way'):
        tags = {t.get('k'): t.get('v') for t in w.findall('tag')}
        pts = [nodes[nd.get('ref')] for nd in w.findall('nd') if nd.get('ref') in nodes]
        if pts:
            out.append({'id': 'way/' + w.get('id'), 'tags': tags, 'pts': pts})
    return out


def seg_dist(X, Y, p, q):
    p, q = np.asarray(p), np.asarray(q); d = q - p; L = float(d @ d)
    t = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / max(L, 1e-12), 0, 1)
    return np.hypot(X - p[0] - t * d[0], Y - p[1] - t * d[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--half', type=float, default=600); ap.add_argument('--cell', type=float, default=0.5)
    ap.add_argument('--osm', type=Path); ap.add_argument('--collect-utc', default='2025-01-09T18:05:21Z')
    ap.add_argument('--ellipsoid-offset', type=float, help='NAVD88 -> WGS84 ellipsoid: h = H + this (GEOID18 N, metres)')
    a = ap.parse_args()
    S = json.loads(a.scene.read_text(encoding='utf-8')); a.out.mkdir(parents=True, exist_ok=True)
    origin, t = S['origin'], S['terrain']
    n = int(round(2 * a.half / a.cell)); c = a.cell
    xs = -a.half + (np.arange(n) + .5) * c; ys = a.half - (np.arange(n) + .5) * c
    X, Y = np.meshgrid(xs, ys); fx, fy = X.ravel(), Y.ravel()

    # DTM: rendered terrain node grid (row 0 north), heights relative to origin.altitude_m (NAVD88)
    H = np.asarray(t['heights_m'], np.float32).reshape(t['height'], t['width'])
    dtm = sample(H, t, fx, fy, nodes=True).reshape(n, n).astype(np.float32)

    # RGB: Truth Tracks terrain imagery (NAIP), cell-registered over imagery_extent_m
    rgb_src = np.asarray(Image.open(ROOT / t['imagery_file']).convert('RGB'))
    rgb = np.clip(np.rint(sample(rgb_src.astype(np.float32), t['imagery_extent_m'], fx, fy, nodes=False)), 0, 255).astype(np.uint8).reshape(n, n, 3)

    # ground classes: argmax of the 16 surface_classes_v3 weights (4 RGBA PNGs)
    sc = S['ground_materials']['surface_classes_v3']
    W = np.concatenate([np.asarray(Image.open(ROOT / w['file']).convert('RGBA')) for w in sc['weights']], axis=2)
    gi = sample(np.argmax(W, axis=2).astype(np.float32), sc['extent_m'], fx, fy, nodes=False, order=0).reshape(n, n)
    material = (gi.astype(np.uint16) + 1)
    covered = sample((W.max(axis=2) > 0).astype(np.float32), sc['extent_m'], fx, fy, nodes=False, order=0).reshape(n, n) > 0
    material[~covered] = 0

    # water: complement of OSM coastline land polygons
    land = np.zeros((n, n), bool)
    for poly in S['coast'].get('land_polygons', []):
        land |= poly_mask(poly, X, Y, c)[0]
    water = ~land if S['coast'].get('status') == 'resolved' else np.zeros((n, n), bool)
    material[water] = 20

    dsm = dtm.copy(); objects = []
    roof_z = np.full((n, n), np.nan, np.float32)

    feats = osm_features(a.osm or ROOT / 'data/osm_sources' / (S['source']['raw_sha256'] + '.xml'), origin)
    for f in feats:  # piers (deck height: mapped terrain under the polygon is water; keep DTM + 2.5 m deck prior)
        if f['tags'].get('man_made') == 'pier':
            pts = f['pts']
            if pts[0] == pts[-1] and len(pts) > 3:
                m, _ = poly_mask(pts, X, Y, c)
            else:
                m = np.zeros((n, n), bool)
                for p, q in zip(pts[:-1], pts[1:]):
                    m |= seg_dist(X, Y, p, q) <= float(f['tags'].get('width', 6)) / 2
            material[m] = 22
            objects.append({'id': 'osm_' + f['id'], 'class': 'pier', 'footprint_enu': [[round(x, 3), round(y, 3)] for x, y in pts],
                            'source': 'OSM man_made=pier', 'note': 'NAIP shows the deck; deck elevation not measured (DTM retained)'})
    for f in feats:
        if f['tags'].get('railway') == 'rail':
            m = np.zeros((n, n), bool)
            for p, q in zip(f['pts'][:-1], f['pts'][1:]):
                m |= seg_dist(X, Y, p, q) <= 2.0
            material[m & ~water] = 21
            objects.append({'id': 'osm_' + f['id'], 'class': 'rail_track', 'polyline_enu': [[round(x, 3), round(y, 3)] for x, y in f['pts']],
                            'tags': {k: v for k, v in f['tags'].items() if k in ('railway', 'usage', 'service', 'gauge')}})

    # buildings: roof triangles (local z) into the DSM
    for b in S['buildings']:
        rd = b.get('roof_detail') or {}
        fp = np.asarray(b['footprint'], float)
        m, box = poly_mask(fp, X, Y, c)
        if box is None or not m.any():
            continue
        base = float(np.median(dtm[m]))
        rz = np.full((n, n), np.nan, np.float32)
        if rd.get('vertices') and rd.get('triangles'):
            tri_heights(rd['vertices'], rd['triangles'], X, Y, rz)
        top = np.where(np.isfinite(rz), rz, b['height_m'])
        z = base + top
        dsm[m] = np.maximum(dsm[m], z[m])
        rm = str((b.get('facade_detail') or {}).get('roof_material') or '').lower()
        shape = rd.get('shape', 'flat')
        mid = 24 if any(k in rm for k in ('metal', 'steel', 'tin', 'corrug')) else 25 if shape == 'flat' else 26 if any(k in rm for k in ('shingle', 'tile', 'slate')) else 27
        material[m] = mid
        objects.append({'id': b['id'], 'class': 'building', 'footprint_enu': np.round(fp[:, :2], 3).tolist(), 'base_z_m': round(base, 3),
                        'height_m': b['height_m'], 'height_source': b.get('height_source'), 'roof_type': shape,
                        'roof_material': rm or None, 'material_id': mid, 'tags': b.get('tags', {})})

    # industrial_v1 objects (tanks, cranes, ...): cylinder/box parts; record envelope, burn tanks into DSM
    for o in (S.get('industrial_v1') or {}).get('objects', []):
        if o['cls'] in ('road_marking', 'street_light'):
            continue
        ox, oy = o['xy']; r = float(o.get('r') or max((p[7] for p in o['parts'] if p[0].startswith('cyl')), default=0))
        top = max(p[3] + p[9] for p in o['parts'])
        rec = {'id': o['id'], 'class': o['cls'], 'kind': o['kind'], 'center_enu': [ox, oy], 'yaw_deg': o['yaw'], 'top_height_m': round(top, 3),
               'source': 'Truth Tracks industrial_v1 (OSM ' + o.get('osm', '') + ')'}
        if o['kind'] == 'tank' and r > 0:
            m = np.hypot(X - ox, Y - oy) <= r
            base = float(np.median(dtm[m])) if m.any() else 0.0
            dsm[m] = np.maximum(dsm[m], base + top); material[m] = 23
            rec.update(radius_m=round(r, 3), base_z_m=round(base, 3), roof_type='cone' if any(p[0] == 'cone_roof' for p in o['parts']) else 'flat')
        objects.append(rec)

    # trees (Truth Tracks inferred instances): crown discs into DSM
    for g in (S.get('vegetation') or {}).get('instances', []) or []:
        p = g.get('position') or g.get('position_enu_m'); h = g.get('height_m')
        if p and h:
            m = np.hypot(X - p[0], Y - p[1]) <= max(1.5, .25 * h)
            dsm[m] = np.maximum(dsm[m], dtm[m] + h); material[m] = 28

    # water level at collect time (tide proxy, NAVD88) relative to origin
    utc = dt.datetime.fromisoformat(a.collect_utc.replace('Z', '+00:00')).timestamp()
    tide = S.get('coastal_tides') or {}
    smp = np.asarray(tide.get('samples') or [[0, 0]], float)
    tide_navd88 = float(np.interp(utc, smp[:, 0], smp[:, 1])) if len(smp) > 1 and smp[0, 0] <= utc <= smp[-1, 0] else None
    rel = origin['altitude_m']
    dsm[water] = np.maximum(dtm[water], (tide_navd88 if tide_navd88 is not None else 0.0) - rel)

    np.save(a.out / 'dsm.npy', dsm.astype(np.float32)); np.save(a.out / 'dtm.npy', dtm.astype(np.float32))
    np.save(a.out / 'material.npy', material); np.save(a.out / 'rgb.npy', rgb); np.save(a.out / 'water.npy', water)

    legend = {0: {'name': 'unclassified', 'source': 'outside surface_classes_v3 coverage'}}
    for i, nm in enumerate(TT_CLASSES):
        legend[i + 1] = {'name': nm, 'source': f'Truth Tracks ground_materials.surface_classes_v3 class {i} ({nm})'}
    for k, (nm, src) in EXTRA.items():
        legend[k] = {'name': nm, 'source': src}
    counts = np.bincount(material.ravel(), minlength=32)
    for k in legend:
        legend[k]['cells'] = int(counts[k])
    (a.out / 'material_legend.json').write_text(json.dumps({str(k): v for k, v in legend.items()}, indent=1))
    (a.out / 'objects.json').write_text(json.dumps({'frame': 'local ENU metres, same as scene.json', 'objects': objects,
                                                    'missing': ['ship-to-shore / gantry cranes (not mapped in OSM here)', 'container stacks (not mapped)',
                                                                'moored ships (not in any Truth Tracks source)']}, indent=1))
    ell = a.ellipsoid_offset
    scene = {
        'name': a.out.name, 'truth_tracks_scene': a.scene.relative_to(ROOT).as_posix() if a.scene.is_absolute() else str(a.scene),
        'origin': {'latitude': origin['latitude'], 'longitude': origin['longitude'],
                   'height_navd88_m': origin['altitude_m'], 'height_wgs84_ellipsoid_m': None if ell is None else round(origin['altitude_m'] + ell, 3),
                   'geoid_undulation_m': ell, 'geoid_model': 'GEOID18 via PROJ (NAD83(2011)+NAVD88 -> WGS84 3D); NAD83 vs WGS84 horizontal offset ~1-1.5 m ignored',
                   'note': 'All heights in the arrays are metres relative to origin height (z = H_navd88 - origin.height_navd88_m). '
                           'Ellipsoid height h = z + origin.height_wgs84_ellipsoid_m (plus earth-curvature drop, see frame).'},
        'grid': {'shape': [n, n], 'cell_m': c, 'extent_m': {'west': -a.half, 'east': a.half, 'south': -a.half, 'north': a.half},
                 'row0': 'north edge', 'col0': 'west edge', 'cell_centre': 'x = west + (col + 0.5) * cell, y = north - (row + 0.5) * cell'},
        'frame': {'axes': 'x = east, y = north, z = up (metres)',
                  'projection': 'Truth Tracks local frame: equirectangular from the origin using WGS84 meridional / prime-vertical radii '
                                '(not a true ECEF tangent plane). Horizontal error vs true ENU < 1 cm within 600 m. Heights do NOT include '
                                'the tangent-plane curvature drop (true ENU z = z - r^2/(2R), ~2.8 cm at 600 m).',
                  'unreal': 'UE +X = east, UE -Y = north, UE +Z = up, centimetres'},
        'arrays': {'dsm.npy': 'float32 top surface z (terrain, buildings with roof shapes, storage tanks, trees; water cells = tide level at collect)',
                   'dtm.npy': 'float32 bare-earth z (USGS 3DEP 1 m, as rendered by Truth Tracks incl. road grading / paved flattening; water cells = DEM over water, not bathymetry)',
                   'material.npy': 'uint16 ids, see material_legend.json', 'rgb.npy': 'uint8 HxWx3 sRGB NAIP orthoimage as used by Truth Tracks',
                   'water.npy': 'bool sea mask (OSM coastline)'},
        'water_level': {'tide_navd88_m_at_collect': tide_navd88, 'collect_utc': a.collect_utc, 'station': (tide.get('station') or {}).get('name'),
                        'truth_tracks_static_water_navd88_m': 0.0, 'note': tide.get('limitations')},
        'sources': {'elevation': (t.get('dem_source') or {}).get('provider'), 'elevation_spacing_m': t.get('native_dem_spacing_m'),
                    'imagery': [{'item': s['item_id'], 'acquired': s['acquisition_datetime'], 'gsd_m': s['native_gsd_m']} for s in t['imagery_source']['sources']],
                    'imagery_license': t['imagery_source'].get('license'), 'osm': S['source'], 'classes': 'Truth Tracks surface_classes_v3 (WorldCover 2021 + OSM + NAIP)',
                    'tides': 'NOAA harmonic predictions via Truth Tracks prepare_tides'},
        'limitations': ['No measured DSM: Truth Tracks uses 3DEP bare earth for CONUS; buildings/tanks are OSM footprints with inferred heights',
                        'Cranes, container stacks and moored ships are absent (not mapped); NAIP 2022 shows them in the imagery only',
                        'Imagery date 2022-05-11 vs SAR collect 2025-01-09: moving objects (ships, containers, rail cars) differ'],
    }
    (a.out / 'scene.json').write_text(json.dumps(scene, indent=1))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ext = [-a.half, a.half, -a.half, a.half]
    Image.fromarray(rgb).save(a.out / 'quicklook_rgb.png')
    fig, ax = plt.subplots(figsize=(11, 9)); cmap = plt.get_cmap('tab20', 32)
    im = ax.imshow(material, extent=ext, cmap=cmap, vmin=-.5, vmax=31.5, interpolation='nearest')
    used = [k for k in legend if legend[k]['cells']]
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cmap(k), label=f"{k} {legend[k]['name']}") for k in used], loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
    ax.set_title('material.npy'); ax.set_xlabel('east m'); ax.set_ylabel('north m'); fig.tight_layout(); fig.savefig(a.out / 'quicklook_material.png', dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 9)); im = ax.imshow(dsm, extent=ext, cmap='terrain', vmin=np.percentile(dsm, 1), vmax=np.percentile(dsm, 99.9))
    fig.colorbar(im, label='z m (rel. origin, NAVD88 %.2f m)' % rel); ax.set_title('dsm.npy'); fig.tight_layout(); fig.savefig(a.out / 'quicklook_dsm.png', dpi=110); plt.close(fig)
    print(json.dumps({'shape': [n, n], 'buildings': sum(o['class'] == 'building' for o in objects), 'objects': len(objects),
                      'water_frac': float(water.mean()), 'dsm_range': [float(dsm.min()), float(dsm.max())], 'tide_navd88': tide_navd88,
                      'materials': {legend[k]['name']: legend[k]['cells'] for k in used}}, indent=1))


if __name__ == '__main__':
    main()
