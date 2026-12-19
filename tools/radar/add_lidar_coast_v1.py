"""MIT. Copy a prepared scene and give it a resolved coast from a 3DEP lidar water mask (for places whose OSM extract has no
coastline), so Truth Tracks' own generate_water_surfaces.py can mesh the sea. Writes a NEW scene file; the source is untouched.

    radar/venv/Scripts/python.exe -I tools/radar/add_lidar_coast_v1.py data/scenes/radar_portla_v2_classes_v3.json \
        data/scenes/radar_portla_v2w_classes_v3.json --laz-dir $TT_WORK_ROOT/Saved/Runs/radar/lidar/CA_LosAngeles_B23
then: .venv/Scripts/python.exe tools/generate_water_surfaces.py data/scenes/radar_portla_v2w_classes_v3.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import laspy
import numpy as np
from pyproj import Transformer
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene_pack_v1 import sample  # noqa: E402
from export_scene_pack_v2 import local_from_lonlat  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('src', type=Path); ap.add_argument('dst', type=Path); ap.add_argument('--laz-dir', type=Path, required=True)
ap.add_argument('--cell', type=float, default=2.0); a = ap.parse_args()
S = json.loads(a.src.read_text(encoding='utf-8')); t = S['terrain']; o = S['origin']; lat0, lon0 = o['latitude'], o['longitude']
W, E, Sm, N = t['west_m'], t['east_m'], t['south_m'], t['north_m']; c = a.cell
nx, ny = int(np.ceil((E - W) / c)), int(np.ceil((N - Sm) / c))
cnt = np.zeros(nx * ny, np.int32); wat = np.zeros(nx * ny, bool); covered = np.zeros(nx * ny, bool)
to_ll = Transformer.from_crs('EPSG:6340', 'EPSG:4326', always_xy=True)
for f in sorted(glob.glob(str(a.laz_dir / '*.laz'))):
    with laspy.open(f) as r:
        for ch in r.chunk_iterator(5_000_000):
            cl = np.asarray(ch.classification); k = ~np.isin(cl, (7, 18))
            lon, lat = to_ll.transform(np.asarray(ch.x)[k], np.asarray(ch.y)[k]); x, y = local_from_lonlat(lon, lat, lat0, lon0)
            col = np.floor((x - W) / c).astype(np.int64); row = np.floor((N - y) / c).astype(np.int64)
            ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny); idx = row[ok] * nx + col[ok]
            np.add.at(cnt, idx, 1); wat[idx[cl[k][ok] == 9]] = True
        # tile footprint (lidar coverage), in local cells
        h = r.header; xs = np.linspace(h.mins[0], h.maxs[0], 60); ys = np.linspace(h.mins[1], h.maxs[1], 60)
        gx, gy = np.meshgrid(xs, ys); lon, lat = to_ll.transform(gx.ravel(), gy.ravel()); x, y = local_from_lonlat(lon, lat, lat0, lon0)
        c0, c1 = np.clip(np.floor((np.array([x.min(), x.max()]) - W) / c).astype(int), 0, nx); r0, r1 = np.clip(np.floor((N - np.array([y.max(), y.min()])) / c).astype(int), 0, ny)
        cov = covered.reshape(ny, nx); cov[r0:r1 + 1, c0:c1 + 1] = True
cnt = cnt.reshape(ny, nx); wat = wat.reshape(ny, nx); covered = covered.reshape(ny, nx)
xs = W + (np.arange(nx) + .5) * c; ys = N - (np.arange(ny) + .5) * c; X, Y = np.meshgrid(xs, ys)
H = np.asarray(t['heights_m'], np.float32).reshape(t['height'], t['width']) + t['origin_source_elevation_m']
dem = sample(H, t, X.ravel(), Y.ravel(), nodes=True).reshape(ny, nx)
sea = ((cnt == 0) | wat) & (dem < 1.5)
sea = np.where(covered, sea, dem < 0.5)  # outside lidar tiles: 3DEP surface below +0.5 m NAVD88
sea = ndimage.binary_closing(ndimage.binary_opening(sea, iterations=1), iterations=3)
lab, nl = ndimage.label(sea); sizes = ndimage.sum(sea, lab, range(1, nl + 1)) * c * c
sea = np.isin(lab, 1 + np.nonzero(sizes > 5000)[0])
holes = ndimage.binary_fill_holes(sea) & ~sea; lab, nl = ndimage.label(holes)
for i, sl in enumerate(ndimage.find_objects(lab), 1):  # moored vessels (lidar returns) inside the sea
    m = lab[sl] == i
    if m.sum() * c * c < 40000 and np.median(dem[sl][m]) < 1.5:
        sea[sl][m] = True
tr = Affine(c, 0, W, 0, -c, N)
polys = [shape(g).buffer(0) for g, v in features.shapes(sea.astype(np.uint8), mask=sea, transform=tr) if v == 1]
water = unary_union(polys).simplify(1.0, preserve_topology=True)
geoms = list(water.geoms) if water.geom_type == 'MultiPolygon' else [water]
regions = [{'exterior': [[round(x, 3), round(y, 3), 0] for x, y in g.exterior.coords],
            'holes': [[[round(x, 3), round(y, 3), 0] for x, y in h.coords] for h in g.interiors]} for g in geoms if g.area > 5000]
S['name'] = a.dst.stem
S['coast'] = {'status': 'resolved', 'diagnostic': None, 'source': '3DEP lidar water mask (CA_LosAngeles_B23: no returns / class 9 over low ground); no OSM coastline in extract',
              'land_polygons': [], 'water_polygons': [r['exterior'] for r in regions], 'water_regions': regions,
              'water_surface_local_m': round(0.0 - o['altitude_m'], 4)}
S.pop('coastal_surface', None)
a.dst.write_text(json.dumps(S), encoding='utf-8')
print(json.dumps({'dst': str(a.dst), 'regions': len(regions), 'sea_area_m2': round(float(water.area)), 'water_surface_local_m': S['coast']['water_surface_local_m']}))
