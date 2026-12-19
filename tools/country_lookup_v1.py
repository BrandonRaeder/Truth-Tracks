"""MIT. Country of a WGS84 point from Natural Earth admin-0 polygons (public domain), offline.

API:
  country_info(lat, lon) -> {'iso_a2': 'VN', 'iso_a3': 'VNM', 'name': 'Vietnam', 'continent': 'Asia',
                             'subregion': 'South-Eastern Asia', 'region_un': 'Asia',
                             'method': 'polygon' | 'nearest', 'distance_km': 0.0}
                            or None when no country polygon lies within 60 km (open ocean).
  country_code(lat, lon) -> 'VN' or None.
Points inside a polygon use method 'polygon'; offshore points (coastal scenes, small islands lost to the 0.005 deg
simplification) fall back to the nearest country part within NEAREST_KM, measured great-circle to the nearest
polygon point. Data: data/geo/natural_earth_admin0_v1/countries.geojson.gz built by tools/build_country_polygons_v1.py
(see provenance.json). The polygons are loaded lazily once per process and indexed with a shapely STRtree.
Natural Earth shows de-facto boundaries; results are a documented prior, not a legal statement of sovereignty.

CLI: python tools/country_lookup_v1.py [lat lon ...]   (no args: prints the verification table)
"""
import gzip
import json
import math
import os
import sys

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'data', 'geo', 'natural_earth_admin0_v1', 'countries.geojson.gz')
NEAREST_KM = 60.0
_CACHE = {}


def _load():
    if 'tree' in _CACHE:
        return _CACHE
    import shapely
    from shapely.strtree import STRtree
    with gzip.open(DATA, 'rb') as fh:
        features = json.loads(fh.read().decode('utf-8'))['features']
    parts, owners, infos = [], [], []
    for f in features:
        p = f['properties']
        infos.append({'iso_a2': p['ISO_A2'], 'iso_a3': p.get('ISO_A3'), 'name': p.get('NAME'),
                      'continent': p.get('CONTINENT'), 'subregion': p.get('SUBREGION'),
                      'region_un': p.get('REGION_UN')})
        g = f['geometry']
        polys = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
        for rings in polys:
            parts.append(shapely.Polygon(rings[0], rings[1:]))
            owners.append(len(infos) - 1)
    shapely.prepare(parts)
    _CACHE.update(shapely=shapely, parts=parts, owners=owners, infos=infos, tree=STRtree(parts))
    return _CACHE


def _haversine_km(lat0, lon0, lat1, lon1):
    p0, p1 = math.radians(lat0), math.radians(lat1)
    a = math.sin((p1 - p0) / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(math.radians(lon1 - lon0) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def country_info(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90) or not math.isfinite(lon):
        return None
    lon = (lon + 180.0) % 360.0 - 180.0
    c = _load()
    shapely, tree, parts = c['shapely'], c['tree'], c['parts']
    point = shapely.Point(lon, lat)
    hits = tree.query(point, predicate='intersects')
    if len(hits):
        owner = c['owners'][int(min(hits))]
        return dict(c['infos'][owner], method='polygon', distance_km=0.0)
    best = _nearest(lat, lon, c)
    if best is None and abs(lon) > 179.0:
        best = _nearest(lat, lon - math.copysign(360.0, lon), c)   # coasts across the antimeridian
    if best is None:
        return None
    return dict(c['infos'][best[1]], method='nearest', distance_km=round(best[0], 3))


def _nearest(lat, lon, c):
    """(km, owner) of the nearest polygon part within NEAREST_KM, or None."""
    shapely, parts = c['shapely'], c['parts']
    point = shapely.Point(lon, lat)
    dlat = NEAREST_KM / 110.574
    dlon = min(180.0, NEAREST_KM / (111.320 * max(math.cos(math.radians(lat)), 1e-3)))
    best = None
    for i in c['tree'].query(shapely.box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)):
        line = shapely.shortest_line(parts[int(i)], point)
        x, y = line.coords[0]
        km = _haversine_km(lat, lon, y, x)
        if km <= NEAREST_KM and (best is None or km < best[0]):
            best = (km, c['owners'][int(i)])
    return best


def country_code(lat, lon):
    info = country_info(lat, lon)
    return info['iso_a2'] if info else None


CHECKS = [('Siena', 43.3186, 11.3316, 'IT'), ('Osaka', 34.69, 135.50, 'JP'), ('Nizwa', 22.93, 57.53, 'OM'),
          ('Ninh Binh', 20.25, 105.97, 'VN'), ('Namche Bazaar', 27.805, 86.71, 'NP'),
          ('Yellowknife', 62.45, -114.37, 'CA'), ('Alice Springs', -23.70, 133.88, 'AU'),
          ('Denver', 39.7392, -104.9903, 'US'), ('Seattle Alki', 47.58, -122.41, 'US'),
          ('Nairobi', -1.2864, 36.8172, 'KE'), ('La Digue', -4.36, 55.84, 'SC'),
          ('Longyearbyen', 78.22, 15.65, 'NO'), ('Banaue', 16.92, 121.06, 'PH'),
          ('Corcovado', -22.95, -43.21, 'BR'), ('Teide', 28.27, -16.64, 'ES'),
          ('Sossusvlei', -24.73, 15.29, 'NA'), ('Aletsch', 46.45, 8.05, 'CH'), ('Open Pacific', 0.0, -150.0, None)]


def _verify():
    import time
    t0 = time.perf_counter()
    _load()
    load = time.perf_counter() - t0
    rows, ok = [], True
    t0 = time.perf_counter()
    for name, lat, lon, want in CHECKS:
        info = country_info(lat, lon)
        got = info['iso_a2'] if info else None
        good = got == want or (want == 'NO' and got == 'SJ')
        ok &= good
        rows.append('%-14s %9.4f %10.4f  %-4s %-4s %-8s %7s  %s' % (
            name, lat, lon, want, got, info['method'] if info else '-',
            '%.1f' % info['distance_km'] if info else '-', 'ok' if good else 'MISMATCH'))
    per = (time.perf_counter() - t0) / len(CHECKS)
    print('place               lat        lon  want got  method    dist_km')
    print('\n'.join(rows))
    print('load %.3f s, %.3f ms/lookup, %s' % (load, per * 1e3, 'ALL OK' if ok else 'FAILURES'))
    return 0 if ok else 1


if __name__ == '__main__':
    if len(sys.argv) > 2:
        for i in range(1, len(sys.argv) - 1, 2):
            print(sys.argv[i], sys.argv[i + 1], json.dumps(country_info(float(sys.argv[i]), float(sys.argv[i + 1]))))
    else:
        sys.exit(_verify())
