"""MIT. Build the compact Natural Earth admin-0 country polygons used by tools/country_lookup_v1.py.

Input : ne_10m_admin_0_countries.geojson (Natural Earth, public domain) downloaded by the operator into a
        scratch directory, e.g. from
        https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson
Output: data/geo/natural_earth_admin0_v1/countries.geojson.gz  (attributes ISO_A2/ISO_A3/ADM0_A3/NAME/CONTINENT/
        SUBREGION/REGION_UN only; topology-preserving simplification) and provenance.json.

ISO codes: Natural Earth's ISO_A2 is '-99' for France, Norway, Kosovo, ... ISO_A2_EH ("each half") fixes most of
them; remaining '-99' units (sovereign base areas, Guantanamo, N. Cyprus, Somaliland, ...) take the code of their
sovereign state (SOVEREIGNT -> that state's own feature) or a small ADM0_A3 table of de-facto/UN codes. Units that
still have no code (unclaimed Bir Tawil, disputed reefs) are dropped so lookups fall to the nearest country.

Usage: python -I tools/build_country_polygons_v1.py <ne_10m_admin_0_countries.geojson> [--source-url URL]
"""
import argparse
import datetime
import gzip
import hashlib
import json
import os
import sys

from shapely.geometry import mapping, shape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'geo', 'natural_earth_admin0_v1')
TOLERANCE = .005
DECIMALS = 4
# ADM0_A3 units whose sovereign lookup does not give a usable ISO code.
_ADM0_FIX = {'SOL': 'SO', 'CYN': 'CY', 'CNM': 'CY', 'KAS': 'IN', 'SPI': 'AR', 'BJN': 'CO', 'SER': 'CO',
             'FRA': 'FR', 'NOR': 'NO', 'KOS': 'XK'}
_A3_FIX = {'SO': 'SOM', 'CY': 'CYP', 'IN': 'IND', 'AR': 'ARG', 'CO': 'COL', 'FR': 'FRA', 'NO': 'NOR', 'XK': 'XKX'}


def _code(value):
    value = str(value or '').strip()
    return None if value in ('', '-99', '-1') else value


def _round(coords):
    if isinstance(coords[0], (int, float)):
        return [round(coords[0], DECIMALS), round(coords[1], DECIMALS)]
    return [_round(c) for c in coords]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('geojson')
    ap.add_argument('--source-url', default='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/'
                                            'master/geojson/ne_10m_admin_0_countries.geojson')
    ap.add_argument('--version', default='Natural Earth 10m admin-0 countries, natural-earth-vector master (VERSION 5.2.0-pre, commit ca96624)')
    args = ap.parse_args()
    raw = open(args.geojson, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    features = json.loads(raw.decode('utf-8'))['features']
    sovereign = {}
    for f in features:
        p = f['properties']
        if p.get('ADMIN') == p.get('SOVEREIGNT') and _code(p.get('ISO_A2_EH')):
            sovereign[p['SOVEREIGNT']] = (_code(p['ISO_A2_EH']), _code(p.get('ISO_A3_EH')) or _code(p.get('ISO_A3')))
    out, dropped, fixed = [], [], []
    for f in features:
        p = f['properties']
        a2 = _code(p.get('ISO_A2_EH')) or _code(p.get('ISO_A2'))
        a3 = _code(p.get('ISO_A3_EH')) or _code(p.get('ISO_A3'))
        if not a2 or p.get('ADM0_A3') in _ADM0_FIX:
            a2 = _ADM0_FIX.get(p.get('ADM0_A3')) or a2
            if not a2 and p.get('SOVEREIGNT') in sovereign:
                a2, a3 = sovereign[p['SOVEREIGNT']]
            a3 = a3 or _A3_FIX.get(a2)
            if a2:
                fixed.append('%s->%s' % (p.get('ADM0_A3'), a2))
        if not a2:
            dropped.append('%s (%s)' % (p.get('ADM0_A3'), p.get('NAME')))
            continue
        geom = shape(f['geometry']).simplify(TOLERANCE, preserve_topology=True)
        if geom.is_empty:
            geom = shape(f['geometry'])
        g = mapping(geom)
        out.append({'type': 'Feature', 'properties': {
            'ISO_A2': a2, 'ISO_A3': a3, 'ADM0_A3': p.get('ADM0_A3'), 'NAME': p.get('NAME'),
            'CONTINENT': p.get('CONTINENT'), 'SUBREGION': p.get('SUBREGION'), 'REGION_UN': p.get('REGION_UN')},
            'geometry': {'type': g['type'], 'coordinates': _round(g['coordinates'])}})
    os.makedirs(OUT, exist_ok=True)
    body = json.dumps({'type': 'FeatureCollection', 'features': out}, separators=(',', ':')).encode('utf-8')
    path = os.path.join(OUT, 'countries.geojson.gz')
    with open(path + '.tmp', 'wb') as fh:
        fh.write(gzip.compress(body, 9, mtime=0))
    os.replace(path + '.tmp', path)
    prov = {
        'dataset': 'natural_earth_admin0_v1',
        'source_url': args.source_url,
        'source_version': args.version,
        'source_sha256': sha,
        'source_bytes': len(raw),
        'licence': 'public domain (Natural Earth terms of use, https://www.naturalearthdata.com/about/terms-of-use/)',
        'derived_by': 'tools/build_country_polygons_v1.py',
        'derived_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'simplification': {'method': 'shapely simplify(preserve_topology=True), per feature',
                           'tolerance_deg': TOLERANCE, 'coordinate_decimals': DECIMALS},
        'attributes': {'ISO_A2': 'ISO_A2_EH, -99 fixed via sovereign state or ADM0_A3 table',
                       'ISO_A3': 'ISO_A3_EH', 'ADM0_A3': 'ADM0_A3', 'NAME': 'NAME', 'CONTINENT': 'CONTINENT',
                       'SUBREGION': 'SUBREGION', 'REGION_UN': 'REGION_UN'},
        'features': len(out), 'codes_fixed': fixed, 'dropped_without_code': dropped,
        'output_sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(),
    }
    with open(os.path.join(OUT, 'provenance.json'), 'w', encoding='utf-8') as fh:
        json.dump(prov, fh, indent=1)
    print('features %d, fixed %s, dropped %s, %s %.2f MB' % (len(out), fixed, dropped, path,
                                                           os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    sys.exit(main())
