"""MIT. Compact settlement list for the demo "Random location" button (tools/demo_location_v1.py).

Input : GeoNames cities1000.txt (places with population >= 1000; CC BY 4.0, https://www.geonames.org/), downloaded by
        the operator from https://download.geonames.org/export/dump/cities1000.zip into a scratch directory.
Output: data/geo/geonames_cities1000_v1/settlements.json.gz  [[lat, lon, population, "name", "CC"], ...] + provenance.json

Usage: python -I tools/build_settlements_v1.py <cities1000.txt>
"""
import datetime
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'geo', 'geonames_cities1000_v1')


def main():
    src = sys.argv[1]; rows = []
    with open(src, encoding='utf-8') as fh:
        for line in fh:
            f = line.rstrip('\n').split('\t')
            if len(f) < 15 or f[6] != 'P':
                continue
            lat, lon, pop = float(f[4]), float(f[5]), int(f[14] or 0)
            if abs(lat) <= 85:
                rows.append([round(lat, 5), round(lon, 5), pop, f[2], f[8]])
    os.makedirs(OUT, exist_ok=True)
    data = json.dumps(rows, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    with gzip.open(os.path.join(OUT, 'settlements.json.gz'), 'wb') as fh:
        fh.write(data)
    with open(os.path.join(OUT, 'provenance.json'), 'w', encoding='utf-8') as fh:
        json.dump({'source': 'GeoNames cities1000 (populated places, population >= 1000)', 'url': 'https://download.geonames.org/export/dump/cities1000.zip',
                   'license': 'CC BY 4.0', 'attribution': 'GeoNames (www.geonames.org)', 'input_sha256': hashlib.sha256(open(src, 'rb').read()).hexdigest(),
                   'rows': len(rows), 'built_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   'fields': ['latitude', 'longitude', 'population', 'ascii_name', 'iso_a2']}, fh, indent=1)
    print(len(rows), 'settlements')


if __name__ == '__main__':
    main()
