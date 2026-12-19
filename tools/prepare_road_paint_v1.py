"""MIT. Country road-paint convention for parent scenes without lanes_v1 markings.

Adds the root scene key `road_paint_v1` = {version, region_code, country_source, driving_side, centre_colour,
edge_colour, centre_linear_rgb, source}, computed from scene['origin'] latitude/longitude through
tools/lane_model_v1.conventions (country from Natural Earth admin-0 polygons, tools/country_lookup_v1.py).
TruthRoads.cpp uses it to colour the legacy "markings" (centre-line) section, which used to be yellow worldwide.
Only this key is changed; the file is rewritten atomically (.tmp + os.replace) because scene files may be
hard-linked into run snapshots (replace breaks the link instead of editing the snapshot).

Usage: python tools/prepare_road_paint_v1.py <scene.json> [scene.json ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lane_model_v1 import conventions  # noqa: E402

# Linear-RGB paint albedo, matching TruthRoads.cpp (markings_white and the legacy yellow).
LINEAR_RGB = {'white': [.6, .6, .58], 'yellow': [.65, .48, .06]}


def road_paint(scene):
    origin = scene['origin']
    conv = conventions(float(origin['latitude']), float(origin['longitude']))
    centre = conv['centre_colour'] if conv['centre_colour'] in LINEAR_RGB else 'white'
    return {'version': 1, 'region_code': conv['region_code'], 'country_source': conv['country_source'],
            'driving_side': conv['driving_side'], 'centre_colour': centre, 'edge_colour': conv['edge_colour'],
            'centre_linear_rgb': LINEAR_RGB[centre],
            'source': 'tools/lane_model_v1.conventions + Natural Earth admin-0'}


def main(paths):
    if not paths:
        print(__doc__)
        return 2
    for path in paths:
        with open(path, 'r', encoding='utf-8') as fh:
            scene = json.load(fh)
        paint = road_paint(scene)
        scene['road_paint_v1'] = paint
        tmp = path + '.road_paint.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(scene, separators=(',', ':')))
        os.replace(tmp, path)
        print('%s: %s %s centre=%s edge=%s (%s)' % (os.path.basename(path), paint['region_code'],
              paint['driving_side'], paint['centre_colour'], paint['edge_colour'], paint['country_source']))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
