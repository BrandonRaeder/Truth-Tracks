"""EGM2008 geoid undulation N at one point (bilinear, PROJ CDN grid, bounded range reads); prints JSON.

Used by the demo-only Google 3D Tiles comparison layer (TruthGoogleTiles.cpp): scene heights are EGM2008 orthometric,
Google tiles are WGS84 ellipsoidal, so the Cesium georeference origin height is H + N.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geoid_alignment  # noqa: E402
from download_cache import DownloadCache  # noqa: E402
from raster_budget import RasterBudget  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--latitude', type=float, required=True)
    p.add_argument('--longitude', type=float, required=True)
    a = p.parse_args()
    d = .05  # small bbox; 3x3 lattice, centre sample is the point
    bbox = (a.longitude - d, a.latitude - d, a.longitude + d, a.latitude + d)
    budget = RasterBudget(DownloadCache(ROOT / 'data/cache/http', 4 * 1024**3), maximum=8 * 1024**2, per_asset=8 * 1024**2, max_assets=1)
    grid, ref = geoid_alignment.sample_grid('egm2008', bbox, (3, 3), budget)
    print(json.dumps({'latitude': a.latitude, 'longitude': a.longitude, 'geoid_undulation_m': float(grid[1, 1]),
                      'model': 'EGM2008', 'source': ref['source']}))


if __name__ == '__main__':
    main()
