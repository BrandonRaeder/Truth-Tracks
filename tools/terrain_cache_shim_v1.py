"""MIT. Run a scene tool with a memoised rendered-terrain sampler (performance only, identical results).

    python tools/terrain_cache_shim_v1.py tools/<tool>.py <args ...>

tools/prepare_inland_water_v2.triangle_heights (also used by inland water v3/v4 bank shaping, called once per terrain
quad) converts the whole terrain.heights_m JSON list to an array on every call. On fine regional DTM grids (~1000^2
samples, tools/location_elevation_v1.py) that is O(quads x samples) and takes hours. The hash-locked generators are not
edited: this shim replaces the function in-process by one that caches the reshaped float64 array per heights list
(same formula, same float64 arithmetic -> byte-identical outputs) and then runs the tool unchanged.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_inland_water_v2 as iw2  # noqa: E402

_cache = {}
_original = iw2.triangle_heights


def triangle_heights(t, xy):
    key = id(t['heights_m'])
    hit = _cache.get(key)
    if hit is None or hit[0] is not t['heights_m']:
        hit = (t['heights_m'], np.asarray(t['heights_m'], float).reshape(t['height'], t['width'])); _cache.clear(); _cache[key] = hit
    z = hit[1]
    x = np.clip((xy[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']) * (t['width'] - 1), 0, t['width'] - 1)
    y = np.clip((t['north_m'] - xy[:, 1]) / (t['north_m'] - t['south_m']) * (t['height'] - 1), 0, t['height'] - 1)
    ix = np.minimum(x.astype(int), t['width'] - 2); iy = np.minimum(y.astype(int), t['height'] - 2); u = x - ix; v = y - iy
    a, b, c, d = z[iy, ix], z[iy, ix + 1], z[iy + 1, ix], z[iy + 1, ix + 1]
    first = u + v <= 1
    return np.where(first, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d))


iw2.triangle_heights = triangle_heights

if __name__ == '__main__':
    tool = sys.argv[1]; sys.argv = sys.argv[1:]
    runpy.run_path(tool, run_name='__main__')
