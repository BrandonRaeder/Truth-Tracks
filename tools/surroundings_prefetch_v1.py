"""MIT. Warm the downloads of tools/prepare_surroundings_v2.py early and concurrently (speculative step of
tools/scene_dag_v1.py).

    python tools/surroundings_prefetch_v1.py <scene.json> [prepare_surroundings_v2 args: --radius R --cache-gib G ...]

prepare_surroundings_v2 requests its coastline (Overpass), distant DEM, horizon imagery and seam-collar imagery one after
another, between meshing steps. Each request depends only on the scene origin, the context radius and the core terrain
extent, so this makes the same requests (same functions and arguments, so the same keys in the bounded http cache) in
parallel as soon as the terrain exists. Swiss / Spanish regional profiles are left to the step itself.
"""
import argparse
import json
import math
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cache import DownloadCache  # noqa: E402
from grade_roads import render_terrain  # noqa: E402
from prepare_rasters import download  # noqa: E402
from location_imagery_v1 import context_download  # noqa: E402
from global_rasters import download_global, conus  # noqa: E402
import prepare_surroundings_v2 as ps  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--radius', type=float, default=10000); p.add_argument('--spacing', type=float, default=60)
    p.add_argument('--cache-gib', type=float, default=2)
    a, _ = p.parse_known_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    profile = scene.get('raster_profile', {})
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    glob = profile.get('id') == 'global_baseline'
    if profile.get('id') == 'swiss_open' or profile.get('regional_elevation', {}).get('id') == 'ign_mdt05_egm2008' or not (glob or conus(lat, lon)):
        print(json.dumps({'skipped': 'regional profile'})); return
    radius = a.radius
    dy = radius / 111000; dx = dy / math.cos(math.radians(lat)); bbox = [lon - dx, lat - dy, lon + dx, lat + dy]
    size = min(1025, math.ceil(2 * radius / a.spacing) + 1)
    bounds = ps.core_boundary(render_terrain(scene)).bounds
    collar_radius = max(abs(v) for v in bounds) + 260
    cy = collar_radius / 111000; cx = cy / math.cos(math.radians(lat))
    collar = [lon - cx, lat - cy, lon + cx, lat + cy]
    query = '[out:json][timeout:50];way["natural"="coastline"](' + ','.join(map(str, [bbox[1], bbox[0], bbox[3], bbox[2]])) + ');out geom;'
    budget = int(a.cache_gib * 1024**3)

    def raster(kind, box, n):
        cache = DownloadCache(ROOT / 'data/cache/http', budget)
        try:
            if kind == 'imagery':
                return context_download(scene, box, n, cache)
            return download_global(kind, box, n, cache, profile.get('imagery_year')) if glob else download(kind, box, n, cache)
        finally:
            cache.close()

    def coast():
        cache = DownloadCache(ROOT / 'data/cache/http', budget)
        try:
            return cache.fetch('https://overpass-api.de/api/interpreter?' + urllib.parse.urlencode({'data': query}), max_bytes=16 * 1024**2)
        finally:
            cache.close()
    jobs = {'coast': coast, 'dem': lambda: raster('dem', bbox, size), 'imagery': lambda: raster('imagery', bbox, 2048),
            'collar': lambda: raster('imagery', collar, 2048)}
    out = {}
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = {k: pool.submit(f) for k, f in jobs.items()}
        for k, f in futures.items():
            try:
                f.result(); out[k] = 'ok'
            except Exception as error:  # the step fetches it itself
                out[k] = repr(error)[:200]
    print(json.dumps(out))


if __name__ == '__main__':
    main()
