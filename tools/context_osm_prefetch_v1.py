"""MIT. Warm the OpenStreetMap download of tools/prepare_context_features_v2.py early (speculative step of
tools/scene_dag_v1.py).

    python tools/context_osm_prefetch_v1.py <scene.json> [prepare_context_features_v2 args: --radius R --cache-gib G ...]

The surrounding-buildings OSM extract depends only on the scene origin and the feature radius, while the step itself
runs late in the chain (after the distant terrain). This makes exactly the same tools/osm_tiled_overpass_v1.acquire call
(same origin, radius and request sequence, so the same cached Overpass URLs) as soon as the scene origin exists.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import osm_tiled_overpass_v1 as tiled  # noqa: E402
from download_cache import DownloadCache  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--radius', type=float, default=2000); p.add_argument('--cache-gib', type=float, default=2)
    a, _ = p.parse_known_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    cache = DownloadCache(ROOT / 'data/cache/http', int(a.cache_gib * 1024**3))
    try:
        raw, source, fitted = tiled.acquire(scene['origin']['latitude'], scene['origin']['longitude'], a.radius, cache)
    finally:
        cache.close()
    print(json.dumps({'elements': len(raw['elements']), 'requests': len(source['tile_requests']), 'fitted_radius_m': fitted}))


if __name__ == '__main__':
    main()
