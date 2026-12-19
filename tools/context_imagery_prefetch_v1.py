"""MIT. Warm-up of the distant-ring (horizon) imagery that prepare_surroundings_v2 will request, run by the build graph
right after location_imagery_v1 (tools/scene_dag_v1.SPECULATE 'context_imagery').

    python tools/context_imagery_prefetch_v1.py <scene copy> --radius M [--cache-gib G]

Same call as the surroundings step (location_imagery_v1.context_download over the same bbox: origin +- radius, 2048 px),
only for scenes whose imagery location_imagery_v1 replaced (the global Sentinel-2 season mosaics); the step then finds
the source blocks cached. When the mosaic cannot cover the ring from the ranked dates (a persistently cloudy target
season: 'pixels unsupported ... no fabricated fill'), the surroundings step would raise the same error ~10 minutes later
with the same inputs; exit code 3 lets the graph fail the attempt now, so the demo moves on to its smaller ring.
Network or other errors: exit 1 (a warm-up only; the real step decides).
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
INEVITABLE = 3


def scl_bound(record, bbox, cache, max_dates=24):
    """Pixels sentinel_season_v2.mosaic can never cover, from the scene classification (SCL, 20 m, one band) alone: the
    mosaic covers a pixel only from a date where it is clear by its own clear mask (clear labels outside the 20 m hazard
    margin), ambiguous (last-resort fallback) or unexpected snow (fallback), so the union of those labels over its ranked dates bounds its coverage from above. Any pixel outside it
    means the mosaic raises (no fabricated fill) - known here without its 10 m three-band reads. 0: cannot tell."""
    import numpy as np
    import global_rasters as gr
    import sentinel_season_v2 as s2
    from location_imagery_v1 import ranked_from_record
    width, height, _ = gr.grid_dimensions(bbox, 2048, 10)  # location_imagery_v1.sentinel_crop's grid
    spacing = gr.grid_dimensions(bbox, max(width, height), 10)[2]  # as in the mosaic
    snow_ok = record['season']['policy']['snow_expected']
    dates = ranked_from_record(record, cache)[:max_dates]
    for _, g, _ in dates:
        s2.prefetch_group(g, bbox, width, height)  # SCL only, concurrently
    possible = np.zeros((height, width), bool)
    for _, g, _ in dates:
        labels, _ = s2.read_scl(g, bbox, width, height)
        # the mosaic's own tests: clear (its hazard-dilated clear mask), then the ambiguous / unexpected-snow fallbacks
        possible |= s2.clear_mask(labels, min(spacing), snow_ok) | np.isin(labels, s2.AMBIGUOUS)
        if not snow_ok:
            possible |= labels == s2.SNOW
        if possible.all():
            return 0
    return int((~possible).sum())


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument('scene', type=Path); a.add_argument('--radius', type=float, default=10000); a.add_argument('--spacing')
    a.add_argument('--cache-gib', type=float, default=2)
    args, _ = a.parse_known_args()
    scene = json.loads(args.scene.read_text(encoding='utf-8'))
    record = scene.get('location_imagery_v1') or {}
    if record.get('status') != 'replaced' or not 2000 <= args.radius <= 20000:
        print(json.dumps({'context_imagery': 'not applicable'})); return
    from download_cache import DownloadCache
    from location_imagery_v1 import context_download
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    dy = args.radius / 111000; dx = dy / math.cos(math.radians(lat))  # prepare_surroundings_v2's horizon bbox
    cache = DownloadCache(ROOT / 'data/cache/http', int(args.cache_gib * 1024**3))
    bbox = [lon - dx, lat - dy, lon + dx, lat + dy]
    try:
        if not record.get('core_provider_id'):  # the Sentinel mosaic path of context_download
            hole = scl_bound(record, bbox, cache)
            if hole:
                print(json.dumps({'context_imagery': 'inevitable failure', 'error': '%d pixels have no clear, ambiguous or snow '
                                  'observation in any ranked date (scene classification); the mosaic cannot cover them' % hole}), flush=True)
                sys.exit(INEVITABLE)
        context_download(scene, bbox, 2048, cache)
    except ValueError as error:
        if 'unsupported after' in str(error) and 'no fabricated fill' in str(error):
            print(json.dumps({'context_imagery': 'inevitable failure', 'error': str(error)}), flush=True)
            sys.exit(INEVITABLE)
        raise
    finally:
        cache.close()
    print(json.dumps({'context_imagery': 'warmed', 'radius_m': args.radius}))


if __name__ == '__main__':
    main()
