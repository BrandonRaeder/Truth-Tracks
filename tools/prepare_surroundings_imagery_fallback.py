"""Run tools/prepare_surroundings.py with a recorded Sentinel-2 fallback for the
CONTEXT imagery only (used when the US NAIP context services are unavailable).

prepare_surroundings.py and context_imagery.py are reused unchanged: this
wrapper only substitutes the imagery downloader seen by prepare_surroundings.
The NAIP path is still tried first; on failure the cloud-screened global
Sentinel-2 L2A baseline (tools/global_rasters.download_global, the source used
for non-US scenes) is used and the substitution is recorded in the metadata.

  python tools/prepare_surroundings_imagery_fallback.py --scene S --output-scene S --radius 10000
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_surroundings  # noqa: E402
from context_imagery import download as original_download  # noqa: E402
from global_rasters import download_global  # noqa: E402
from seasonal_sentinel import download_global_seasonal  # noqa: E402

SEASON = {'months': None, 'prefer_sentinel': False}


def download_with_fallback(scene, bbox, size, cache):
    year = dt.datetime.now(dt.timezone.utc).year - 1
    if SEASON['prefer_sentinel']:
        path, meta = download_global_seasonal('imagery', bbox, size, cache, year, SEASON['months'])
        return path, {**meta, 'source_selection_warning': {
            'selection': 'season-windowed Sentinel-2 L2A requested explicitly for the context ring',
            'limitation': '10 m context imagery; core imagery unchanged.'}}
    try:
        return original_download(scene, bbox, size, cache)
    except Exception as error:  # NAIP/USGS service outage
        path, meta = download_global_seasonal('imagery', bbox, size, cache, year, SEASON['months'])
        return path, {**meta, 'source_selection_warning': {
            'attempted_provider': 'USDA NAIP via Planetary Computer, then USGS NAIP ImageServer',
            'failure_type': type(error).__name__, 'failure': str(error)[:160],
            'fallback': 'Copernicus Sentinel-2 L2A global baseline (context ring only; core imagery unchanged)',
            'limitation': '10 m context imagery; colour/date continuity with the 0.3 m NAIP core is not guaranteed.'}}


prepare_surroundings.download_context_imagery = download_with_fallback

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--output-scene', type=Path, required=True)
    p.add_argument('--radius', type=float, default=10000)
    p.add_argument('--spacing', type=float, default=60)
    p.add_argument('--cache-gib', type=float, default=2)
    p.add_argument('--season-months', type=int, nargs='*', help='acquisition months for the Sentinel-2 composite')
    p.add_argument('--season-from-core', type=int, default=None, metavar='HALF_WIDTH',
                   help='use the core imagery acquisition month +- HALF_WIDTH months')
    p.add_argument('--prefer-sentinel', action='store_true', help='skip NAIP; use (seasonal) Sentinel-2 for the ring')
    a = p.parse_args()
    months = a.season_months
    if a.season_from_core is not None and not months:
        import json
        from seasonal_sentinel import month_window
        src = json.loads(a.scene.read_text(encoding='utf-8'))['terrain'].get('imagery_source', {})
        dates = [s_.get('acquisition_datetime') for s_ in src.get('sources', [])] + [src.get('acquisition_datetime')]
        dates = [d for d in dates if d]
        if dates:
            months = month_window(int(dates[0][5:7]), a.season_from_core)
    SEASON.update(months=months, prefer_sentinel=a.prefer_sentinel)
    print('context imagery season window:', months)
    prepare_surroundings.prepare(a.scene, a.output_scene, a.radius, a.spacing, a.cache_gib)
