"""MIT. Surrounding buildings / trees / feature collar for NEW location preparations (wrapper v2).

tools/prepare_context_features.py, context_features.py and context_imagery.py are hash-locked (their sha256 are
recorded in every context-features file and asserted by validate_context_features.py) and are reused UNCHANGED, as
tools/prepare_surroundings_imagery_fallback.py does: this wrapper only substitutes two callables seen by them:
  * acquire -> tools/osm_tiled_overpass_v1.acquire: tiled/paged Overpass (dense megacities exceeded the single
    3 km query's 32 MiB / 45 s; the map-API fallback was capped at 2 km), with the feature radius fitted to the
    display budget instead of failing (recorded: requested vs fitted radius);
  * download_context_imagery -> tools/location_imagery_v1.context_download: the feature collar uses the same open
    provider / season-aware Sentinel-2 BOA dates as the core and the context ring.
The OSM source record (features JSON source.osm) carries the acquisition module + sha; the scene's
surroundings.features gains `acquisition_v2` (wrapper sha, requested / fitted radius).

  python tools/prepare_context_features_v2.py --scene S --output-scene S --radius 3000 [--tree-spacing 12] [...]
"""
import argparse
import hashlib
import math
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_context_features as pcf  # noqa: E402
import location_imagery_v1 as li  # noqa: E402
import osm_tiled_overpass_v1 as tiled  # noqa: E402
import context_budget_v1  # noqa: E402
from download_cache import DownloadCache  # noqa: E402
import numpy as np  # noqa: E402


class FoundationSampler(pcf.SurfaceSampler):
    """Display surface for fitting surrounding buildings to fine ground (tools/terrain_collar_v2.py).

    The hash-locked builder (context_features._structure) inserts a wall point at every ground-triangle crossing of every
    footprint edge and puts each wall bottom on the ground there. On the overview grid that was ~1 extra point per edge;
    on the fine collar (3.75 m facets) it multiplied the wall vertices, blew the display budget and shrank the building
    ring (Seattle: 2000 m -> 1200 m, 10387 -> 2783 buildings). Here the walls keep only their mapped corners, and each
    corner bottom is the lowest ground along its two adjacent edges (measured at the same triangle crossings), so the
    straight wall bottom is never above the ground (no gap), the uphill part is simply buried, and the building base (the
    lowest ground under its walls) is exactly what the dense fit gave."""

    def __init__(self, scene):
        super().__init__(scene); self.corner_low = {}

    @staticmethod
    def _key(p):
        return (round(float(p[0]), 4), round(float(p[1]), 4))

    def edge_parameters(self, a, b):
        t = super().edge_parameters(a, b)
        pa = np.asarray(a[:2], float); pb = np.asarray(b[:2], float)
        z = super().sample(pa + t[:, None] * (pb - pa))
        low = float(np.min(z)) if np.isfinite(z).all() else float('nan')      # off the displayed land: the builder refuses it
        for q in (a, b):
            k = self._key(q); old = self.corner_low.get(k)
            self.corner_low[k] = low if old is None or not (low >= old) else old
        return np.array([0., 1.])

    def sample(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        known = [self.corner_low.get(self._key(q)) for q in points]
        if points.shape[0] and all(v is not None for v in known):             # the builder's wall corners
            return np.asarray(known, float)
        return super().sample(points)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True); p.add_argument('--output-scene', type=Path, required=True)
    p.add_argument('--radius', type=float, default=2000); p.add_argument('--tree-spacing', type=float, default=12)
    p.add_argument('--cache-gib', type=float, default=2); p.add_argument('--building-diversity', action='store_true')
    p.add_argument('--building-seed', type=int, default=42)
    p.add_argument('--feature-budget', choices=sorted(context_budget_v1.TIERS), default='standard',
                   help='Display budget of the collar; city (opt-in) keeps a 3-4 km collar around a dense downtown')
    a = p.parse_args()
    budget = context_budget_v1.tier(a.feature_budget); pcf.BUDGET = budget
    fit = {} if a.feature_budget == 'standard' else {'max_structures': budget['fit_structures'], 'max_vertices': budget['fit_vertices']}
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    cache = DownloadCache(ROOT / 'data/cache/http', int(a.cache_gib * 1024**3))
    try:
        raw, source, fitted = tiled.acquire(lat, lon, a.radius, cache, **fit)
    finally:
        cache.close()
    print('CONTEXT FEATURES tiled OSM', len(source['tile_requests']), 'requests,', len(raw['elements']), 'elements; radius',
          a.radius, '->', fitted, flush=True)
    pcf.download_context_imagery = li.context_download
    if os.environ.get('TT_FOUNDATION_FIT', 'corners') != 'dense':    # dense = the builder's own per-triangle wall fit
        pcf.SurfaceSampler = FoundationSampler
        os.environ['TT_FOUNDATION_FIT_ACTIVE'] = '1'                 # parallel structure workers (tools/perf_patches_v1.py)
    print('CONTEXT FEATURES foundation fit', 'corners' if pcf.SurfaceSampler is FoundationSampler else 'dense', flush=True)
    # The tiled acquisition fits the radius with a per-node vertex estimate; dense suburbs with building diversity can
    # still exceed the generator's 2 M vertex limit. Step the radius down here (same OSM extract, cropped like the
    # acquisition's own fitting) instead of failing the whole location build.
    # The context file later grows by the wall- and roof-appearance layers (up to ~1.27x measured) and must stay within
    # their 48 MiB payload limit: a larger file is stepped down here like the vertex budget, instead of failing the
    # location build at the roof step (which rebuilt the whole location with a smaller distant ring).
    payload_budget = int(budget['refuse_bytes'] / 1.27)
    original = a.scene.read_bytes()
    while True:
        pcf.acquire = lambda scene_, radius_, cache_gib_=2, raw=raw: (raw, source)
        try:
            pcf.prepare(a.scene, a.output_scene, fitted, a.tree_spacing, a.cache_gib, False, a.building_diversity, a.building_seed)
            size = json.loads(a.output_scene.read_text(encoding='utf-8'))['surroundings']['features'].get('bytes', 0)
            if size <= payload_budget or fitted <= 1000:
                break
            print('CONTEXT FEATURES payload', size, 'bytes > budget', payload_budget, flush=True)
            a.scene.write_bytes(original)
            if a.output_scene.resolve() != a.scene.resolve():
                a.output_scene.unlink(missing_ok=True)
        except ValueError as error:
            if 'Surrounding building geometry exceeds' not in str(error) or fitted <= 1000:
                raise
        fitted = max(1000.0, math.floor(fitted * .8 / 100.0) * 100.0)
        fy = (fitted + 50) / 111000; fx = fy / math.cos(math.radians(lat))
        raw = {'elements': [el for el in raw['elements'] if (lambda b: b and b[0] <= lat + fy and b[2] >= lat - fy and b[1] <= lon + fx and b[3] >= lon - fx)(tiled.element_bounds(el))]}
        print('CONTEXT FEATURES budget; radius ->', fitted, flush=True)
    out = json.loads(a.output_scene.read_text(encoding='utf-8'))
    out['surroundings']['features']['acquisition_v2'] = {
        'generator': 'tools/prepare_context_features_v2.py', 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'osm_acquisition': source['acquisition'], 'osm_acquisition_sha256': source['acquisition_sha256'],
        'imagery': 'tools/location_imagery_v1.context_download', 'imagery_sha256': hashlib.sha256((ROOT / 'tools/location_imagery_v1.py').read_bytes()).hexdigest(),
        'requested_radius_m': a.radius, 'fitted_radius_m': fitted, 'tile_requests': len(source['tile_requests'])}
    if a.feature_budget != 'standard':
        out['surroundings']['features']['acquisition_v2']['feature_budget'] = {'tier': a.feature_budget, **budget}
    tmp = a.output_scene.with_suffix('.features2.tmp'); tmp.write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8'); tmp.replace(a.output_scene)


if __name__ == '__main__':
    main()
