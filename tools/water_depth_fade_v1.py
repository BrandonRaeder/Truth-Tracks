"""MIT. Depth-aware runtime-water displacement fade for derived scenes.

The runtime water's fixed macro wave (+-12 cm) is faded only by distance to the water polygon, so over
very shallow shelves it exposes the seabed in troughs (sawtooth waterline) and modulates depth into
regular dark bands. This caps each water vertex's shore_fade by local depth: min(fade, depth / 1.5 m).
Applied to derived scenes only; the accepted water material and original scenes are unchanged.
"""
import numpy as np

from benchmark_views import terrain_heights

FULL_DEPTH_M = 1.5


def apply(scene):
    water = scene.get('water_surfaces') or {}
    vertices, fade = water.get('vertices'), water.get('shore_fade')
    if not vertices or not fade or 'terrain' not in scene or len(vertices) != len(fade):
        return 0
    v = np.asarray(vertices, dtype=np.float64)
    original = np.asarray(water.get('shore_fade_original') or fade, dtype=np.float64)
    terrain = scene['terrain']
    overrides = (scene.get('terrain_bathymetry') or {}).get('vertex_overrides')
    if overrides:  # seabed heights replace the DEM's flat water surface offshore
        heights = np.asarray(terrain['heights_m'], dtype=np.float64).copy()
        o = np.asarray(overrides, dtype=np.float64); heights[o[:, 0].astype(np.int64)] = o[:, 1]
        terrain = dict(terrain, heights_m=heights)
    depth = v[:, 2] - terrain_heights(terrain, v[:, 0], v[:, 1])
    sat = scene.get('satellite_bathymetry_v1')  # estimated seabed (tools/prepare_satellite_bathymetry_v1.py) replaces the DEM
    if sat and not overrides and sat.get('vertex_count') == len(vertices):
        from pathlib import Path
        depth = np.fromfile(Path(__file__).resolve().parents[1] / sat['depth_file'], dtype='<f4').astype(np.float64)
    new = np.minimum(original, np.clip(depth / FULL_DEPTH_M, 0, 1))
    water['shore_fade_original'] = original.round(6).tolist()
    water['shore_fade'] = new.round(6).tolist()
    water['depth_fade_v1'] = dict(full_depth_m=FULL_DEPTH_M, reduced_vertices=int((new < original - 1e-6).sum()),
                                  scope='Caps macro-wave displacement over shallow shelves; appearance fix, not hydrodynamics.')
    return int((new < original - 1e-6).sum())
