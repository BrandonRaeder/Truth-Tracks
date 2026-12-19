"""MIT. Canonical regeneration of scene layers bound to a hash of the rendered terrain (or the ground masks).

Any step that changes the rendered terrain (terrain.heights_m or the terrain_grading / *_bathymetry vertex overrides, e.g.
prepare_lanes_v1 road grading, paving flattening) or the ground masks leaves these layers stale; the native loader then
rejects them (TRUTHTRACKS_DEADWOOD_INVALID -> the scene's surroundings fail validation; inland_water_v3 is dropped).
Policy: never relabel an old proof hash; re-run the layer's own generator on the current scene.

  deadwood          tools/prepare_deadwood.py (same maximum_instances / spacing_m as the stale layer)
  inland_water_v3   tools/prepare_inland_water_v3.py apply() (banks / beds follow the new rendered terrain)

regenerate(scene, stem) works in place on the scene dict and returns a report; stale(scene) lists stale layers.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def stale(scene):
    from grade_roads import render_terrain
    from prepare_deadwood import terrain_digest
    out = []
    if 'terrain' not in scene:
        return out
    rendered = None
    gm = scene.get('ground_materials') or {}
    nat = (gm.get('natural_surfaces') or {}).get('sha256')
    dw = scene.get('deadwood')
    if isinstance(dw, dict):
        rendered = render_terrain(scene)
        if (dw.get('terrain_sha256') != terrain_digest(rendered) or dw.get('ground_sha256') != gm.get('mask_sha256')
                or (dw.get('natural_sha256') or None) != (nat or None)):
            out.append('deadwood')
    iw = scene.get('inland_water_v3')
    if isinstance(iw, dict):
        rendered = rendered or render_terrain(scene)
        if iw.get('source_terrain_sha256') != hashlib.sha256(np.asarray(rendered['heights_m'], '<f8').tobytes()).hexdigest():
            out.append('inland_water_v3')
    return out


def regenerate(scene, stem, layers=None):
    layers = stale(scene) if layers is None else layers
    report = {'stale': list(layers)}
    if 'deadwood' in layers:
        import prepare_deadwood
        old = scene['deadwood']
        new = prepare_deadwood.prepare(scene, limit=int(old.get('maximum_instances') or 1200),
                                       spacing=int(old.get('spacing_m') or 20))['deadwood']
        new['regenerated'] = dict(tool='tools/terrain_dependents_v1.py -> tools/prepare_deadwood.py',
                                  reason='rendered terrain / ground masks changed since the layer was prepared',
                                  previous_terrain_sha256=old.get('terrain_sha256'), instances_before=len(old.get('instances', [])))
        scene['deadwood'] = new
        report['deadwood'] = dict(instances_before=len(old.get('instances', [])), instances_after=len(new['instances']),
                                  terrain_sha256=new['terrain_sha256'])
    if 'inland_water_v3' in layers:
        import prepare_inland_water_v3
        r = prepare_inland_water_v3.apply(scene, stem)
        report['inland_water_v3'] = 'regenerated' if isinstance(r.get('inland_water_v3'), dict) else r.get('inland_water_v3')
        if scene.get('inland_water_v4'):
            # v4 river flow fields are bound to the v3 mesh sha256 (TRUTHTRACKS_INLAND_WATER_V4_INVALID stale flow otherwise)
            import prepare_inland_water_v4
            prepare_inland_water_v4.apply(scene, stem)
            report['inland_water_v4'] = 'regenerated'
    left = stale(scene)
    if left:
        raise RuntimeError(f'hash-bound layers still stale after regeneration: {left}')
    return report
