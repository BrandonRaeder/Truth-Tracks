"""Transactional fine-relief stage for eligible GPS-generated surroundings."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
from context_elevation import acquire
from prepare_elevation_collar import prepare, read_mesh, collar_domain, CollarUnsupported
from prepare_rasters import SERVICES


def upgrade(scene, quality='native', cache_gib=2, source=None, feature_radius_m=None):
    # v2 (tools/terrain_collar_v2.py, default): any land outline (coasts), every elevation source family of the core, the
    # whole surrounding-building ring, error-driven mesh. TT_FINE_COLLAR=v1 keeps the previous uniform inland-only collar;
    # an explicit v1 --source record also takes the v1 path (offline proofs).
    if quality != 'preview' and source is None and os.environ.get('TT_FINE_COLLAR', 'v2') != 'v1':
        import terrain_collar_v2
        return terrain_collar_v2.upgrade(scene, feature_radius_m, cache_gib)

    def retained(code, message, detail=None):
        result = copy.deepcopy(scene)
        result.setdefault('surroundings', {})['fine_elevation_status'] = {
            'status': 'retained', 'code': code, 'message': message, 'detail': detail,
            'existing_geometry_preserved': True}
        return result

    context = scene.get('surroundings')
    if not context:
        return scene
    if context.get('fine_elevation_collar'):
        return scene
    if quality == 'preview':
        return retained('preview_requested', 'Coarse surroundings selected for preview performance.')
    profile = scene.get('raster_profile', {}).get('id')
    provider = scene['terrain']['dem_source'].get('provider')
    spanish=scene.get('raster_profile',{}).get('regional_elevation',{}).get('id')=='ign_mdt05_egm2008'
    if profile != 'swiss_open' and not spanish and provider != SERVICES['dem']:
        return retained('regional_elevation_pending', 'Coarse surroundings retained; finer regional elevation discovery is pending.')
    # Reject known unsupported shore cuts before requesting elevation data.
    radius = math.ceil((max(map(abs, context['core_bounds_m'])) + 610) / 60) * 60 - 60
    try:
        vertices, faces = read_mesh(context['meshes']['land'])
        collar_domain(vertices, faces, context['core_bounds_m'], radius)
    except CollarUnsupported as error:
        return retained('constrained_boundary_pending', 'Coarse surroundings retained; coastal or cut-boundary refinement is pending.', str(error))
    if source is None:
        try:
            source = acquire(scene, cache_gib=cache_gib)
        except (OSError, RuntimeError, ValueError) as error:
            return retained('source_unavailable', 'Coarse surroundings retained; finer elevation could not be acquired and validated.', str(error))
    try:
        result = prepare(scene, source)
    except CollarUnsupported as error:
        return retained('collar_budget_or_boundary', 'Coarse surroundings retained; the fine collar exceeds its supported geometry or budget.', str(error))
    # Invalid geometry/reanchoring errors propagate, so the outer preparation
    # transaction cannot publish a broken or partially updated scene.
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--quality', choices=('native', 'preview'), default='native')
    p.add_argument('--cache-gib', type=float, default=2)
    p.add_argument('--source', type=Path, help='Verified retained elevation evidence for offline preparation')
    p.add_argument('--feature-radius-m', type=float, help='surrounding-building radius the fine collar must cover (v2)')
    args = p.parse_args()
    result = upgrade(json.loads(args.scene.read_bytes()), args.quality, args.cache_gib,
                     json.loads(args.source.read_bytes()) if args.source else None, args.feature_radius_m)
    output = args.output or args.scene
    temporary = output.with_suffix('.best-context.tmp')
    temporary.write_text(json.dumps(result, separators=(',', ':')))
    temporary.replace(output)
    print(json.dumps(result.get('surroundings', {}).get('fine_elevation_status', {'status': 'unchanged'})), flush=True)
