"""MIT. Step 7 of the v3 pipeline: roof appearance from the scene imagery (tools/roof_imagery_v1.py).

Run after steps 4-6 (it replaces roof_detail.material_v2 with an imagery-driven membrane spec). Per roof (core buildings
and building:part massing parts): roof_detail.roof_imagery_v1 {source, kind, albedo_linear, sample}; flat roofs bind the
master M_RoofMembraneV1 (TPO sheets/seams, gravel ballast, dark EPDM, sedum; drains, ponding and dirt staining) via
material_v2.master/scalars/vectors; pitched roofs keep their regional scan and take the imagery colour. Low-rise
commercial flat roofs may get skylight rows (typology_v1 modules, role "skylight"). Scene key: roof_imagery_v1.
Deterministic per building id; parents are never touched; OSM roof:colour is used only when the imagery is unreliable
and the mapped colour is plausible for the roof kind.

    .venv/Scripts/python.exe tools/prepare_roof_imagery_v1.py data/scenes/ecology_denver_classes_v3.json ...
"""
import collections
import json
import os
import math

import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import prepare_building_materials_v2 as prep  # noqa: E402
import regional_buildings_v1 as rb  # noqa: E402
import roof_imagery_v1 as ri  # noqa: E402

FLAT = {'flat', '', None}
SKYLIGHT_P = {'warehouse': 0.5, 'lowrise_commercial': 0.2, 'civic': 0.15}


def roofs(scene):
    """(building-like dict, owner building) for every core roof incl. massing parts."""
    for b in scene.get('buildings') or []:
        m = b.get('massing_v1') or {}
        if not m.get('replaces_outline') and 'roof_detail' in b:
            yield b
        for p in m.get('parts') or []:
            if 'roof_detail' in p:
                yield p


def skylights(b, kind, frame_ring):
    from shapely.geometry import Polygon
    from shapely import affinity
    f = b.get('facade_detail') or {}; t = f.get('typology_v1')
    if not t:
        return 0
    t['modules'] = [m for m in t.get('modules') or [] if m.get('role') != 'skylight']
    p = SKYLIGHT_P.get(t.get('typology'), 0.0)
    if kind not in ('tpo', 'gravel') or ri.unit(b['id'], 'skylight') > p:
        return 0
    poly = Polygon([q[:2] for q in frame_ring]).buffer(0)
    if poly.area < 600:
        return 0
    inner = poly.buffer(-3.0)
    if inner.is_empty:
        return 0
    taken = [Polygon(ri_mod_box(m)).buffer(1.0) for m in (b.get('roof_furnishings') or {}).get('modules') or [] if m.get('kind') == 'RoofHVAC']
    taken += [Polygon(ri_mod_box(m)).buffer(1.5) for m in t['modules']]
    obb = list(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e = max(((obb[i], obb[(i + 1) % 4]) for i in range(4)), key=lambda ab: math.dist(*ab))
    yaw = math.degrees(math.atan2(e[1][1] - e[0][1], e[1][0] - e[0][0]))
    c = poly.centroid; ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    # a block of rows over part of the roof (daylit zone), not a uniform carpet
    span = math.sqrt(poly.area) * (0.25 + 0.2 * ri.unit(b['id'], 'sky_span'))
    ox, oy = (ri.unit(b['id'], 'sky_x') - 0.5) * span, (ri.unit(b['id'], 'sky_y') - 0.5) * span
    pitch_u, pitch_v = 4.0, 6.5
    z = max(q[2] for q in frame_ring)
    out = []
    for i in range(-12, 13):
        for j in range(-8, 9):
            u, v = ox + i * pitch_u, oy + j * pitch_v
            if abs(u - ox) > span or abs(v - oy) > span * 0.7:
                continue
            x, y = c.x + ca * u - sa * v, c.y + sa * u + ca * v
            box = affinity.translate(affinity.rotate(Polygon([(-0.75, -1.4), (0.75, -1.4), (0.75, 1.4), (-0.75, 1.4)]), yaw, origin=(0, 0)), x, y)
            if not inner.contains(box) or any(box.intersects(o) for o in taken):
                continue
            out.append(dict(position_m=[round(x, 3), round(y, 3), round(z, 3)], yaw_degrees=round(yaw, 3), roll_degrees=0.0, scale=[1.5, 2.8, 0.32],
                            rgb=[0.05, 0.065, 0.075], roughness=0.08, metallic=0.4, louvre=0.0, role='skylight'))
            if len(out) >= 24:
                break
    t['modules'] += out
    return len(out)


def ri_mod_box(m):
    import math as _m
    x, y = m['position_m'][:2]; w, d = m['scale'][:2]; a = _m.radians(m.get('yaw_degrees', 0))
    ca, sa = _m.cos(a), _m.sin(a)
    return [(x + ca * u - sa * v, y + sa * u + ca * v) for u, v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]


def quartiles(cols):
    cols = sorted(cols, key=lambda c: float(ri.lum(np.array(c))))
    groups = [cols[i * len(cols) // 4:(i + 1) * len(cols) // 4] for i in range(4)]
    return [[round(float(v), 4) for v in np.mean(g, axis=0)] for g in groups]


def material_colour(library, roof):
    m = roof.get('material_v2') or {}
    a = library['assets'].get(m.get('asset') or '', {})
    mean = a.get('mean_linear_rgb'); mul = m.get('mul')
    if not mean or not mul:
        return None
    return [min(0.8, max(0.02, x * y)) for x, y in zip(mean, mul)]


def context_variety(palette, regional=None, region=None):
    """Context ring (merged mesh, M_ContextBuildingV3): flat-roof colours from this scene's imagery roof palette
    (4 luminance-quartile means of the reliable core roofs). When the imagery is too coarse, the quartiles of the core roofs'
    regional material colours (regional buildings v1: e.g. terracotta tiles in Mediterranean towns), else a generic palette."""
    if len(palette) >= 8:
        return dict(roof_palette=quartiles([c for _, c in palette]), palette_source='scene_imagery_roof_quartiles')
    if regional and len(regional) >= 8:
        return dict(roof_palette=quartiles(regional), palette_source='core_regional_roof_material_quartiles')
    return dict(roof_palette=[list(c) for _, c, _ in ri.generic_for(region)[:4]], palette_source='generic_flat_roof_palette')


def prepare(scene_path, library):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    t = scene['terrain']
    imagery = ri.Imagery(ROOT / t['imagery_file'], t['imagery_extent_m'])
    provider = (t.get('imagery_source') or {}).get('provider')
    region = lib2.region_for_scene(scene)[0]
    items = list(roofs(scene))
    samples = {}
    for b in items:
        samples[b['id']] = ri.sample(imagery, b['roof_detail'].get('wall_ring') or b['footprint'])
    # first pass: reliable imagery roofs; build this scene's palette
    records = {}
    for b in items:
        s = samples[b['id']]; roof = b['roof_detail']
        pitched = roof.get('shape') not in FLAT
        if s and s.get('reliable'):
            alb = ri.clamp_albedo(s['rgb'])
            prior = material_colour(library, roof) if pitched else None
            if s.get('coarse'):  # 10 m imagery mixes the roof with streets/shadow: part evidence, part a roof prior
                if prior:  # pitched: the regional scan's own colour (terracotta stays terracotta, not street grey)
                    alb = ri.clamp_albedo([0.35 * a + 0.65 * g for a, g in zip(alb, prior)])
                else:
                    alb = ri.clamp_albedo([0.5 * a + 0.5 * g for a, g in zip(alb, (0.4, 0.4, 0.39))])
            kind = 'pitched' if pitched else ri.classify(alb, s.get('texture'))
            if not pitched and not s.get('coarse') and rb.terracotta(alb) and roof.get('source') != 'osm_roof_shape' and                     str((b.get('tags') or {}).get('roof:shape', '')).lower() != 'flat':
                kind = 'tile'  # fired-clay tile seen from above on a roof the geometry prior left flat: tile scan, not a membrane
            records[b['id']] = dict(source='imagery', kind=kind, albedo_linear=alb, coarse=bool(s.get('coarse')))
    palette = ri.scene_palette(records.values())
    stats = collections.Counter(); kinds = collections.Counter(); sky = 0
    for b in items:
        s = samples[b['id']]; roof = b['roof_detail']; tags = b.get('tags') or {}
        pitched = roof.get('shape') not in FLAT
        mapped = ri.mapped_colour(tags.get('roof:colour'))
        rec = records.get(b['id'])
        if rec is None:
            if mapped and (pitched or ri.plausible_flat(mapped)):
                alb = ri.clamp_albedo(mapped if pitched else [0.7 * m + 0.3 * float(ri.lum(np.array(mapped))) for m in mapped])
                rec = dict(source='mapped_roof_colour', kind='pitched' if pitched else ri.classify(alb, None), albedo_linear=alb)
            elif pitched:
                rec = None  # keep the regional pitched-roof pick unchanged
            else:
                k, c = ri.pick_palette(b['id'], palette, region)
                rec = dict(source='scene_roof_palette' if len(palette) >= 8 else 'generic_flat_roof_palette', kind=k, albedo_linear=list(c))
        if rec is None:
            stats['unchanged_pitched'] += 1
            roof.pop('roof_imagery_v1', None)
            continue
        rec['mapped_roof_colour'] = tags.get('roof:colour')
        rec['sample'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (s or {}).items() if k != 'rgb'} or None
        stats[rec['source']] += 1; kinds[rec['kind']] += 1
        ring = roof.get('wall_ring') or [[*p[:2], b['height_m']] for p in b['footprint']]
        if rec['kind'] == 'tile':
            sel = lib2._surface(library, b['id'], 'roof', region, lib2.use_for(tags, float(b.get('height_m') or 6)), 'clay_tile', None,
                                'roof_imagery_v1_tile', None)
            roof['material_v2'] = cur = prep.spec(library, sel)
            mean = library['assets'][cur['asset']].get('mean_linear_rgb') or [0.3, 0.3, 0.3]
            cur['mul'] = [round(min(8.0, max(0.05, a / max(m, 1e-3))), 5) for a, m in zip(rec['albedo_linear'], mean)]
            cur['selected_by'] = ri.VERSION + '_tile'
        elif rec['kind'] == 'pitched':
            cur = roof.get('material_v2')
            if cur:
                mean = library['assets'][cur['asset']].get('mean_linear_rgb') or [0.3, 0.3, 0.3]
                cur['mul'] = [round(min(8.0, max(0.05, a / max(m, 1e-3))), 5) for a, m in zip(rec['albedo_linear'], mean)]
                cur['selected_by'] = ri.VERSION + '_colour'
        else:
            spread = (s or {}).get('spread') or 2.0
            stain = min(0.9, max(0.25, 0.2 + 0.18 * math.log2(max(spread, 1.0))))
            roof['material_v2'] = ri.spec(library, rec['kind'], rec['albedo_linear'], prep.package, b['id'], stain, ri.roof_frame(ring))
            sky += skylights(b, rec['kind'], ring)
        roof['roof_imagery_v1'] = rec
    ctx = context_variety(palette, [c for c in (material_colour(library, b['roof_detail']) for b in items) if c], region)
    ctx['region'] = region
    scene['roof_imagery_v1'] = dict(context=ctx,version=1, imagery=t['imagery_file'], provider=provider, pixel_m=round(imagery.px, 4), master=ri.MASTER,
                                    roofs=len(items), sources=dict(stats), kinds=dict(kinds), palette_size=len(palette), skylights=sky,
                                    scope='Roof colour/kind from the scene imagery under each roof (lit-pixel median, shadows removed); '
                                          'membrane detail procedural. Display appearance only, not surveyed materials.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return dict(roofs=len(items), sources=dict(stats), kinds=dict(kinds), palette=len(palette), skylights=sky)


if __name__ == '__main__':
    library = lib2.load_library()
    for p in sys.argv[1:]:
        print(p, json.dumps(prepare(p, library)), flush=True)
