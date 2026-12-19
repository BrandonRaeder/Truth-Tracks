"""MIT. Step 5 of the v3 pipeline: building typology v1 (opt-in keys in derived scenes data/scenes/*_classes_v3.json).

Run after tools/prepare_building_materials_v2.py (it re-selects facade_detail.material_v2 where the typology forbids the
regional pick, e.g. photographic facade atlases on walls that already carry geometric windows).
Writes per building facade_detail.typology_v1 {typology, evidence, glazing, modules} and storefront openings
(ground floor, street-facing; flagged "storefront"), and scene building_typology_v1. Parents are never touched.
Native: Source/TruthTracks/TruthBuildingTypology.cpp; masters: tools/author_building_typology_v1.py.

    .venv/Scripts/python.exe tools/prepare_building_typology_v1.py data/scenes/ecology_denver_classes_v3.json ...
"""
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import building_typology_v1 as typ  # noqa: E402
import prepare_building_materials_v2 as prep  # noqa: E402

MASTERS = dict(glazing='/Game/Buildings/TypologyV1/M_GlazingV1.M_GlazingV1', solid='/Game/Buildings/TypologyV1/M_SolidV1.M_SolidV1')


def prepare(scene_path, library, needed):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    region = lib2.region_for_scene(scene)[0]
    roads_tree = roads_geoms = None
    try:
        import shapely
        from shapely.geometry import LineString
        roads_geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2
                       and str((r.get('tags') or {}).get('highway', '')) not in ('footway', 'path', 'steps', 'cycleway', 'corridor')]
        roads_tree = shapely.STRtree(roads_geoms) if roads_geoms else None
    except ImportError:
        pass
    stats = collections.Counter(); fams = collections.Counter(); styles = collections.Counter(); widened_total = 0; stores = mods = removed = rewalled = 0
    for b in scene.get('buildings') or []:
        f = b.get('facade_detail')
        if not f or 'roof_detail' not in b:
            continue
        tags = b.get('tags') or {}
        t, ev = typ.classify(b, region)
        stats[t] += 1
        # wall material: OSM building:material wins unless it maps to a facade atlas on a geometric-window wall
        mapped_role = lib2.wall_role_from_tags(tags)[0]
        h = float(b.get('height_m') or 6)
        use = lib2.use_for(tags, h, typ.area(b['footprint']))
        region2 = lib2.regional_context(region, use, h, tags)
        cur = (f.get('material_v2') or {}).get('role')
        prior_walls = ((f.get('landmark_v1') or {}).get('wall_weights') or lib2._priors(library, region2, use)[0]['wall'])
        roles = typ.wall_roles(t, region2, prior_walls) if t != 'utility' else {}
        excl = set(((b.get('roof_detail') or {}).get('regional_v1') or {}).get('exclude_wall_roles') or ())  # urban core hint
        roles = {r: w for r, w in roles.items() if r not in excl} or roles
        # re-select only when the current regional pick is not allowed for this typology (keeps idempotence)
        if t != 'utility' and mapped_role in (None, 'glass_curtain') and cur not in roles:
            role = typ.pick(b['id'], 'wall_role', roles)
            colour = tags.get('building:colour') if t != 'curtain_tower' else None
            hint = 'precast' if t in ('curtain_tower', 'office_tower') and role == 'concrete' else None
            new = prep.spec(library, lib2._surface(library, b['id'], 'wall', region2, use, role, hint, 'typology_v1', colour))
            new['selected_by'] = 'building_typology_v1'
            f['material_v2'] = new; needed.add(new['asset'])
        rewalled += (f.get('material_v2') or {}).get('selected_by') == 'building_typology_v1'
        glass = typ.glazing(b, t, region)
        style, widened = typ.widen_windows(b, t) if glass else ('keep', 0)
        if glass:
            glass['window_style'] = style; styles[style] += 1; widened_total += widened
        faces = typ.street_edges(b, roads_tree, roads_geoms) if roads_tree is not None else set()
        n_store = typ.storefronts(b, t, faces) if glass else 0
        stores += n_store
        modules = typ.awnings(b, t) if n_store else []
        top, gone = typ.rooftop(b, t, glass)
        modules += top; removed += gone; mods += len(modules)
        if glass:
            fams[glass['family']] += 1
        f['typology_v1'] = dict(version=1, typology=t, evidence=ev, glazing=glass, modules=modules,
                                source='Procedural inference from OSM tags/height/footprint; plausible, not surveyed facades')
    scene['building_typology_v1'] = dict(version=1, region=region, masters=MASTERS, typologies=dict(stats), glass_families=dict(fams),
                                         storefronts=stores, window_styles=dict(styles), widened_windows=widened_total, modules=mods, removed_roof_modules=removed, rewalled=rewalled,
                                         scope='Typology-driven facades: reflective glazing with interior mapping, spandrels, mullion colours, '
                                               'storefronts/awnings, rooftop penthouses. Deterministic per building id.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return dict(region=region, typologies=dict(stats), families=dict(fams), styles=dict(styles), widened=widened_total, storefronts=stores, modules=mods, removed=removed, rewalled=rewalled)


if __name__ == '__main__':
    library = lib2.load_library()
    needed = set(json.loads(prep.NEEDED.read_text())['assets']) if prep.NEEDED.exists() else set()
    for p in sys.argv[1:]:
        print(p, json.dumps(prepare(p, library, needed)))
    files = {a: {k: library['assets'][a]['files'][k]['path'] for k in ('color', 'normal', 'roughness') if k in library['assets'][a]['files']} for a in sorted(needed)}
    prep.NEEDED.write_text(json.dumps(dict(assets=sorted(needed), files=files,
                                           normal_gl=[a for a in needed if str(library['assets'][a].get('normal_convention', '')).lower().startswith(('gl', 'opengl'))]), indent=2) + '\n')
    print('needed assets', len(needed))
