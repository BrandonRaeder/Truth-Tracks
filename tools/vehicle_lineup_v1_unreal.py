"""MIT. Editor-python half of tools/vehicle_lineup_v1.py (run inside ue_lock): builds the review-only line-up map.

Duplicates /Game/Maps/TruthTracks to /Game/Maps/AssetReview/VehicleLineupV1 (replacing an earlier line-up), adds an
18 % grey deck and every planned model part as a StaticMeshActor at unit scale (wheels mirrored as recorded).
"""
import json
import os
import traceback

import unreal

assets = unreal.EditorAssetLibrary
level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
edit = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
DECK_MAT = '/Game/AssetReview/VehicleLineup/M_LineupDeck'


def deck_material():
    if assets.does_asset_exist(DECK_MAT):
        return assets.load_asset(DECK_MAT)
    m = tools.create_asset('M_LineupDeck', '/Game/AssetReview/VehicleLineup', unreal.Material, unreal.MaterialFactoryNew())
    c = edit.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -300, 0)
    c.set_editor_property('constant', unreal.LinearColor(.18, .18, .18, 1))
    edit.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR)
    r = edit.create_material_expression(m, unreal.MaterialExpressionConstant, -300, 200); r.set_editor_property('r', .8)
    edit.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(m); assets.save_loaded_asset(m)
    return m


def simple_material(name, colour, rough, metal):
    path = '/Game/AssetReview/VehicleLineup/' + name
    if assets.does_asset_exist(path):
        return assets.load_asset(path)
    m = tools.create_asset(name, '/Game/AssetReview/VehicleLineup', unreal.Material, unreal.MaterialFactoryNew())
    c = edit.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -300, 0); c.set_editor_property('constant', unreal.LinearColor(*colour, 1))
    edit.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR)
    for v, prop, y in ((rough, unreal.MaterialProperty.MP_ROUGHNESS, 200), (metal, unreal.MaterialProperty.MP_METALLIC, 300)):
        k = edit.create_material_expression(m, unreal.MaterialExpressionConstant, -300, y); k.set_editor_property('r', v); edit.connect_material_property(k, '', prop)
    edit.recompile_material(m); assets.save_loaded_asset(m)
    return m


def main():
    plan = json.loads(open(os.environ['TT_LINEUP_PLAN'], encoding='utf-8').read())
    target = plan['map']
    if assets.does_asset_exist(target):
        assert assets.delete_asset(target), 'cannot delete old line-up map'
    assert assets.duplicate_asset('/Game/Maps/TruthTracks', target), 'duplicate failed'
    assert level.load_level(target)
    deck = deck_material(); plane = assets.load_asset('/Engine/BasicShapes/Plane')
    span = plan['entries'][-1]['east_m'] + 200
    a = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(span / 2 * 100 - 10000, 0, plan['deck_up_m'] * 100), unreal.Rotator())
    a.set_actor_label('Lineup deck'); a.static_mesh_component.set_static_mesh(plane); a.set_actor_scale3d(unreal.Vector(span + 200, 400, 1))
    a.static_mesh_component.set_material(0, deck)
    missing = []; placed = 0
    cyl = assets.load_asset('/Engine/BasicShapes/Cylinder')
    gear_mats = {k: simple_material('M_Lineup_' + k, c, r, m) for k, (c, r, m) in
                 dict(tyre=((.018, .018, .02), .9, 0.), hub=((.55, .56, .58), .35, 1.), strut=((.62, .63, .65), .3, 1.)).items()}
    for e in plan['entries']:
        root = [e['east_m'], 0.0, plan['deck_up_m'] + e['z0']]
        for p in e['parts']:
            if p.get('cyl'):
                loc = unreal.Vector((root[0] + p['pos'][0]) * 100, p['pos'][1] * 100, (root[2] + p['pos'][2]) * 100)
                rot = unreal.Rotator(roll=90) if p['axis'] == 'y' else unreal.Rotator(pitch=90) if p['axis'] == 'x' else unreal.Rotator()
                act = actors.spawn_actor_from_class(unreal.StaticMeshActor, loc, rot)
                act.set_actor_label(f'Lineup {e["id"]} {p["role"]}'); act.static_mesh_component.set_static_mesh(cyl)
                act.set_actor_scale3d(unreal.Vector(*p['scale'])); act.static_mesh_component.set_material(0, gear_mats[p['cyl']])
                act.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION); placed += 1
                continue
            mesh = assets.load_asset(p['mesh'].split('.')[0])
            if not mesh:
                missing.append(p['mesh']); continue
            loc = unreal.Vector((root[0] + p['pos'][0]) * 100, (p['pos'][1]) * 100, (root[2] + p['pos'][2]) * 100)
            act = actors.spawn_actor_from_class(unreal.StaticMeshActor, loc, unreal.Rotator())
            act.set_actor_label(f'Lineup {e["id"]} {p["role"]}'); act.static_mesh_component.set_static_mesh(mesh)
            act.set_actor_scale3d(unreal.Vector(*p['scale'])); act.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            placed += 1
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    assert unreal.EditorLoadingAndSavingUtils.save_map(world, target)
    unreal.log(f'TT_LINEUP_BUILD_DONE placed={placed} missing={len(missing)} {missing[:5]}')


try:
    main()
except Exception:
    unreal.log_error('TT_LINEUP_BUILD_FAILED ' + traceback.format_exc())
    raise
