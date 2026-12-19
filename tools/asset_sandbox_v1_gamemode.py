"""MIT. Editor-python patch for AssetSandboxV1 (run inside ue_lock): set the map's GameMode override to the engine's plain
GameModeBase so Play-in-editor does not run the project's TruthGameMode (which spawns ATruthSimulation and loads a scene).
"""
import traceback

import unreal

MAP = '/Game/Maps/AssetReview/AssetSandboxV1'
try:
    level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    assert level.load_level(MAP), 'load_level failed'
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    ws = world.get_world_settings()
    ws.set_editor_property('default_game_mode', unreal.GameModeBase.static_class())
    assert ws.get_editor_property('default_game_mode') == unreal.GameModeBase.static_class()
    assert unreal.EditorLoadingAndSavingUtils.save_map(world, MAP)
    unreal.log('TT_SANDBOX_GAMEMODE_DONE ' + str(ws.get_editor_property('default_game_mode')))
except Exception:
    unreal.log_error('TT_SANDBOX_GAMEMODE_FAILED ' + traceback.format_exc())
    raise
