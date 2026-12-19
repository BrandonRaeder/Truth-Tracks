"""Original MIT. Root-run UE editor author + actual mip0 footway receipt.

TT_AUTHOR_SCENE, TT_AUTHOR_MAP, TT_NATIVE_FOOTWAY_OUTPUT are required. Use a fresh
map namespace and output directory; this never edits a previously saved map.
"""
import hashlib,json,os
from pathlib import Path
import unreal

root=Path(unreal.Paths.project_dir()).resolve()
scene=Path(os.environ['TT_AUTHOR_SCENE']).resolve();destination=os.environ['TT_AUTHOR_MAP'];folder=Path(os.environ['TT_NATIVE_FOOTWAY_OUTPUT']).resolve()
assert scene.is_relative_to(root) and folder.is_relative_to(root) and not folder.exists()
assert destination.startswith('/Game/Maps/Generated/FootwaysNativeV1/') and '..' not in destination
action=os.environ.get('TT_NATIVE_FOOTWAY_ACTION','audit');assert action in ('author','audit')
level=unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
if action=='author':
    assert not unreal.EditorAssetLibrary.does_asset_exist(destination),'Fresh map required; historical maps remain immutable'
    source=json.loads(scene.read_bytes());assert 'ground_albedo' not in source,'Declared albedo profile remains runtime-only'
    assert level.load_level('/Game/Maps/TruthTracks')
    actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    assert not [a for a in actors.get_all_level_actors() if a.actor_has_tag('TruthTracksNativeTerrain') or a.actor_has_tag('TruthTracksNativeWater')],'Pristine runtime base map required'
    # Only the terrain is native in this bounded extension. Reuse the current
    # actual Landscape author; do not require or silently add native ocean actors.
    landscape=unreal.TruthAuthoringLibrary.create_native_landscape(str(scene));assert landscape
    unreal.TruthAuthoringLibrary.finish_authoring_compilation()
    world=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    assert unreal.EditorLoadingAndSavingUtils.save_map(world,destination)
    unreal.log('TRUTHTRACKS_NATIVE_FOOTWAY_MAP_AUTHORED '+destination)
    raise SystemExit(0)
assert unreal.EditorAssetLibrary.does_asset_exist(destination) and level.load_level(destination),'Audit must run in a fresh editor process after map save'
actors=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
landscapes=[a for a in actors.get_all_level_actors() if a.actor_has_tag('TruthTracksNativeTerrain')]
assert len(landscapes)==1 and unreal.TruthFootwayLandscapeAudit.save_native_footway_audit(landscapes[0],str(folder))

def ref(p):
    data=p.read_bytes();return dict(file=p.relative_to(root).as_posix(),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

proof=json.loads((folder/'readback.json').read_bytes());proof['author_scene']=ref(scene);proof['map']=destination
for key in ('height_u16','grid_f32_cm','visibility_u8'):proof[key]=ref(folder/(key+'.bin'))
packages=[]
for name in proof.pop('package_names'):
    assert name.startswith('/Game/') and '..' not in name
    files=[root/('Content/'+name[len('/Game/'):]+ext) for ext in ('.umap','.uasset')]
    files=[p for p in files if p.is_file()];assert len(files)==1
    packages.append(dict(package=name,**ref(files[0])))
proof['packages']=packages
proof['source_sha256']={name:ref(root/name)['sha256'] for name in ('Source/TruthTracksEditorTools/TruthFootwayLandscapeAudit.h','Source/TruthTracksEditorTools/TruthFootwayLandscapeAudit.cpp','Source/TruthTracksEditorTools/TruthAuthoringLibrary.cpp','Source/TruthTracks/TruthTerrainData.h','Source/TruthTracks/TruthInlandWaterData.h','Source/TruthTracks/TruthSceneValidation.h','tools/author_native_footway_support.py')}
output=folder/'proof.json';output.write_text(json.dumps(proof,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
unreal.log('TRUTHTRACKS_NATIVE_FOOTWAY_SUPPORT '+str(output))
