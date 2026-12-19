"""MIT. UE entry: import the packed normal/roughness scans (tools/pack_surface_nr_v1.py) as T_<asset>_nr (BC7, linear).

Run headless under tools/ue_lock.py (UnrealEditor-Cmd -run=pythonscript -script=tools/import_surface_nr_v1.py).
Logs TRUTHTRACKS_SURFACE_NR_IMPORTED count=<n> on success.
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir())
ASSETS = unreal.EditorAssetLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
DEST = '/Game/Materials/SurfacesV3'

try:
    man = json.loads((ROOT / 'data/assets/surfaces_v3/packed_nr_v1.json').read_text(encoding='utf-8'))
    n = 0
    for asset_id, rec in man['assets'].items():
        name = rec['package'].rsplit('/', 1)[1]
        task = unreal.AssetImportTask()
        task.filename = str(ROOT / rec['file']); task.destination_path = DEST; task.destination_name = name
        task.automated = True; task.save = True; task.replace_existing = True
        TOOLS.import_asset_tasks([task])
        tex = ASSETS.load_asset(f'{DEST}/{name}')
        assert tex, 'import failed ' + name
        tex.set_editor_property('srgb', False)
        cs = tex.get_editor_property('source_color_settings'); cs.set_editor_property('encoding_override', unreal.TextureSourceEncoding.TSE_LINEAR)
        tex.set_editor_property('source_color_settings', cs)
        tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_BC7)
        tex.set_editor_property('max_texture_size', 2048)
        assert ASSETS.save_loaded_asset(tex)
        n += 1
    unreal.log(f'TRUTHTRACKS_SURFACE_NR_IMPORTED count={n}')
except Exception:
    unreal.log_error('TRUTHTRACKS_SURFACE_NR_FAILED ' + traceback.format_exc())
