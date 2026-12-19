"""Read-only Blender 2.79 source material inventory (Python 3.5 compatible).

Retains legacy per-face UV images that modern Blender no longer exposes.
Invoke with --factory-startup --background --disable-autoexec.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
import bpy

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--intake', type=Path, default=ROOT / 'reports/blendswap_intake.json')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/blendswap_legacy_material_inventory.json')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    intake = json.loads(args.intake.read_text())
    assert intake['passed'] and bpy.app.version[:2] == (2, 79)
    assert not bpy.context.user_preferences.system.use_scripts_auto_execute
    script_hash = sha(Path(__file__))
    results = []
    cached = 0
    for receipt in intake['results']:
        for source in receipt['blend_files']:
            path = ROOT / source['file']
            assert sha(path) == source['sha256']
            cache = (ROOT / receipt['archive']['file']).parent / ('legacy_inspection_' + source['sha256'][:20] + '.json')
            if cache.exists():
                previous = json.loads(cache.read_text())
                if previous.get('inspector_sha256') == script_hash and previous.get('source') == source:
                    results.append(previous)
                    cached += 1
                    continue
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
            assert not bpy.context.user_preferences.system.use_scripts_auto_execute
            images = []
            files = {}
            for item in receipt['files']:
                files.setdefault(Path(item['file']).name.lower(), []).append(item)
            for image in bpy.data.images:
                images.append(dict(name=image.name, source_path=image.filepath, source=image.source,
                                   size=list(image.size), packed=bool(image.packed_file),
                                   colorspace=image.colorspace_settings.name,
                                   matching_staged_files=files.get(PurePosixPath(image.filepath.replace('\\', '/')).name.lower(), [])))
            materials = []
            for material in bpy.data.materials:
                slots = []
                for index, slot in enumerate(material.texture_slots):
                    if slot and material.use_textures[index]:
                        texture = slot.texture
                        slots.append(dict(index=index, texture=texture.name, type=texture.type,
                                          image=texture.image.name if texture.type == 'IMAGE' and texture.image else None,
                                          coordinates=slot.texture_coords, uv_layer=slot.uv_layer,
                                          diffuse=slot.use_map_color_diffuse, alpha=slot.use_map_alpha,
                                          normal=slot.use_map_normal, blend_type=slot.blend_type,
                                          color_factor=slot.diffuse_color_factor))
                materials.append(dict(name=material.name, diffuse_color=list(material.diffuse_color),
                                      diffuse_intensity=material.diffuse_intensity, alpha=material.alpha,
                                      use_transparency=material.use_transparency, transparency_method=material.transparency_method,
                                      specular_intensity=material.specular_intensity, specular_hardness=material.specular_hardness,
                                      use_nodes=material.use_nodes, use_face_texture=material.use_face_texture,
                                      use_face_texture_alpha=material.use_face_texture_alpha, slots=slots))
            meshes = []
            for obj in bpy.data.objects:
                if obj.type != 'MESH':
                    continue
                layers = []
                for uv in obj.data.uv_textures:
                    counts = {}
                    for face in uv.data:
                        key = face.image.name if face.image else None
                        if key:
                            counts[key] = counts.get(key, 0) + 1
                    layers.append(dict(name=uv.name, active_render=uv.active_render, face_images=counts))
                meshes.append(dict(name=obj.name, polygons=len(obj.data.polygons), vertices=len(obj.data.vertices),
                                   hide_render=obj.hide_render, layers=[i for i, enabled in enumerate(obj.layers) if enabled],
                                   parent=obj.parent.name if obj.parent else None,
                                   modifiers=[dict(name=m.name, type=m.type) for m in obj.modifiers],
                                   material_slots=[m.name if m else None for m in obj.data.materials], uv_layers=layers))
            assert sha(path) == source['sha256']
            record = dict(title=receipt['rights']['title'], source=source, materials=materials, meshes=meshes, images=images,
                          scene_layers=[i for i, enabled in enumerate(bpy.context.scene.layers) if enabled],
                          frame=bpy.context.scene.frame_current, inspector_sha256=script_hash,
                          source_files_modified=False, runtime_admitted=False)
            cache.write_text(json.dumps(record, indent=2) + '\n')
            results.append(record)
            print('LEGACY_INVENTORIED ' + receipt['rights']['title'] + ' images=' + str(len(images)), flush=True)
    args.report.write_text(json.dumps(dict(passed=True, complete=True, blender=bpy.app.version_string,
                                         intake_sha256=sha(args.intake), cached_files=cached, results=results), indent=2) + '\n')
    print('TRUTHTRACKS_LEGACY_MATERIAL_INVENTORY_COMPLETE ' + str(len(results)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        error = traceback.format_exc()
        (ROOT / 'Saved/Logs/blendswap_legacy_material_error.txt').write_text(error)
        print(error, flush=True)
        raise
