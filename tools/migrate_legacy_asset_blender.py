"""Preserve Blender Internal per-face textures in derived node-material copies.

Blender 2.79 / Python 3.5 authoring bridge. Originals are never saved. This is
technical migration only, not a rights decision or runtime fleet admission.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path, PurePosixPath
import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from aircraft_dispositions import require_not_excluded


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate(receipt, source):
    require_not_excluded(dict(source=source))
    original = ROOT / source['file']
    assert sha(original) == source['sha256']
    output = (ROOT / receipt['archive']['file']).parent / ('legacy_migration_' + source['sha256'][:20])
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'derived.blend'
    script_hash = sha(Path(__file__))
    cache = output / 'manifest.json'
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous.get('bridge_sha256') == script_hash and previous.get('source') == source and sha(destination) == previous['derived']['sha256']:
            return previous, True
    bpy.ops.wm.open_mainfile(filepath=str(original), load_ui=False, use_scripts=False)
    assert not bpy.context.user_preferences.system.use_scripts_auto_execute
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    files = {}
    for item in receipt['files']:
        files.setdefault(Path(item['file']).name.lower(), []).append(item)
    image_cache = {}
    image_records = []
    missing = []
    materials = {}
    material_records = []
    object_records = []

    def simple_slot(material):
        if not material:
            return None
        assert not material.use_nodes, 'Node shader needs an explicit baking recipe'
        slots = [slot for index, slot in enumerate(material.texture_slots) if slot and material.use_textures[index]]
        if not slots:
            return None
        assert len(slots) == 1 and not material.use_face_texture, 'Layered texture shader needs an explicit baking recipe'
        slot = slots[0]
        assert slot.texture.type == 'IMAGE' and slot.texture.image and slot.texture_coords == 'UV'
        assert slot.use_map_color_diffuse and not slot.use_map_alpha and not slot.use_map_normal
        assert slot.blend_type == 'MIX' and abs(slot.diffuse_color_factor - 1.) < 1e-7
        assert all(abs(v) < 1e-7 for v in slot.offset) and all(abs(v - 1.) < 1e-7 for v in slot.scale)
        return slot

    def migrated_image(image):
        if image.name in image_cache:
            return image_cache[image.name]
        basename = PurePosixPath(image.filepath.replace('\\', '/')).name
        candidates = files.get(basename.lower(), [])
        data = None
        file_record = None
        if image.packed_file:
            data = bytes(image.packed_file.data)
        elif candidates and len(set(c['sha256'] for c in candidates)) == 1:
            file_record = candidates[0]
            source_path = ROOT / file_record['file']
            assert sha(source_path) == file_record['sha256']
            data = source_path.read_bytes()
        if data is None:
            missing.append(dict(image=image.name, path=image.filepath, candidate_files=[c['file'] for c in candidates]))
            image_cache[image.name] = None
            return None
        digest = hashlib.sha256(data).hexdigest()
        extension = PurePosixPath(basename).suffix or '.png'
        path = output / 'Textures' / (digest[:20] + extension)
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        assert sha(path) == digest
        # The same bytes can intentionally be referenced with distinct color
        # spaces. Sharing one Image datablock would silently change both uses.
        result = bpy.data.images.load(str(path), check_existing=False)
        result.colorspace_settings.name = image.colorspace_settings.name
        image_cache[image.name] = result
        image_records.append(dict(original_name=image.name, original_colorspace=image.colorspace_settings.name,
                                  file=path.relative_to(ROOT).as_posix(), sha256=digest,
                                  source_file=file_record, packed_source=bool(image.packed_file)))
        return result

    def migrated_material(material, image, uv_name):
        key = (material.name if material else None, image.name if image else None, uv_name)
        if key in materials:
            return materials[key]
        simple_slot(material)
        name = 'TT_Legacy_' + str(len(materials))
        result = bpy.data.materials.new(name)
        result.use_nodes = True
        nodes = result.node_tree.nodes
        nodes.clear()
        diffuse = nodes.new('ShaderNodeBsdfDiffuse')
        color = list(material.diffuse_color) if material else [1, 1, 1]
        diffuse.inputs['Color'].default_value = tuple(color + [1])
        texture = None
        if image:
            texture_image = migrated_image(image)
            if texture_image:
                texture = nodes.new('ShaderNodeTexImage')
                texture.image = texture_image
                uv = nodes.new('ShaderNodeUVMap')
                uv.uv_map = uv_name
                result.node_tree.links.new(uv.outputs['UV'], texture.inputs['Vector'])
                result.node_tree.links.new(texture.outputs['Color'], diffuse.inputs['Color'])
        terminal = diffuse.outputs['BSDF']
        alpha = float(material.alpha) if material and material.use_transparency else 1.
        if alpha < 1.:
            transparent = nodes.new('ShaderNodeBsdfTransparent')
            mix = nodes.new('ShaderNodeMixShader')
            mix.inputs[0].default_value = alpha
            result.node_tree.links.new(transparent.outputs[0], mix.inputs[1])
            result.node_tree.links.new(terminal, mix.inputs[2])
            terminal = mix.outputs[0]
        final = nodes.new('ShaderNodeOutputMaterial')
        result.node_tree.links.new(terminal, final.inputs['Surface'])
        materials[key] = result
        material_records.append(dict(name=name, original_material=key[0], original_image=key[1], uv_layer=uv_name,
                                     diffuse_color=color, alpha=alpha, image_file=texture.image.filepath if texture else None,
                                     legacy_diffuse_intensity=float(material.diffuse_intensity) if material else 1.,
                                     legacy_face_alpha=bool(material.use_face_texture_alpha) if material else False,
                                     conversion_scope='Preserved face/color/UV binding; node shader is an appearance conversion, not calibrated PBR.'))
        return result

    source_objects = list(bpy.data.objects)
    assert len(source_objects) <= 4096
    # Snapshot the whole source hierarchy before detaching any parent. Otherwise
    # children can inherit an already-modified parent while the batch is frozen.
    worlds = {obj.name: obj.matrix_world.copy() for obj in source_objects if obj.type == 'MESH'}
    evaluated = {}
    for obj in source_objects:
        if obj.type != 'MESH':
            continue
        modifiers = [dict(name=m.name, type=m.type) for m in obj.modifiers]
        if obj.data.use_auto_smooth:
            split = obj.modifiers.new('TT_PreserveLegacySharpEdges', 'EDGE_SPLIT')
            split.split_angle = obj.data.auto_smooth_angle
            split.use_edge_angle = True
            split.use_edge_sharp = True
        evaluated[obj.name] = (obj.to_mesh(scene, True, 'RENDER'), modifiers)
    total = 0
    for obj in source_objects:
        if obj.type != 'MESH':
            continue
        world = worlds[obj.name]
        layers = [i for i, enabled in enumerate(obj.layers) if enabled]
        mesh, source_modifiers = evaluated[obj.name]
        mesh.use_auto_smooth = False
        old_materials = list(mesh.materials)
        uv = next((layer for layer in mesh.uv_textures if layer.active_render), None)
        chosen_materials = []
        assignments = []
        for polygon in mesh.polygons:
            material = old_materials[polygon.material_index] if polygon.material_index < len(old_materials) else None
            image = uv.data[polygon.index].image if uv and material and material.use_face_texture else None
            slot = simple_slot(material)
            uv_name = uv.name if uv else ''
            if slot:
                image = slot.texture.image
                uv_name = slot.uv_layer or uv_name
                assert uv_name in mesh.uv_layers, 'Material slot references a missing UV layer'
            converted = migrated_material(material, image, uv_name)
            if converted not in chosen_materials:
                chosen_materials.append(converted)
            assignments.append(chosen_materials.index(converted))
        mesh.materials.clear()
        for material in chosen_materials:
            mesh.materials.append(material)
        for polygon, index in zip(mesh.polygons, assignments):
            polygon.material_index = index
        obj.data = mesh
        obj.animation_data_clear()
        for modifier in list(obj.modifiers):
            obj.modifiers.remove(modifier)
        for constraint in list(obj.constraints):
            obj.constraints.remove(constraint)
        obj.parent = None
        positions = [tuple(world * v.co) for v in mesh.vertices]
        finite = all(math.isfinite(value) for point in positions for value in point)
        bounds = [[min(p[i] for p in positions) for i in range(3)],
                  [max(p[i] for p in positions) for i in range(3)]] if finite and positions else None
        # Bake the frozen source-world pose into vertices. Identity transforms
        # avoid legacy parent-inverse/delta-transform reinterpretation on load.
        mesh.transform(world)
        obj.delta_location = (0, 0, 0)
        obj.delta_rotation_euler = (0, 0, 0)
        obj.delta_rotation_quaternion = (1, 0, 0, 0)
        obj.delta_scale = (1, 1, 1)
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_world = Matrix.Identity(4)
        total += len(mesh.vertices)
        assert total < 10000000
        object_records.append(dict(name=obj.name, source_layers=layers, source_modifiers=source_modifiers,
                                   vertices=len(mesh.vertices), polygons=len(mesh.polygons), geometry_finite=finite, bounds_source_units=bounds,
                                   original_world_matrix=[list(row) for row in world],
                                   materials=[m.name for m in chosen_materials]))
    for obj in source_objects:
        if obj.type != 'MESH':
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination), check_existing=False)
    assert sha(original) == source['sha256']
    record = dict(passed=True, title=receipt['rights']['title'], source=source,
                  derived=dict(file=destination.relative_to(ROOT).as_posix(), sha256=sha(destination)),
                  bridge_sha256=script_hash, source_frame=scene.frame_current,
                  objects=object_records, materials=material_records, images=image_records, missing_images=missing,
                  source_files_modified=False, runtime_admitted=False,
                  limitations=['Original material parameters and UV image bindings retained; physically calibrated PBR remains separate.',
                               'Source saved frame and evaluated modifiers frozen; flight/rotor configurations require explicit selections.',
                               'Texture alpha masks, unusual UV layouts and nonfinite source geometry require review.'])
    cache.write_text(json.dumps(record, indent=2) + '\n')
    return record, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--intake', type=Path, default=ROOT / 'reports/blendswap_intake.json')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/blendswap_material_migration.json')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    intake = json.loads(args.intake.read_text())
    assert intake['passed'] and bpy.app.version[:2] == (2, 79)
    assert not bpy.context.user_preferences.system.use_scripts_auto_execute
    results = []
    errors = []
    cached = 0
    for receipt in intake['results']:
        for source in receipt['blend_files']:
            try:
                record, cache_hit = migrate(receipt, source)
                results.append(record)
                cached += int(cache_hit)
                print('MATERIAL_MIGRATED ' + receipt['rights']['title'] + ' missing=' + str(len(record['missing_images'])), flush=True)
            except Exception:
                import traceback
                errors.append(dict(source=source, title=receipt['rights']['title'], error=traceback.format_exc()))
                print('MATERIAL_REVIEW_NEEDED ' + receipt['rights']['title'], flush=True)
    args.report.write_text(json.dumps(dict(passed=not errors, complete=True, cached_files=cached, results=results, errors=errors), indent=2) + '\n')
    print('TRUTHTRACKS_LEGACY_MATERIAL_MIGRATION_COMPLETE ' + str(len(results)) + ' errors=' + str(len(errors)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        error = traceback.format_exc()
        (ROOT / 'Saved/Logs/blendswap_material_migration_error.txt').write_text(error)
        print(error, flush=True)
        raise
