"""MIT. UE entry: import the understory v2 CC0 plants (Poly Haven celandine_01, nettle_plant, shrub_01, shrub_03,
pine_sapling_small; prepared by tools/export_vegetation_blender.py) as Nanite meshes under /Game/Vegetation/UnderstoryV2
(mesh names carry 'understory' -> label class low_vegetation), with foliage materials that use the shrub wind
(per-instance custom data 0 phase, 1 height cm, 2 anchor cm; ShrubTime / ShrubPreviousTime / ShrubWindStrength, as
tools/import_ferns.py). Writes data/assets/understory_v2_catalog.json (mesh, native height, footprint, source, licence).
Run headless inside tools/ue_lock.py (tools/run_import_understory_v2.py)."""
import hashlib
import json
import sys
import traceback
from pathlib import Path

import unreal

root = Path(unreal.Paths.project_dir()).resolve(); sys.path.insert(0, str(root / 'tools'))
from import_vegetation import surface, assets, tools, materials  # noqa: E402

DEST = '/Game/Vegetation/UnderstoryV2'
SOURCES = ['celandine_01', 'nettle_plant', 'shrub_01', 'shrub_03', 'pine_sapling_small', 'moss_cushions_v1']
# prepared folder -> Poly Haven source (textures, provenance): moss cushions / lichen mats are built from moss_01 strands
# (tools/build_moss_cushions_v1_blender.py); they sit still (no wind) and are calibrated like the other foliage
TEXSRC = {'moss_cushions_v1': 'moss_01'}
STATIC = ('moss_01', 'lichen_01')
CAL = json.loads((root / 'data/assets/understory_v2_calibration.json').read_text())['materials']


def node(mat, kind, **props):
    v = materials.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
    for k, d in props.items():
        v.set_editor_property(k, d)
    return v


def link(a, b, pin, out=''):
    assert materials.connect_material_expressions(a, out, b, pin)


def add_wind(mat):
    """Same explicit-clock sway as the fern / shrub understory (tools/import_ferns.py)."""
    mat.set_editor_property('max_world_position_offset_displacement', 5.)
    world = node(mat, 'WorldPosition'); anchor = node(mat, 'PerInstanceCustomData', data_index=2)
    seed = node(mat, 'PerInstanceCustomData', data_index=0); height = node(mat, 'PerInstanceCustomData', data_index=1)
    strength = node(mat, 'ScalarParameter', parameter_name='ShrubWindStrength', default_value=1.)
    poses = []
    for parameter in ('ShrubTime', 'ShrubPreviousTime'):
        clock = node(mat, 'ScalarParameter', parameter_name=parameter, default_value=0.)
        wind = node(mat, 'Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,
                    code='float weight=saturate((World.z-Anchor)/max(1.,Height)); float phase=Seed*6.28318530718; float sway=.65*sin(Clock*2.3+phase)+.35*sin(Clock*4.7+phase*1.71); float a=min(5.,Height*.035)*weight*weight*sway*Strength; return float3(a*.9284767,a*.3713907,0);')
        inputs = []
        for name in ('Seed', 'Clock', 'Height', 'World', 'Anchor', 'Strength'):
            item = unreal.CustomInput(); item.set_editor_property('input_name', name); inputs.append(item)
        wind.set_editor_property('inputs', inputs)
        for value, pin in ((seed, 'Seed'), (clock, 'Clock'), (height, 'Height'), (anchor, 'Anchor'), (strength, 'Strength')):
            link(value, wind, pin)
        link(world, wind, 'World', 'XYZ'); poses.append(wind)
    previous = node(mat, 'PreviousFrameSwitch'); link(poses[0], previous, 'Current Frame'); link(poses[1], previous, 'Previous Frame')
    assert materials.connect_material_property(previous, '', unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    materials.recompile_material(mat); assert assets.save_loaded_asset(mat)
    return mat


def calibrate(mat, cal):
    """Base colour = Desaturation(texture, d) x factor; two-sided-foliage transmission = that x sss
    (data/assets/understory_v2_calibration.json, tools/understory_calibration_v1.py)."""
    tex = materials.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    des = node(mat, 'Desaturation'); link(tex, des, '', 'RGB')
    frac = node(mat, 'Constant', r=float(cal['desaturation'])); link(frac, des, 'Fraction')
    fac = node(mat, 'Constant3Vector', constant=unreal.LinearColor(*cal['factor'], 1.))
    mul = node(mat, 'Multiply'); link(des, mul, 'A'); link(fac, mul, 'B')
    assert materials.connect_material_property(mul, '', unreal.MaterialProperty.MP_BASE_COLOR)
    sss = node(mat, 'Multiply', const_b=float(cal['sss'])); link(mul, sss, 'A')
    assert materials.connect_material_property(sss, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    materials.recompile_material(mat); assert assets.save_loaded_asset(mat)


try:
    catalog = []
    for src in SOURCES:
        folder = root / 'data/assets/polyhaven' / TEXSRC.get(src, src)
        prov = json.loads((folder / 'provenance.json').read_text())
        for entry in prov['files']:
            assert hashlib.sha256((folder / entry['path']).read_bytes()).hexdigest() == entry['sha256']
        man = json.loads((root / 'data/assets/prepared' / src / 'manifest.json').read_text())
        assert hashlib.sha256(Path(man['source']).read_bytes()).hexdigest() == man['source_sha256']
        mats = {}
        for item in man['assets']:
            for mname in item['materials']:
                if mname in mats:
                    continue
                foliage = not mname.endswith('_bark')
                prefix = TEXSRC.get(src, mname) if mname in STATIC else mname
                mats[mname] = surface('understory_' + mname, folder / 'textures', prefix, foliage=foliage, reuse_textures=mname == 'lichen_01')
                if mname not in STATIC:
                    add_wind(mats[mname])
                if mname in CAL:
                    calibrate(mats[mname], CAL[mname])
        for item in man['assets']:
            name = 'SM_understory_' + item['name'].replace('_LOD0', '')
            task = unreal.AssetImportTask(); task.filename = item['file']; task.destination_path = DEST; task.destination_name = name
            task.automated = True; task.replace_existing = True; task.save = True
            opts = unreal.FbxImportUI(); opts.import_mesh = True; opts.import_materials = False; opts.import_textures = False
            opts.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
            opts.static_mesh_import_data.combine_meshes = True; opts.static_mesh_import_data.generate_lightmap_u_vs = False
            task.options = opts; tools.import_asset_tasks([task])
            mesh = assets.load_asset(DEST + '/' + name); assert mesh, name
            slots = mesh.static_materials
            for k, slot in enumerate(slots):
                sname = str(slot.material_slot_name)
                pick = next((m for n, m in mats.items() if n in sname or sname in n), list(mats.values())[min(k, len(mats) - 1)])
                mesh.set_material(k, pick)
            assert unreal.TruthAuthoringLibrary.prepare_vegetation_mesh(mesh)
            assert assets.save_loaded_asset(mesh)
            b = mesh.get_bounds()
            catalog.append({'key': item['name'].replace('_LOD0', ''), 'source_asset': src, 'mesh': mesh.get_path_name(),
                            'height_m': b.box_extent.z * .02, 'footprint_radius_m': item['footprint_radius_m'],
                            'materials': list(mats), 'license': 'CC0-1.0', 'source_url': 'https://polyhaven.com/a/' + src,
                            'source_sha256': man['source_sha256']})
    (root / 'data/assets/understory_v2_catalog.json').write_text(json.dumps(catalog, indent=1))
    unreal.log('TRUTHTRACKS_UNDERSTORY_V2_IMPORTED ' + str(len(catalog)))
except Exception:
    unreal.log_error('TRUTHTRACKS_UNDERSTORY_V2_FAILED ' + traceback.format_exc())
