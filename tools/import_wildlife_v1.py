"""MIT. UE entry: import the wildlife v1 assets (tools/bake_wildlife_v1_blender.py: original CC0 procedural animals, VAT) and author
M_WildlifeV1 + one material instance per model.

Run via tools/run_import_wildlife_v1.py (UnrealEditor-Cmd -run=pythonscript, wrapped in tools/ue_lock.py).
Reads   Saved/AssetStaging/wildlife_v1/bake_manifest.json
Writes  /Game/Wildlife/V1/{M_WildlifeV1, MI_Wildlife_<model>, T_Wildlife_<model>_VAT_P / _VAT_N / _BaseColor, SM_Wildlife_<model>},
        data/assets/wildlife_v1/wildlife_assets_v1.json (bake record + mesh / material paths + package hashes; read by TruthWildlife.cpp)
M_WildlifeV1 (non-Nanite instanced static meshes; Nanite would interpolate the UV1 VAT texel of collapsed vertices): World Position
Offset = local->world( lerp(lerp(VAT[A], VAT[B], t), VAT[C], w) ) with exact texel loads (UV1 = (column % 2048, column / 2048), exact
in half-float UVs; row = frame), the
previous-frame WPO uses the previous (A, B, t, C, w) -> per-vertex motion vectors. Normals from the normal VAT. Base colour =
BaseColor texture tile (per-instance variant / VariantTiles added to U) x per-instance tint.
Per-instance custom data (14 floats): 0-4 rowA, rowB, tAB, rowC, wC; 5-9 previous; 10 variant tile; 11-13 tint RGB.
"""
import hashlib
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
BASE = '/Game/Wildlife/V1'
STAGE = ROOT / 'Saved/AssetStaging/wildlife_v1'
OUT = ROOT / 'data/assets/wildlife_v1/wildlife_assets_v1.json'
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()

WPO_CODE = r'''
int2 c = int2((int)(UV.x + .5) + 2048 * (int)(1.5 - UV.y), 0);   // UV1 = (col % 2048, col / 2048); the FBX importer flips V (v' = 1 - v)
float3 p = lerp(lerp(Vat.Load(int3(c.x, (int)(A + .5) + c.y, 0)).xyz, Vat.Load(int3(c.x, (int)(B + .5) + c.y, 0)).xyz, saturate(T)),
                Vat.Load(int3(c.x, (int)(C + .5) + c.y, 0)).xyz, saturate(W));
return p;
'''
NORMAL_CODE = r'''
int2 c = int2((int)(UV.x + .5) + 2048 * (int)(1.5 - UV.y), 0);   // UV1 = (col % 2048, col / 2048); the FBX importer flips V (v' = 1 - v)
float3 n = lerp(lerp(Vat.Load(int3(c.x, (int)(A + .5) + c.y, 0)).xyz, Vat.Load(int3(c.x, (int)(B + .5) + c.y, 0)).xyz, saturate(T)),
                Vat.Load(int3(c.x, (int)(C + .5) + c.y, 0)).xyz, saturate(W)) * 2 - 1;
return n * rsqrt(max(dot(n, n), 1e-8));
'''


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def package_file(obj):
    return ROOT / 'Content' / (obj.get_path_name().split('.')[0].removeprefix('/Game/') + '.uasset')


def node(mat, cls, **kw):
    n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + cls)); assert n, cls
    for k, v in kw.items(): n.set_editor_property(k, v)
    return n


def connect(a, b, name, out=''):
    names = name if isinstance(name, (list, tuple)) else [name]
    assert any(EDIT.connect_material_expressions(a, out, b, n) for n in names), (a.get_name(), b.get_name(), name)


def custom(mat, code, inputs, out_type):
    n = node(mat, 'Custom', code=code, output_type=out_type); ins = []
    for name in inputs:
        ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
    n.set_editor_property('inputs', ins)
    return n


def import_texture(src, name, kind):
    task = unreal.AssetImportTask(); task.set_editor_property('filename', str(src)); task.set_editor_property('destination_path', BASE)
    task.set_editor_property('destination_name', name); task.set_editor_property('automated', True); task.set_editor_property('replace_existing', True)
    task.set_editor_property('save', True)
    TOOLS.import_asset_tasks([task])
    tex = ASSETS.load_asset(f'{BASE}/{name}.{name}'); assert isinstance(tex, unreal.Texture2D), (src, task.get_editor_property('imported_object_paths'))
    if kind == 'hdr':
        props = dict(srgb=False, compression_settings=unreal.TextureCompressionSettings.TC_HDR, mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS,
                     filter=unreal.TextureFilter.TF_NEAREST, never_stream=True, lod_group=unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
    elif kind == 'raw8':
        props = dict(srgb=False, compression_settings=unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP, mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS,
                     filter=unreal.TextureFilter.TF_NEAREST, never_stream=True, lod_group=unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
    else:
        props = dict(srgb=True)
    for k, v in props.items():
        tex.set_editor_property(k, v)
    try: tex.set_editor_property('virtual_texture_streaming', False)
    except Exception as e: unreal.log_warning(f'wildlife texture vt: {e}')
    assert ASSETS.save_loaded_asset(tex)
    return tex


def master():
    path = BASE + '/M_WildlifeV1'
    if ASSETS.does_asset_exist(path): ASSETS.delete_asset(path)
    mat = TOOLS.create_asset('M_WildlifeV1', BASE, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property('two_sided', False); mat.set_editor_property('tangent_space_normal', False)
    for prop, val in (('used_with_instanced_static_meshes', True), ('max_world_position_offset_displacement', 600.)):
        try: mat.set_editor_property(prop, val)
        except Exception as e: unreal.log_warning(f'wildlife material {prop}: {e}')
    placeholder_hdr = unreal.load_asset('/Engine/EngineResources/Black.Black')
    uv1 = node(mat, 'TextureCoordinate', coordinate_index=1)
    tp = node(mat, 'TextureObjectParameter', parameter_name='VAT_P', texture=placeholder_hdr)
    tn = node(mat, 'TextureObjectParameter', parameter_name='VAT_N', texture=placeholder_hdr)
    cd = lambda i: node(mat, 'PerInstanceCustomData', data_index=i, const_default_value=0.)
    F3 = unreal.CustomMaterialOutputType.CMOT_FLOAT3

    def wpo(base):
        c = custom(mat, WPO_CODE, ['Vat', 'UV', 'A', 'B', 'T', 'C', 'W'], F3)
        connect(tp, c, 'Vat'); connect(uv1, c, 'UV')
        for k, name in enumerate('ABTCW'): connect(cd(base + k), c, name)
        tr = node(mat, 'Transform', transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
                  transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
        connect(c, tr, ['', 'Input'])
        return tr
    cur, prev = wpo(0), wpo(5)
    sw = node(mat, 'PreviousFrameSwitch')
    for names, src in ((('CurrentFrame', 'Current Frame'), cur), (('PreviousFrame', 'Previous Frame'), prev)):
        if not any(EDIT.connect_material_expressions(src, '', sw, n) for n in names): raise RuntimeError('PreviousFrameSwitch input ' + names[0])
    EDIT.connect_material_property(sw, '', unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    nc = custom(mat, NORMAL_CODE, ['Vat', 'UV', 'A', 'B', 'T', 'C', 'W'], F3)
    connect(tn, nc, 'Vat'); connect(uv1, nc, 'UV')
    for k, name in enumerate('ABTCW'): connect(cd(k), nc, name)
    ntr = node(mat, 'Transform', transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
               transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
    connect(nc, ntr, ['', 'Input'])
    vi = node(mat, 'VertexInterpolator'); connect(ntr, vi, ['VS', '', 'Input'])
    nrm = node(mat, 'Normalize'); connect(vi, nrm, ['', 'VectorInput'])
    EDIT.connect_material_property(nrm, '', unreal.MaterialProperty.MP_NORMAL)
    # base colour: variant tile offset on U, x tint
    uv0 = node(mat, 'TextureCoordinate', coordinate_index=0)
    tiles = node(mat, 'ScalarParameter', parameter_name='VariantTiles', default_value=1.)
    off = node(mat, 'Divide'); connect(cd(10), off, 'A'); connect(tiles, off, 'B')
    zero = node(mat, 'Constant', r=0.)
    offv = node(mat, 'AppendVector'); connect(off, offv, 'A'); connect(zero, offv, 'B')
    uv = node(mat, 'Add'); connect(uv0, uv, 'A'); connect(offv, uv, 'B')
    bc = node(mat, 'TextureSampleParameter2D', parameter_name='BaseColor', texture=unreal.load_asset('/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'))
    connect(uv, bc, ['UVs', 'Coordinates'])
    tint = node(mat, 'PerInstanceCustomData3Vector', data_index=11, const_default_value=unreal.LinearColor(1, 1, 1, 1))
    mul = node(mat, 'Multiply'); connect(bc, mul, 'A', 'RGB'); connect(tint, mul, 'B')
    EDIT.connect_material_property(mul, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(node(mat, 'ScalarParameter', parameter_name='Roughness', default_value=.82), '', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(node(mat, 'ScalarParameter', parameter_name='Specular', default_value=.3), '', unreal.MaterialProperty.MP_SPECULAR)
    EDIT.layout_material_expressions(mat); EDIT.recompile_material(mat); assert ASSETS.save_loaded_asset(mat)
    return mat


def instance(parent, model, vat_p, vat_n, base, tiles, bird):
    path = f'{BASE}/MI_Wildlife_{model}'
    if ASSETS.does_asset_exist(path): ASSETS.delete_asset(path)
    mi = TOOLS.create_asset(f'MI_Wildlife_{model}', BASE, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    EDIT.set_material_instance_parent(mi, parent)
    EDIT.set_material_instance_texture_parameter_value(mi, 'VAT_P', vat_p)
    EDIT.set_material_instance_texture_parameter_value(mi, 'VAT_N', vat_n)
    EDIT.set_material_instance_texture_parameter_value(mi, 'BaseColor', base)
    EDIT.set_material_instance_scalar_parameter_value(mi, 'VariantTiles', float(tiles))
    EDIT.set_material_instance_scalar_parameter_value(mi, 'Roughness', .75 if bird else .85)
    EDIT.set_material_instance_scalar_parameter_value(mi, 'Specular', .35 if bird else .28)
    assert ASSETS.save_loaded_asset(mi)
    return mi


def import_mesh(fbx, name, mi, rec):
    if ASSETS.does_asset_exist(f'{BASE}/{name}'): ASSETS.delete_asset(f'{BASE}/{name}')
    options = unreal.FbxImportUI()
    options.set_editor_property('automated_import_should_detect_type', False)
    options.set_editor_property('original_import_type', unreal.FBXImportType.FBXIT_STATIC_MESH)
    options.set_editor_property('mesh_type_to_import', unreal.FBXImportType.FBXIT_STATIC_MESH)
    options.set_editor_property('import_mesh', True); options.set_editor_property('import_as_skeletal', False)
    options.set_editor_property('import_materials', False); options.set_editor_property('import_textures', False); options.set_editor_property('import_animations', False)
    data = options.get_editor_property('static_mesh_import_data')
    for k, v in dict(combine_meshes=True, generate_lightmap_u_vs=False, auto_generate_collision=False, convert_scene=True, force_front_x_axis=False,
                     convert_scene_unit=True, import_uniform_scale=1., build_nanite=False, remove_degenerates=False).items():
        try: data.set_editor_property(k, v)
        except Exception as e: unreal.log_warning(f'wildlife import option {k}: {e}')
    data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    task = unreal.AssetImportTask(); task.set_editor_property('filename', str(ROOT / fbx))
    task.set_editor_property('destination_path', BASE); task.set_editor_property('destination_name', name)
    task.set_editor_property('automated', True); task.set_editor_property('replace_existing', True); task.set_editor_property('save', True)
    task.set_editor_property('factory', unreal.FbxFactory()); task.set_editor_property('options', options)
    TOOLS.import_asset_tasks([task])
    mesh = ASSETS.load_asset(f'{BASE}/{name}.{name}')
    assert isinstance(mesh, unreal.StaticMesh), (fbx, task.get_editor_property('imported_object_paths'))
    for i in range(len(mesh.get_editor_property('static_materials'))):
        mesh.set_material(i, mi)
    try:
        subsys = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
        bs = subsys.get_lod_build_settings(mesh, 0); bs.set_editor_property('use_full_precision_u_vs', True); subsys.set_lod_build_settings(mesh, 0, bs)
    except Exception as e: unreal.log_warning(f'wildlife build settings: {e}')
    nanite = mesh.get_editor_property('nanite_settings'); nanite.set_editor_property('enabled', False); mesh.set_editor_property('nanite_settings', nanite)
    b = mesh.get_bounds(); lo = b.origin - b.box_extent; hi = b.origin + b.box_extent
    fb = rec.get('frame_bounds_cm') or []
    if fb:   # bounds cover every baked frame (wings spread, lying, grazing...)
        mn = [min(f[k] for f in fb) for k in range(3)]; mx = [max(f[k + 3] for f in fb) for k in range(3)]
        pos = unreal.Vector(max(0., mx[0] - hi.x) + 10, max(0., mx[1] - hi.y) + 10, max(0., mx[2] - hi.z) + 10)
        neg = unreal.Vector(max(0., lo.x - mn[0]) + 10, max(0., lo.y - mn[1]) + 10, max(0., lo.z - mn[2]) + 10)
        mesh.set_editor_property('positive_bounds_extension', pos); mesh.set_editor_property('negative_bounds_extension', neg)
    assert ASSETS.save_loaded_asset(mesh)
    ext = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z)
    assert ext > 3., (name, 'imported at the wrong scale', ext)
    return mesh, dict(min=[lo.x, lo.y, lo.z], max=[hi.x, hi.y, hi.z])


def main():
    bake = json.loads((STAGE / 'bake_manifest.json').read_text())
    parent = master()
    models = {}
    for key, rec in bake['models'].items():
        for k in ('fbx', 'base_color', 'vat_position', 'vat_normal'):
            assert sha(ROOT / rec[k]['file']) == rec[k]['sha256'], (key, k)
        vat_p = import_texture(ROOT / rec['vat_position']['file'], f'T_Wildlife_{key}_VAT_P', 'hdr')
        vat_n = import_texture(ROOT / rec['vat_normal']['file'], f'T_Wildlife_{key}_VAT_N', 'raw8')
        base = import_texture(ROOT / rec['base_color']['file'], f'T_Wildlife_{key}_BaseColor', 'srgb')
        mi = instance(parent, key, vat_p, vat_n, base, rec['base_color'].get('variant_tiles', 1), rec.get('body_class') == 'bird')
        mesh, bounds = import_mesh(rec['fbx']['file'], f'SM_Wildlife_{key}', mi, rec)
        mats = [dict(path=o.get_path_name(), file=package_file(o).relative_to(ROOT).as_posix(), sha256=sha(package_file(o))) for o in (mi, vat_p, vat_n, base)]
        models[key] = dict(rec, mesh=mesh.get_path_name(), material=mi.get_path_name(), package=package_file(mesh).relative_to(ROOT).as_posix(),
                           package_sha256=sha(package_file(mesh)), bounds_cm=bounds, materials=mats)
        unreal.log(f'TRUTHTRACKS_WILDLIFE_MESH {key} {bounds}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(schema='wildlife_assets_v1', license=bake.get('license', 'CC0-1.0'), author=bake.get('author'),
                                   bake=dict(file='Saved/AssetStaging/wildlife_v1/bake_manifest.json', sha256=sha(STAGE / 'bake_manifest.json'), generator=bake.get('generator')),
                                   axes=bake.get('axes'), master=dict(path=parent.get_path_name(), file=package_file(parent).relative_to(ROOT).as_posix(), sha256=sha(package_file(parent))),
                                   custom_data=['row_a', 'row_b', 't_ab', 'row_c', 'w_c', 'prev_row_a', 'prev_row_b', 'prev_t_ab', 'prev_row_c', 'prev_w_c', 'variant', 'tint_r', 'tint_g', 'tint_b'],
                                   custom_data_floats=14, models=models), indent=1) + '\n')
    unreal.log(f'TRUTHTRACKS_WILDLIFE_IMPORT_DONE models={len(models)}')


try:
    main()
except Exception:
    unreal.log_error('TRUTHTRACKS_WILDLIFE_IMPORT_FAILED ' + traceback.format_exc())
