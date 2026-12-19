"""MIT. Unreal editor-python import of traffic v2 vehicles (run by tools/run_import_vehicles_v2.py inside ue_lock).

Reads Saved/AssetStaging/vehicles_v2/<Id>/manifest.json for every id in TT_VEHICLES_V2_IDS (comma list), creates the
shared v2 master materials once (/Game/Vehicles/V2/Materials, parameterised: base colour/tint, metal-rough, normal,
paint with texel paint mask, emissive lamp, translucent glass), imports textures, creates one material
instance per FBX slot, imports Body/WheelFront/WheelRear FBX into /Game/Vehicles/Shared/<Id>/Meshes (Nanite off),
binds instances by imported slot name and writes Saved/AssetStaging/vehicles_v2/<Id>/unreal_import.json with mesh paths,
bounds (cm) and per-slot material readback. The native catalog loader hash-checks manifest.json and unreal_import.json.
"""
import hashlib
import json
import os
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
STAGE = ROOT / 'Saved/AssetStaging/vehicles_v2'
SHARED = STAGE / '_shared'
assets = unreal.EditorAssetLibrary
edit = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
MAT_DIR = '/Game/Vehicles/V2/Materials'
TEX_DIR = '/Game/Vehicles/V2/Textures'
MASTER_VERSION = 'v1'
LUM = (0.2126, 0.7152, 0.0722)
LAMP_COLOURS = {'head': (1.0, .93, .82), 'tail': (1.0, .02, .01), 'brake': (1.0, .02, .01), 'indicator': (1.0, .32, 0.0), 'reverse': (1.0, 1.0, 1.0),
                'beacon_red': (1.0, .02, .01), 'beacon_blue': (.03, .12, 1.0)}   # vehicles v4 emergency light bars


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(asset):
    for _ in range(4):
        try:
            if assets.save_loaded_asset(asset, only_if_is_dirty=False):
                return
        except Exception:
            pass
    raise RuntimeError('save failed ' + asset.get_path_name())


def import_texture(file, folder, name, kind):
    """kind: srgb | linear | normal | mask"""
    path = folder + '/' + name
    tex = assets.load_asset(path) if assets.does_asset_exist(path) else None
    if not tex:
        task = unreal.AssetImportTask(); task.filename = str(file); task.destination_path = folder; task.destination_name = name
        task.automated = True; task.save = False; task.replace_existing = True
        tools.import_asset_tasks([task]); tex = assets.load_asset(path)
    assert tex, path
    tex.set_editor_property('srgb', kind == 'srgb')
    if kind == 'normal':
        tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_NORMALMAP)
        tex.set_editor_property('flip_green_channel', True)  # glTF normals are OpenGL (+Y up); Unreal uses DirectX
    else:
        tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_DEFAULT)
    tex.set_editor_property('max_texture_size', 2048)
    save(tex)
    return tex


def defaults():
    d = {}
    for key, file, kind in (('white', 'white.png', 'srgb'), ('white_linear', 'white.png', 'linear'), ('normal', 'flat_normal.png', 'normal')):
        d[key] = import_texture(SHARED / file, TEX_DIR, 'T_VehV2_Default_' + key, kind)
    return d


class Graph:
    def __init__(self, mat):
        self.mat = mat; self.y = 0

    def node(self, cls, **props):
        n = edit.create_material_expression(self.mat, cls, -600, self.y); self.y += 140
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    def link(self, a, out, b, inp):
        assert edit.connect_material_expressions(a, out, b, inp), (a, out, b, inp)

    def prop(self, a, out, p):
        assert edit.connect_material_property(a, out, p), (a, out, p)

    def tex(self, name, texture, sampler):
        return self.node(unreal.MaterialExpressionTextureSampleParameter2D, parameter_name=name, texture=texture, sampler_type=sampler)

    def vec(self, name, value):
        return self.node(unreal.MaterialExpressionVectorParameter, parameter_name=name, default_value=unreal.LinearColor(*value))

    def scalar(self, name, value):
        return self.node(unreal.MaterialExpressionScalarParameter, parameter_name=name, default_value=value)

    def mul(self, a, ao, b, bo):
        m = self.node(unreal.MaterialExpressionMultiply); self.link(a, ao, m, 'A'); self.link(b, bo, m, 'B'); return m


# Vehicles are drawn as static-mesh components and as (H)ISM instances (street furniture parked two-wheelers, any
# instanced reuse); -game cannot set a missing usage flag (default material). tools/check_vehicle_material_usage_v1.py asserts it.
USAGES = (unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES,)


def ensure_usage(mat):
    missing = [u for u in USAGES if not edit.has_material_usage(mat, u)]
    for usage in missing:
        edit.set_base_material_usage(mat, usage, True)
    if missing:
        edit.recompile_material(mat); save(mat)
    return mat


def build_master(kind, two_sided, d):
    name = f'M_VehV2_{kind}_{"TwoSided" if two_sided else "OneSided"}_{MASTER_VERSION}'
    path = MAT_DIR + '/' + name
    if assets.does_asset_exist(path):
        return ensure_usage(assets.load_asset(path))
    mat = tools.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property('two_sided', two_sided)
    for usage in USAGES:
        edit.set_base_material_usage(mat, usage, True)
    g = Graph(mat)
    S = unreal.MaterialSamplerType
    P = unreal.MaterialProperty
    if kind == 'Glass':
        mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property('translucency_lighting_mode', unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    elif kind == 'Masked':
        mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    tex = g.tex('BaseColorTex', d['white'], S.SAMPLERTYPE_COLOR)
    tint = g.vec('BaseTint', (1, 1, 1, 1))
    base = g.mul(tex, 'RGB', tint, '')
    rm = g.tex('RMTex', d['white_linear'], S.SAMPLERTYPE_LINEAR_COLOR)
    metal = g.mul(rm, 'B', g.scalar('Metallic', 0.), '')
    rough = g.mul(rm, 'G', g.scalar('Roughness', .5), '')
    g.prop(metal, '', P.MP_METALLIC); g.prop(rough, '', P.MP_ROUGHNESS)
    spec = g.node(unreal.MaterialExpressionConstant, r=.5); g.prop(spec, '', P.MP_SPECULAR)
    if kind != 'Glass':
        nrm = g.tex('NormalTex', d['normal'], S.SAMPLERTYPE_NORMAL); g.prop(nrm, 'RGB', P.MP_NORMAL)
    if kind == 'Paint':
        lumw = g.node(unreal.MaterialExpressionConstant3Vector, constant=unreal.LinearColor(*LUM, 1))
        dot = g.node(unreal.MaterialExpressionDotProduct); g.link(base, '', dot, 'A'); g.link(lumw, '', dot, 'B')
        div = g.node(unreal.MaterialExpressionDivide); g.link(dot, '', div, 'A'); g.link(g.scalar('PaintRefLum', .3), '', div, 'B')
        detail = g.node(unreal.MaterialExpressionMin, const_b=1.6); g.link(div, '', detail, 'A')
        painted = g.mul(g.vec('PaintColor', (.5, .5, .5, 1)), '', detail, '')
        mask = g.tex('PaintMaskTex', d['white_linear'], S.SAMPLERTYPE_LINEAR_COLOR)
        alpha = g.mul(mask, 'R', g.scalar('PaintAmount', 0.), '')
        lerp = g.node(unreal.MaterialExpressionLinearInterpolate); g.link(base, '', lerp, 'A'); g.link(painted, '', lerp, 'B'); g.link(alpha, '', lerp, 'Alpha')
        g.prop(lerp, '', P.MP_BASE_COLOR)
    else:
        g.prop(base, '', P.MP_BASE_COLOR)
    if kind == 'Lamp':
        lumw = g.node(unreal.MaterialExpressionConstant3Vector, constant=unreal.LinearColor(*LUM, 1))
        dot = g.node(unreal.MaterialExpressionDotProduct); g.link(base, '', dot, 'A'); g.link(lumw, '', dot, 'B')
        k = g.node(unreal.MaterialExpressionMultiply, const_b=3.); g.link(dot, '', k, 'A')
        sat = g.node(unreal.MaterialExpressionMin, const_b=1.); g.link(k, '', sat, 'A')
        lift = g.node(unreal.MaterialExpressionAdd, const_b=.6); g.link(sat, '', lift, 'A')  # 0.6..1.6 texture modulation
        e = g.mul(g.vec('LampColor', (1, 1, 1, 1)), '', g.scalar('LampRadiance', 0.), '')
        e2 = g.mul(e, '', lift, '')
        g.prop(e2, '', P.MP_EMISSIVE_COLOR)
    if kind == 'Masked':
        op = g.mul(tex, 'A', tint, 'A'); g.prop(op, '', P.MP_OPACITY_MASK)
    if kind == 'Glass':
        op = g.mul(g.scalar('Opacity', .4), '', tex, 'A'); g.prop(op, '', P.MP_OPACITY)
    edit.recompile_material(mat); save(mat)
    return mat


def texture_for(spec_tex, folder, kind):
    if not spec_tex:
        return None
    file = ROOT / spec_tex['file']; assert sha(file) == spec_tex['sha256']
    return import_texture(file, folder, f'T_{spec_tex["sha256"][:16]}_{kind}', kind)


def make_instance(id_, base, slot_name, sl, d, masters):
    spec = sl['spec']; role = sl['role']
    alpha = spec.get('alpha_mode', 'OPAQUE')
    two = bool(spec.get('double_sided'))
    paint = spec.get('paint') if role == 'paint' and not (spec.get('paint') or {}).get('disabled_reason') else None
    if role == 'glass':
        kind, two = 'Glass', True
    elif role in LAMP_COLOURS:
        kind = 'Lamp'
    elif paint:
        kind = 'Paint'
    elif alpha == 'MASK' or (alpha == 'BLEND' and spec.get('base_color_texture')):
        kind, two = 'Masked', True
    else:
        kind = 'Opaque'
    parent = masters[(kind, two)]
    name = 'MI_' + slot_name
    path = base + '/Materials/' + name
    mi = assets.load_asset(path) if assets.does_asset_exist(path) else tools.create_asset(name, base + '/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    edit.set_material_instance_parent(mi, parent)
    tfolder = base + '/Textures'
    bc = texture_for(spec.get('base_color_texture'), tfolder, 'srgb')
    if bc:
        edit.set_material_instance_texture_parameter_value(mi, 'BaseColorTex', bc)
    c = spec['base_color']
    edit.set_material_instance_vector_parameter_value(mi, 'BaseTint', unreal.LinearColor(c[0], c[1], c[2], c[3] if len(c) > 3 else 1))
    edit.set_material_instance_scalar_parameter_value(mi, 'Metallic', float(min(1, max(0, spec.get('metallic', 0)))))
    edit.set_material_instance_scalar_parameter_value(mi, 'Roughness', float(min(1, max(.04, spec.get('roughness', .5)))))
    rm = texture_for(spec.get('metallic_roughness_texture'), tfolder, 'linear')
    if rm:
        edit.set_material_instance_texture_parameter_value(mi, 'RMTex', rm)
    if kind != 'Glass':
        n = texture_for(spec.get('normal_texture'), tfolder, 'normal')
        if n:
            edit.set_material_instance_texture_parameter_value(mi, 'NormalTex', n)
    record = dict(slot_name=slot_name, role=role, kind=kind, two_sided=two, parent=parent.get_path_name())
    if kind == 'Glass':
        opacity = min(.85, max(.25, c[3] if len(c) > 3 else .4))
        edit.set_material_instance_scalar_parameter_value(mi, 'Opacity', opacity); record['opacity'] = opacity
    if kind == 'Paint':
        ref = paint['reference_linear']
        edit.set_material_instance_vector_parameter_value(mi, 'PaintColor', unreal.LinearColor(ref[0], ref[1], ref[2], 1))
        edit.set_material_instance_scalar_parameter_value(mi, 'PaintRefLum', max(.02, paint['reference_luminance']))
        edit.set_material_instance_scalar_parameter_value(mi, 'PaintAmount', 0.)
        if paint.get('mask'):
            mk = texture_for(paint['mask'], tfolder, 'mask')
            edit.set_material_instance_texture_parameter_value(mi, 'PaintMaskTex', mk)
        record.update(paint_reference_linear=ref, paint_reference_luminance=max(.02, paint['reference_luminance']), paint_mask=bool(paint.get('mask')))
    if kind == 'Lamp':
        lc = LAMP_COLOURS[role]
        edit.set_material_instance_vector_parameter_value(mi, 'LampColor', unreal.LinearColor(*lc, 1))
        edit.set_material_instance_scalar_parameter_value(mi, 'LampRadiance', 0.)
        record['lamp_colour'] = lc
    save(mi)
    record['material'] = mi.get_path_name()
    return mi, record


def import_mesh(id_, base, part_name, part, instances):
    file = ROOT / part['file']; assert sha(file) == part['sha256']
    name = f'SM_{id_}_{part_name}_{part["sha256"][:16]}'
    task = unreal.AssetImportTask(); task.filename = str(file); task.destination_path = base + '/Meshes'; task.destination_name = name
    task.automated = True; task.replace_existing = True; task.save = False
    options = unreal.FbxImportUI(); options.import_mesh = True; options.import_materials = False; options.import_textures = False
    options.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
    options.static_mesh_import_data.combine_meshes = True; options.static_mesh_import_data.generate_lightmap_u_vs = False
    options.static_mesh_import_data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    task.options = options; tools.import_asset_tasks([task])
    mesh = assets.load_asset(base + '/Meshes/' + name); assert mesh, name
    nanite = mesh.get_editor_property('nanite_settings'); nanite.set_editor_property('enabled', False); mesh.set_editor_property('nanite_settings', nanite)
    slots = [s.copy() for s in mesh.get_editor_property('static_materials')]
    for s in slots:
        key = str(s.get_editor_property('imported_material_slot_name'))
        assert key in instances, (name, key, list(instances))
        s.set_editor_property('material_interface', instances[key])
    mesh.set_editor_property('static_materials', slots)
    save(mesh)
    readback = []
    for i, s in enumerate(mesh.get_editor_property('static_materials')):
        readback.append(dict(index=i, imported_material_slot_name=str(s.get_editor_property('imported_material_slot_name')),
                             material=s.get_editor_property('material_interface').get_path_name()))
    bounds = mesh.get_bounding_box()
    lo, hi = bounds.min.to_tuple(), bounds.max.to_tuple()
    exp = part['bounds_local_m']
    expected_lo = [exp[0][0] * 100, -exp[1][1] * 100, exp[0][2] * 100]; expected_hi = [exp[1][0] * 100, -exp[0][1] * 100, exp[1][2] * 100]
    err = max(max(abs(a - b) for a, b in zip(lo, expected_lo)), max(abs(a - b) for a, b in zip(hi, expected_hi))) / 100
    return dict(path=mesh.get_path_name(), file=part['file'], sha256=part['sha256'], bounds_min_cm=list(lo), bounds_max_cm=list(hi),
                import_bound_error_m=err, static_material_readback=readback, nanite=False)


def run_one(id_, d, masters):
    folder = STAGE / id_; manifest = json.loads((folder / 'manifest.json').read_bytes())
    base = '/Game/Vehicles/Shared/' + id_
    instances, records = {}, []
    for slot_name, sl in list(manifest['body_slots'].items()) + list(manifest['wheel_slots'].items()):
        mi, rec = make_instance(id_, base, slot_name, sl, d, masters); instances[slot_name] = mi; records.append(rec)
    parts = {k: import_mesh(id_, base, k, p, instances) for k, p in manifest['parts'].items()}
    err = max(p['import_bound_error_m'] for p in parts.values())
    result = dict(schema='truthtracks_vehicle_v2_unreal_import_v1', id=id_, manifest_sha256=sha(folder / 'manifest.json'), parts=parts,
                  materials=records, maximum_import_bound_error_m=err, passed=err < .002, master_version=MASTER_VERSION,
                  engine=unreal.SystemLibrary.get_engine_version())
    (folder / 'unreal_import.json').write_text(json.dumps(result, indent=1) + '\n')
    unreal.log(f'TT_VEHICLE_V2_IMPORTED {id_} passed={result["passed"]} err={err:.5f}')
    return result['passed']


def main():
    d = defaults()
    masters = {(k, t): build_master(k, t, d) for k in ('Opaque', 'Masked', 'Paint', 'Lamp') for t in (False, True)}
    masters[('Glass', True)] = build_master('Glass', True, d)
    unreal.TruthAuthoringLibrary.finish_authoring_compilation() if hasattr(unreal, 'TruthAuthoringLibrary') else None
    ids = [i for i in os.environ.get('TT_VEHICLES_V2_IDS', '').split(',') if i]
    ok = True
    for id_ in ids:
        try:
            ok = run_one(id_, d, masters) and ok
        except Exception:
            unreal.log_error('TT_VEHICLE_V2_FAILED ' + id_ + '\n' + traceback.format_exc()); ok = False
    unreal.log('TT_VEHICLE_V2_IMPORT_DONE ok=' + str(ok))


main()
