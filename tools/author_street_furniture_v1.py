"""MIT. UE entry: import street furniture v1 meshes / atlases and author their materials under /Game/StreetFurnitureV1.

Run via tools/run_author_street_furniture_v1.py (wrapped in tools/ue_lock.py). Inputs (original procedural work):
Saved/AssetStaging/street_furniture_v1/SM_SF_*.fbx (tools/street_furniture_v1_blender.py) and T_SF_Signs.png /
T_SF_Glyphs.png (tools/street_furniture_atlas_v1.py). Materials:
  M_SF_Base   opaque; Color, or PerInstanceCustomData 0-2 (Slot 0) / 3-5 (Slot 1) when UseInstance = 1; Roughness, Metallic;
              world-noise brightness variation and ground grime (the per-instance colour stays the regional prior colour)
  M_SF_Face   sign atlas cell = PerInstanceCustomData 6 (8 x 8 grid); retroreflective emissive = base x RetroGain x Night
  M_SF_Glyph  pseudo-glyph atlas cell = CD 6 (4 x 16 grid); background CD 0-2, glyphs CD 3-5 (atlas alpha)
  M_SF_Glass  translucent glazing (bus shelters, newspaper boxes, meters, vending) - those meshes are not Nanite
  M_SF_Panel  lit advertising / vending front: CD 3-5 tinted procedural pattern, Emissive (cd/m2-scale) parameter
Writes data/assets/street_furniture_v1/street_furniture_assets_v1.json (mesh paths, slots, bounds, source hashes).
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/StreetFurnitureV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/street_furniture_v1')
NOT_NANITE = {'shelter', 'newsbox', 'meter_single', 'vending'}

NOISE = r'''
#define SF_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define SF_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define SF_VN(qq) (lerp(lerp(SF_H2(floor(qq)), SF_H2(floor(qq) + float2(1, 0)), SF_S(frac(qq)).x), lerp(SF_H2(floor(qq) + float2(0, 1)), SF_H2(floor(qq) + float2(1, 1)), SF_S(frac(qq)).x), SF_S(frac(qq)).y))
'''


def make(name):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    return TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())


class G:
    def __init__(self, mat):
        self.mat = mat

    def node(self, kind, **kw):
        n = EDIT.create_material_expression(self.mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n

    def link(self, a, out, b, inp):
        assert EDIT.connect_material_expressions(a, out, b, inp), (out, inp)

    def custom(self, code, inputs, otype='CMOT_FLOAT3', outputs=(), desc='SF'):
        c = self.node('Custom', output_type=getattr(unreal.CustomMaterialOutputType, otype), description=desc, code=code)
        ins = []
        for nm in inputs:
            it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
        c.set_editor_property('inputs', ins)
        outs = []
        for nm, typ in outputs:
            o = unreal.CustomOutput(); o.set_editor_property('output_name', nm)
            o.set_editor_property('output_type', getattr(unreal.CustomMaterialOutputType, typ)); outs.append(o)
        c.set_editor_property('additional_outputs', outs)
        return c

    def scalar(self, name, v):
        return self.node('ScalarParameter', parameter_name=name, default_value=v)

    def vector(self, name, c):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*c, 1))

    def cd(self, i, default=(.5, .5, .5)):
        return self.node('PerInstanceCustomData3Vector', data_index=i, const_default_value=unreal.LinearColor(*default, 1))

    def cd1(self, i, default=0.):
        return self.node('PerInstanceCustomData', data_index=i, const_default_value=default)

    def world(self):
        return self.node('WorldPosition')

    def finish(self, base, rough, metal=None, emissive=None, opacity=None, spec=None):
        EDIT.connect_material_property(base[0], base[1], unreal.MaterialProperty.MP_BASE_COLOR)
        EDIT.connect_material_property(rough[0], rough[1], unreal.MaterialProperty.MP_ROUGHNESS)
        if metal is not None:
            EDIT.connect_material_property(metal[0], metal[1], unreal.MaterialProperty.MP_METALLIC)
        if emissive is not None:
            EDIT.connect_material_property(emissive[0], emissive[1], unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        if opacity is not None:
            EDIT.connect_material_property(opacity[0], opacity[1], unreal.MaterialProperty.MP_OPACITY)
        if spec is not None:
            EDIT.connect_material_property(spec[0], spec[1], unreal.MaterialProperty.MP_SPECULAR)
        EDIT.layout_material_expressions(self.mat); EDIT.recompile_material(self.mat); assert ASSETS.save_loaded_asset(self.mat)


def usage(mat):
    for u in (unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_NANITE):
        try:
            EDIT.set_material_usage(mat, u)
        except Exception:
            pass
    mat.set_editor_property('used_with_instanced_static_meshes', True)
    try:
        mat.set_editor_property('used_with_nanite', True)
    except Exception:
        pass


def base_material():
    g = G(make('M_SF_Base')); usage(g.mat)
    c = g.custom(NOISE + r'''
float3 c = lerp(Col, lerp(A, B, saturate(Slot)), saturate(Use));
float n = SF_VN(P.xy / 70.0) * 0.6 + SF_VN(P.xy / 23.0 + P.z / 31.0) * 0.4;      // cm world units
c *= 0.9 + 0.2 * n;
float g = saturate(1.0 - (P.z - O.z) / 45.0) * Grime * (0.6 + 0.4 * SF_VN(P.xy / 9.0));   // ground splash / dirt band
c = lerp(c, c * 0.55 + float3(0.035, 0.03, 0.025), g);
R = saturate(Rough + 0.15 * g);
return max(c, 0.0);
''', ['Col', 'A', 'B', 'Use', 'Slot', 'P', 'O', 'Grime', 'Rough'], outputs=[('R', 'CMOT_FLOAT1')], desc='SFBase')
    for src, nm in ((g.vector('Color', (.5, .5, .5)), 'Col'), (g.cd(0), 'A'), (g.cd(3, (.2, .2, .2)), 'B'), (g.scalar('UseInstance', 0.), 'Use'),
                    (g.scalar('Slot', 0.), 'Slot'), (g.world(), 'P'), (g.node('ObjectPositionWS'), 'O'), (g.scalar('Grime', .5), 'Grime'),
                    (g.scalar('Roughness', .5), 'Rough')):
        g.link(src, '', c, nm)
    g.finish((c, ''), (c, 'R'), (g.scalar('Metallic', 0.), ''))
    return g.mat


def atlas_material(name, tex, cols, rows, glyph):
    g = G(make(name)); usage(g.mat)
    uv = g.custom(r'''
float cidx = floor(Cell + 0.5);
float col = fmod(cidx, Cols); float row = floor(cidx / Cols);
float2 t = saturate(UV);
t = lerp(float2(0.004, 0.004), float2(0.996, 0.996), t);                // stay inside the cell
return float2((t.x + col) / Cols, (t.y + row) / Rows);
''', ['UV', 'Cell', 'Cols', 'Rows'], otype='CMOT_FLOAT2', desc='SFAtlasUV')
    for src, nm in ((g.node('TextureCoordinate', coordinate_index=0), 'UV'), (g.cd1(6), 'Cell'), (g.node('Constant', r=float(cols)), 'Cols'),
                    (g.node('Constant', r=float(rows)), 'Rows')):
        g.link(src, '', uv, nm)
    t = g.node('TextureSampleParameter2D', parameter_name='Atlas', texture=tex,
               sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    g.link(uv, '', t, 'UVs')
    if glyph:
        c = g.custom(r'''
float3 c = lerp(Bg, Fg, A);
E = Fg * A * Night * Glow;
return c;''', ['Bg', 'Fg', 'A', 'Night', 'Glow'], outputs=[('E', 'CMOT_FLOAT3')], desc='SFGlyph')
        for src, pin, nm in ((g.cd(0), '', 'Bg'), (g.cd(3, (.9, .9, .9)), '', 'Fg'), (t, 'A', 'A'), (g.scalar('Night', 0.), '', 'Night'),
                             (g.scalar('Glow', 40.), '', 'Glow')):
            g.link(src, pin, c, nm)
        g.finish((c, ''), (g.scalar('Roughness', .45), ''), emissive=(c, 'E'))
    else:
        c = g.custom(r'''
float3 c = pow(saturate(T), 1.0) * 0.92;
E = c * RetroGain * Night;
return c;''', ['T', 'RetroGain', 'Night'], outputs=[('E', 'CMOT_FLOAT3')], desc='SFSignFace')
        for src, pin, nm in ((t, 'RGB', 'T'), (g.scalar('RetroGain', 6.), '', 'RetroGain'), (g.scalar('Night', 0.), '', 'Night')):
            g.link(src, pin, c, nm)
        g.finish((c, ''), (g.scalar('Roughness', .38), ''))
    return g.mat


def glass_material():
    g = G(make('M_SF_Glass'))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
    try:
        g.mat.set_editor_property('translucency_lighting_mode', unreal.TranslucencyLightingMode.TLM_SURFACE)
    except Exception:
        pass
    g.mat.set_editor_property('two_sided', True)
    g.mat.set_editor_property('used_with_instanced_static_meshes', True)
    g.finish((g.vector('Color', (.02, .03, .03)), ''), (g.scalar('Roughness', .06), ''), opacity=(g.scalar('Opacity', .2), ''),
             spec=(g.scalar('Specular', .8), ''))
    return g.mat


def panel_material():
    g = G(make('M_SF_Panel')); usage(g.mat)
    c = g.custom(NOISE + r'''
float2 q = UV * float2(6.0, 9.0);
float2 cell = floor(q); float2 f = frac(q);
float h = SF_H2(cell + Seed);
float3 tint = lerp(float3(0.9, 0.85, 0.75), Tint, 0.5) * (0.35 + 0.65 * h);
float box = step(0.08, f.x) * step(f.x, 0.92) * step(0.1, f.y) * step(f.y, 0.88);
float3 c = lerp(float3(0.85, 0.85, 0.82), tint, box);
E = c * Emit;
return c * 0.6;''', ['UV', 'Tint', 'Seed', 'Emit'], outputs=[('E', 'CMOT_FLOAT3')], desc='SFPanel')
    for src, nm in ((g.node('TextureCoordinate', coordinate_index=0), 'UV'), (g.cd(3, (.5, .5, .5)), 'Tint'), (g.node('Constant', r=3.1), 'Seed'),
                    (g.scalar('Emissive', 120.), 'Emit')):
        g.link(src, '', c, nm)
    g.finish((c, ''), (g.scalar('Roughness', .15), ''), emissive=(c, 'E'))
    return g.mat


def mi(name, parent, scalars=None, vectors=None, textures=None):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    m = TOOLS.create_asset(name, BASE, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    m.set_editor_property('parent', parent)
    for k, v in (scalars or {}).items():
        EDIT.set_material_instance_scalar_parameter_value(m, k, v)
    for k, v in (vectors or {}).items():
        EDIT.set_material_instance_vector_parameter_value(m, k, unreal.LinearColor(*v, 1))
    for k, v in (textures or {}).items():
        EDIT.set_material_instance_texture_parameter_value(m, k, v)
    assert ASSETS.save_loaded_asset(m)
    return m


def import_texture(name):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    task = unreal.AssetImportTask(); task.filename = os.path.join(SRC, name + '.png'); task.destination_path = BASE
    task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
    TOOLS.import_asset_tasks([task])
    t = ASSETS.load_asset(path); assert t, 'texture import failed ' + name
    t.set_editor_property('srgb', True)
    t.set_editor_property('lod_group', unreal.TextureGroup.TEXTUREGROUP_WORLD)
    assert ASSETS.save_loaded_asset(t)
    return t


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def import_meshes(slot_mi):
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_SF_') and f.endswith('.fbx')):
            continue
        name = f[:-4]; short = name[6:]
        path = f'{BASE}/{name}'
        if ASSETS.does_asset_exist(path):
            ASSETS.delete_asset(path)
        task = unreal.AssetImportTask(); task.filename = os.path.join(SRC, f); task.destination_path = BASE
        task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
        opt = unreal.FbxImportUI(); opt.import_mesh = True; opt.import_materials = False; opt.import_textures = False
        opt.import_as_skeletal = False; opt.static_mesh_import_data.combine_meshes = True
        opt.static_mesh_import_data.generate_lightmap_u_vs = False; opt.static_mesh_import_data.auto_generate_collision = False
        opt.static_mesh_import_data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        task.options = opt; TOOLS.import_asset_tasks([task])
        mesh = ASSETS.load_asset(path); assert mesh, 'import failed ' + name
        slots = []
        for i, sm in enumerate(mesh.static_materials):
            sn = str(sm.material_slot_name).split('.')[0]
            sn = sn[:-5] if sn.endswith('_skin') else sn
            key = next((k for k in slot_mi if sn == k or sn.startswith(k)), None)
            slots.append(key or sn)
            if key:
                mesh.set_material(i, slot_mi[key])
        ns = mesh.get_editor_property('nanite_settings')
        ns.set_editor_property('enabled', short not in NOT_NANITE)
        mesh.set_editor_property('nanite_settings', ns)
        assert ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounding_box()
        rows[short] = dict(mesh=f'{path}.{name}', slots=slots, nanite=short not in NOT_NANITE, fbx_sha256=sha(os.path.join(SRC, f)),
                           bounds_cm=[[b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]])
        unreal.log(f'TRUTHTRACKS_SF_MESH {short} slots={slots} min={b.min} max={b.max}')
    return rows


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    signs = import_texture('T_SF_Signs'); glyphs = import_texture('T_SF_Glyphs')
    mb = base_material(); face = atlas_material('M_SF_Face', signs, 8, 8, False); glyph = atlas_material('M_SF_Glyph', glyphs, 4, 16, True)
    glass = glass_material(); panel = panel_material()
    slot_mi = {
        'main': mi('MI_SF_Main', mb, dict(UseInstance=1., Slot=0., Roughness=.5, Metallic=.15, Grime=.6)),
        'trim': mi('MI_SF_Trim', mb, dict(UseInstance=1., Slot=1., Roughness=.42, Metallic=.35, Grime=.3)),
        'galv': mi('MI_SF_Galv', mb, dict(Roughness=.38, Metallic=1., Grime=.4), dict(Color=(.45, .46, .47))),
        'iron': mi('MI_SF_Iron', mb, dict(Roughness=.6, Metallic=.55, Grime=.2), dict(Color=(.04, .038, .036))),
        'concrete': mi('MI_SF_Concrete', mb, dict(Roughness=.92, Metallic=0., Grime=.6), dict(Color=(.36, .35, .33))),
        'rubber': mi('MI_SF_Rubber', mb, dict(Roughness=.85, Grime=0.), dict(Color=(.015, .015, .016))),
        'soil': mi('MI_SF_Soil', mb, dict(Roughness=1., Grime=0.), dict(Color=(.05, .036, .025))),
        'plant': mi('MI_SF_Plant', mb, dict(Roughness=.75, Grime=0.), dict(Color=(.035, .085, .022))),
        'reflector': mi('MI_SF_Reflector', mb, dict(Roughness=.3, Grime=0.), dict(Color=(.7, .7, .66))),
        'face': mi('MI_SF_Face', face), 'glyph': mi('MI_SF_Glyph', glyph), 'glass': mi('MI_SF_Glass', glass), 'panel': mi('MI_SF_Panel', panel),
    }
    rows = import_meshes(slot_mi)
    out = os.path.join(PROJ, 'data/assets/street_furniture_v1')
    os.makedirs(out, exist_ok=True)
    rec = dict(schema_version=1, generator='tools/author_street_furniture_v1.py', meshes=rows,
               textures={n: dict(asset=f'{BASE}/{n}.{n}', png_sha256=sha(os.path.join(SRC, n + '.png'))) for n in ('T_SF_Signs', 'T_SF_Glyphs')},
               materials={k: v.get_path_name() for k, v in slot_mi.items()},
               license='Original procedural work (MIT): meshes tools/street_furniture_v1_blender.py, faces tools/street_furniture_atlas_v1.py '
                       '(legend font DejaVu Sans Bold, Bitstream Vera licence). No third-party models, logos or brands.')
    with open(os.path.join(out, 'street_furniture_assets_v1.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    unreal.log(f'TRUTHTRACKS_STREET_FURNITURE_V1_AUTHORED meshes={len(rows)}')
except Exception:
    unreal.log_error('TRUTHTRACKS_STREET_FURNITURE_V1_FAILED ' + traceback.format_exc())
