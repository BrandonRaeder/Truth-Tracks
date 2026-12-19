"""MIT. UE entry: import industrial v1 meshes and author their materials under /Game/IndustrialV1.

Run via tools/run_author_industrial_v1.py (wrapped in tools/ue_lock.py). Inputs (original procedural work, MIT/CC0-equivalent):
Saved/AssetStaging/industrial_v1/SM_IND_*.fbx (tools/industrial_v1_blender.py). Materials:
  M_IND_Base   opaque, world-space normal. Color or PerInstanceCustomData 0-2 (Slot 0) / 3-5 (Slot 1) when UseInstance = 1;
               world-space patterns (independent of instance scale and UVs): 1 vertical ribs (corrugated / box-profile
               sheet, along the face's horizontal tangent), 2 horizontal ribs or plate seams (z), 3 precast / tilt-up concrete
               panel joints + formwork ties, 4 solar module cells (grid in the panel plane); world-noise brightness, rain
               streaks and a ground grime band; CD 6 = weathering (0..1, rust / dirt amount).
  M_IND_Glass  opaque glazing (greenhouses, north-light / sawtooth glazing): dark interior, white-wash haze, mullion grid.
  M_IND_Lamp   emissive panel (canopy downlights, displays, crane cab glazing): Color x Emissive.
Writes data/assets/industrial_v1/industrial_assets_v1.json (mesh paths, slots, bounds, FBX hashes).
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/IndustrialV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/industrial_v1')

NOISE = r'''
#define IND_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define IND_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define IND_VN(qq) (lerp(lerp(IND_H2(floor(qq)), IND_H2(floor(qq) + float2(1, 0)), IND_S(frac(qq)).x), lerp(IND_H2(floor(qq) + float2(0, 1)), IND_H2(floor(qq) + float2(1, 1)), IND_S(frac(qq)).x), IND_S(frac(qq)).y))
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

    def custom(self, code, inputs, otype='CMOT_FLOAT3', outputs=(), desc='IND'):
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

    def finish(self, base, rough, metal=None, emissive=None, normal=None, spec=None):
        EDIT.connect_material_property(base[0], base[1], unreal.MaterialProperty.MP_BASE_COLOR)
        EDIT.connect_material_property(rough[0], rough[1], unreal.MaterialProperty.MP_ROUGHNESS)
        if metal is not None:
            EDIT.connect_material_property(metal[0], metal[1], unreal.MaterialProperty.MP_METALLIC)
        if emissive is not None:
            EDIT.connect_material_property(emissive[0], emissive[1], unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        if normal is not None:
            EDIT.connect_material_property(normal[0], normal[1], unreal.MaterialProperty.MP_NORMAL)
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


BASE_CODE = NOISE + r'''
float3 n = normalize(Nw);
float3 up = float3(0, 0, 1);
float3 t = cross(up, n); float tl = length(t);
t = tl > 1e-4 ? t / tl : float3(1, 0, 0);
float3 b = cross(n, t);
float3 pm = P / 100.0;                                   // metres
float u = dot(pm, t), v = pm.z, w = dot(pm, b);
float3 c = lerp(Col, lerp(A, B, saturate(Slot)), saturate(Use));
float3 nn = n; float shade = 1.0; float rough = Rough; float metal = Metal;
float pid = floor(Pattern + 0.5);
if (pid == 1 && tl > 0.25) {                             // vertical ribs (trapezoid-ish box profile)
    float ph = frac(u / Pitch);
    float s = smoothstep(0.0, 0.18, ph) - smoothstep(0.42, 0.6, ph);
    float ds = (ph < 0.3 ? 1.0 : (ph < 0.6 ? -1.0 : 0.0));
    nn = normalize(n + t * (-Depth * ds * (ph < 0.18 || (ph > 0.42 && ph < 0.6) ? 1.0 : 0.0)));
    shade = 0.93 + 0.07 * s;
} else if (pid == 2 && tl > 0.25) {                      // horizontal ribs (corrugation, door slats) or plate seams
    if (Seam > 0.5) {
        float ph = frac(v / Pitch); float d = min(ph, 1 - ph) * Pitch;
        shade = lerp(0.82, 1.0, smoothstep(0.004, 0.012, d));
        nn = normalize(n - up * (d < 0.01 ? 0.25 * sign(ph - 0.5) : 0.0));
    } else {
        float ph = v / Pitch * 6.2831853;
        nn = normalize(n + up * (Depth * cos(ph)));
        shade = 0.92 + 0.08 * sin(ph);
    }
} else if (pid == 3) {                                   // precast / tilt-up concrete: vertical joints, reveal lines, form ties
    float ph = frac(u / Panel); float d = min(ph, 1 - ph) * Panel;
    float joint = tl > 0.25 ? 1 - smoothstep(0.01, 0.025, d) : 0;
    float hv = frac(v / 3.0); float rv = tl > 0.25 ? (1 - smoothstep(0.004, 0.012, min(hv, 1 - hv) * 3.0)) * 0.6 : 0;
    float2 tq = float2(u / 0.6, v / 0.6); float2 tf = frac(tq) - 0.5;
    float tie = tl > 0.25 ? (1 - smoothstep(0.02, 0.05, length(tf))) * 0.35 : 0;
    shade = 1 - 0.45 * max(joint, rv) - 0.25 * tie;
    nn = normalize(n - t * (joint * 0.5 * sign(0.5 - ph)));
    shade *= 0.93 + 0.14 * IND_VN(float2(u, v) * 0.9);
} else if (pid == 4) {                                   // solar module: cells, bus bars, module frame
    float pu = frac(u / 1.0), pw = frac(w / 1.7);
    float frame = 1 - smoothstep(0.0, 0.025, min(min(pu, 1 - pu), min(pw, 1 - pw)));
    float cu = frac(u / 0.1667), cw = frac(w / 0.1667);
    float gap = 1 - smoothstep(0.0, 0.05, min(min(cu, 1 - cu), min(cw, 1 - cw)));
    float bus = 1 - smoothstep(0.0, 0.02, abs(frac(u / 0.0555) - 0.5) - 0.48);
    float3 cell = c * (0.85 + 0.3 * IND_VN(float2(u, w) * 3.0));
    c = lerp(cell, float3(0.35, 0.37, 0.4), max(gap * 0.5, bus * 0.15));
    c = lerp(c, float3(0.55, 0.56, 0.58), frame);
    rough = lerp(Rough, 0.4, frame);
    metal = lerp(Metal, 0.8, frame);
}
float nz = IND_VN(pm.xy / 0.7) * 0.6 + IND_VN(pm.xy / 0.23 + pm.z / 0.31) * 0.4;
c *= shade * (0.9 + 0.2 * nz);
// rain streaks on vertical faces (below horizontal edges), weathering (CD 6) adds rust / dirt
float streak = tl > 0.25 ? IND_VN(float2(u * 2.3, v * 0.08)) * IND_VN(float2(u * 0.7, v * 0.3)) : 0;
float wx = saturate(Weather + 0.25 * Streaks);
c = lerp(c, c * 0.84 + float3(0.008, 0.006, 0.003), wx * streak);
float rust = saturate(Weather - 0.5) * 2 * smoothstep(0.55, 0.8, IND_VN(pm.xy * 1.7 + pm.z * 0.9));
c = lerp(c, float3(0.16, 0.07, 0.03), rust * RustK);
float gr = saturate(1.0 - (P.z - O.z) / 60.0) * Grime * (0.6 + 0.4 * IND_VN(pm.xy / 0.09));
c = lerp(c, c * 0.55 + float3(0.035, 0.03, 0.025), gr);
R = saturate(rough + 0.15 * gr + 0.25 * rust * RustK);
Mt = metal * (1 - rust * RustK);
Nout = nn;
return max(c, 0.0);
'''


def base_material():
    g = G(make('M_IND_Base')); usage(g.mat)
    g.mat.set_editor_property('tangent_space_normal', False)
    c = g.custom(BASE_CODE, ['Col', 'A', 'B', 'Use', 'Slot', 'P', 'O', 'Nw', 'Grime', 'Rough', 'Metal', 'Pattern', 'Pitch', 'Depth',
                             'Seam', 'Panel', 'Weather', 'Streaks', 'RustK'],
                 outputs=[('R', 'CMOT_FLOAT1'), ('Mt', 'CMOT_FLOAT1'), ('Nout', 'CMOT_FLOAT3')], desc='INDBase')
    for src, nm in ((g.vector('Color', (.5, .5, .5)), 'Col'), (g.cd(0), 'A'), (g.cd(3, (.2, .2, .2)), 'B'), (g.scalar('UseInstance', 0.), 'Use'),
                    (g.scalar('Slot', 0.), 'Slot'), (g.node('WorldPosition'), 'P'), (g.node('ObjectPositionWS'), 'O'),
                    (g.node('VertexNormalWS'), 'Nw'), (g.scalar('Grime', .5), 'Grime'), (g.scalar('Roughness', .5), 'Rough'),
                    (g.scalar('Metallic', 0.), 'Metal'), (g.scalar('Pattern', 0.), 'Pattern'), (g.scalar('Pitch', .2), 'Pitch'),
                    (g.scalar('Depth', .4), 'Depth'), (g.scalar('Seam', 0.), 'Seam'), (g.scalar('Panel', 7.5), 'Panel'),
                    (g.cd1(6, .3), 'Weather'), (g.scalar('Streaks', .5), 'Streaks'), (g.scalar('RustK', 0.), 'RustK')):
        g.link(src, '', c, nm)
    g.finish((c, ''), (c, 'R'), metal=(c, 'Mt'), normal=(c, 'Nout'))
    return g.mat


def glass_material():
    """Opaque glazing (greenhouses, north-light strips): dark interior + sky-reflecting specular, white-wash haze (CD 0-2
    = haze colour, CD 6 = haze amount) and a mullion grid in world space."""
    g = G(make('M_IND_Glass')); usage(g.mat)
    c = g.custom(NOISE + r'''
float3 n = normalize(Nw); float3 up = float3(0, 0, 1);
float3 t = cross(up, n); float tl = length(t); t = tl > 1e-4 ? t / tl : float3(1, 0, 0);
float3 b = cross(n, t); float3 pm = P / 100.0;
float u = dot(pm, t), w = dot(pm, b);
float pu = frac(u / Mu), pw = frac(w / Mw);
float mull = 1 - smoothstep(0.0, 0.03, min(min(pu, 1 - pu) * Mu, min(pw, 1 - pw) * Mw));
float haze = saturate(Haze) * (0.75 + 0.25 * IND_VN(pm.xy * 0.4 + pm.z));
float3 c = lerp(Dark, HazeC, haze);
c = lerp(c, MullC, mull);
R = lerp(lerp(0.05, 0.35, haze), 0.45, mull);
return c;''', ['Nw', 'P', 'Mu', 'Mw', 'Haze', 'Dark', 'HazeC', 'MullC'], outputs=[('R', 'CMOT_FLOAT1')], desc='INDGlass')
    for src, nm in ((g.node('VertexNormalWS'), 'Nw'), (g.node('WorldPosition'), 'P'), (g.scalar('MullionU', 3.2), 'Mu'),
                    (g.scalar('MullionW', 0.8), 'Mw'), (g.cd1(6, .35), 'Haze'), (g.vector('Interior', (.025, .03, .03)), 'Dark'),
                    (g.cd(0, (.75, .77, .76)), 'HazeC'), (g.vector('Mullion', (.55, .56, .57)), 'MullC')):
        g.link(src, '', c, nm)
    g.finish((c, ''), (c, 'R'), metal=(g.scalar('Metallic', 0.), ''), spec=(g.scalar('Specular', 1.), ''))
    return g.mat


def lamp_material():
    g = G(make('M_IND_Lamp')); usage(g.mat)
    col = g.vector('Color', (1., .95, .85)); e = g.scalar('Emissive', 600.)
    mul = g.node('Multiply'); g.link(col, '', mul, 'A'); g.link(e, '', mul, 'B')
    g.finish((g.vector('Base', (.8, .8, .78)), ''), (g.scalar('Roughness', .3), ''), emissive=(mul, ''))
    return g.mat


def mi(name, parent, scalars=None, vectors=None):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    m = TOOLS.create_asset(name, BASE, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    m.set_editor_property('parent', parent)
    for k, v in (scalars or {}).items():
        EDIT.set_material_instance_scalar_parameter_value(m, k, v)
    for k, v in (vectors or {}).items():
        EDIT.set_material_instance_vector_parameter_value(m, k, unreal.LinearColor(*v, 1))
    assert ASSETS.save_loaded_asset(m)
    return m


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def import_meshes(slot_mi):
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_IND_') and f.endswith('.fbx')):
            continue
        name = f[:-4]; short = name[7:]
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
            key = next((k for k in slot_mi if sn == k or sn.startswith(k + '_') or sn.startswith(k)), None)
            slots.append(key or sn)
            if key:
                mesh.set_material(i, slot_mi[key])
            else:
                unreal.log_warning(f'TRUTHTRACKS_IND_UNBOUND_SLOT {short} {sn}')
        ns = mesh.get_editor_property('nanite_settings')
        ns.set_editor_property('enabled', True)
        mesh.set_editor_property('nanite_settings', ns)
        assert ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounding_box()
        rows[short] = dict(mesh=f'{path}.{name}', slots=slots, nanite=True, fbx_sha256=sha(os.path.join(SRC, f)),
                           bounds_cm=[[b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]])
        unreal.log(f'TRUTHTRACKS_IND_MESH {short} slots={slots} min={b.min} max={b.max}')
    return rows


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    mb = base_material(); glass = glass_material(); lamp = lamp_material()
    slot_mi = {
        'main': mi('MI_IND_Main', mb, dict(UseInstance=1., Slot=0., Roughness=.45, Metallic=0., Grime=.5, Streaks=.2)),
        'plate': mi('MI_IND_Plate', mb, dict(UseInstance=1., Slot=0., Pattern=2., Seam=1., Pitch=2.44, Roughness=.42, Metallic=0., Grime=.45,
                                              Streaks=.3, RustK=.5)),
        'trim': mi('MI_IND_Trim', mb, dict(UseInstance=1., Slot=1., Roughness=.4, Metallic=.05, Grime=.3)),
        'corr_v': mi('MI_IND_CorrV', mb, dict(UseInstance=1., Slot=0., Pattern=1., Pitch=.2, Depth=.55, Roughness=.4, Metallic=.15, Grime=.5,
                                               RustK=1.)),
        'corr_h': mi('MI_IND_CorrH', mb, dict(UseInstance=1., Slot=0., Pattern=2., Pitch=.076, Depth=.35, Roughness=.32, Metallic=.6, Grime=.4,
                                               RustK=1.)),
        'slat': mi('MI_IND_Slat', mb, dict(UseInstance=1., Slot=0., Pattern=2., Pitch=.11, Depth=.45, Roughness=.42, Metallic=.05, Grime=.6)),
        'concrete': mi('MI_IND_Concrete', mb, dict(UseInstance=1., Slot=0., Pattern=3., Panel=7.5, Roughness=.9, Metallic=0., Grime=.7,
                                                    Streaks=.8)),
        'steel': mi('MI_IND_Steel', mb, dict(Roughness=.42, Metallic=.9, Grime=.4, RustK=.6), dict(Color=(.42, .43, .44))),
        'dark': mi('MI_IND_Dark', mb, dict(Roughness=.8, Grime=0.), dict(Color=(.025, .025, .027))),
        'rubber': mi('MI_IND_Rubber', mb, dict(Roughness=.9, Grime=0.), dict(Color=(.012, .012, .013))),
        'porcelain': mi('MI_IND_Porcelain', mb, dict(Roughness=.15, Grime=.1), dict(Color=(.22, .1, .055))),
        'solar': mi('MI_IND_Solar', mb, dict(Pattern=4., Roughness=.08, Metallic=0., Grime=0., Streaks=0.), dict(Color=(.018, .026, .05))),
        'paint': mi('MI_IND_Paint', mb, dict(UseInstance=1., Slot=0., Roughness=.6, Metallic=0., Grime=0., Streaks=0.)),
        'glass': mi('MI_IND_Glass', glass),
        'lamp': mi('MI_IND_Lamp', lamp),
    }
    rows = import_meshes(slot_mi)
    out = os.path.join(PROJ, 'data/assets/industrial_v1')
    os.makedirs(out, exist_ok=True)
    rec = dict(schema_version=1, generator='tools/author_industrial_v1.py', meshes=rows,
               materials={k: v.get_path_name() for k, v in slot_mi.items()},
               license='Original procedural work (MIT; no third-party models, textures, logos or brands): meshes '
                       'tools/industrial_v1_blender.py, materials tools/author_industrial_v1.py. Free for AI/ML training use.')
    with open(os.path.join(out, 'industrial_assets_v1.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    unreal.log(f'TRUTHTRACKS_INDUSTRIAL_V1_AUTHORED meshes={len(rows)}')
except Exception:
    unreal.log_error('TRUTHTRACKS_INDUSTRIAL_V1_FAILED ' + traceback.format_exc())
