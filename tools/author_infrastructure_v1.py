"""MIT. UE entry: import the infrastructure v1 kit (Nanite) and author its materials under /Game/InfrastructureV1.

Run via tools/run_author_infrastructure_v1.py (wrapped in tools/ue_lock.py). Inputs: Saved/AssetStaging/infrastructure_v1/SM_INF_*.fbx
(tools/infrastructure_kit_v1_blender.py, original procedural geometry). Detail textures: the CC0 scans already imported under
/Game/Materials/SurfacesV3 (Poly Haven / ambientCG, see data/assets/surfaces_v3/ATTRIBUTION.md).

M_INF_Base (opaque; instanced + Nanite usage): albedo = Color | per-instance custom data 0-2 (UseInstance) | vertex colour^2
(UseVertexColor, procedural layers store sqrt albedo); world-aligned triplanar detail scan normalised by its own mean
(Strength, TileM); macro noise; grime streaks (Grime x custom data 6 / vertex alpha); roughness / metallic from
parameters or custom data 3 / 4; emissive = albedo x (custom data 5 x EmisGain + Night x NightGain).
MI_INF_<Role>      instance colour variants (native role materials, slot "main")
MI_INF_VC_<Role>   vertex colour variants (procedural layers)
MI_INF_Slot_<Slot> fixed secondary slots (galv, ceramic, lens, trim); M_INF_Glass translucent (lighthouse lantern)
Writes data/assets/infrastructure_v1/infrastructure_assets_v1.json.
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/InfrastructureV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/infrastructure_v1')
NOT_NANITE = {'lantern'}
SCANS = '/Game/Materials/SurfacesV3/T_{0}_color.T_{0}_color'

NOISE = r'''
#define INF_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define INF_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define INF_VN(qq) (lerp(lerp(INF_H2(floor(qq)), INF_H2(floor(qq) + float2(1, 0)), INF_S(frac(qq)).x), lerp(INF_H2(floor(qq) + float2(0, 1)), INF_H2(floor(qq) + float2(1, 1)), INF_S(frac(qq)).x), INF_S(frac(qq)).y))
'''

# role: (scan or None, strength, tile m, streak, roughness, metallic, default colour)
ROLES = {
    'paint': ('concrete_floor_01', .08, 3., .45, .42, .25, (.32, .33, .34)),
    'concrete': ('concrete_floor_01', .35, 3., .8, .88, 0., (.42, .41, .38)),
    'galv': ('concrete_floor_01', .05, 2., .3, .5, .35, (.55, .56, .57)),
    'weathering': ('dark_rock', .45, 1.5, .6, .75, .3, (.20, .10, .06)),
    'timber': ('dark_rock', .25, .7, .5, .82, 0., (.21, .14, .08)),
    'cable': (None, 0., 1., .1, .5, .35, (.05, .05, .055)),
    'steel': ('concrete_floor_01', .08, 1., .2, .35, .85, (.40, .40, .41)),
    'ceramic': (None, 0., 1., 0., .25, 0., (.30, .18, .10)),
    'lens': (None, 0., 1., 0., .3, 0., (1., .85, .6)),
    'glass': (None, 0., 1., 0., .08, 0., (.05, .06, .06)),
    'rubber': (None, 0., 1., 0., .9, 0., (.02, .02, .02)),
    'ballast': ('gravel_stones', 1.0, 1.2, 0., .95, 0., (.30, .28, .25)),
    'rock': ('rock_face_03', .9, 4., .3, .9, 0., (.25, .23, .20)),
    'asphalt': ('asphalt_02', .8, 3., 0., .9, 0., (.06, .06, .065)),
    'paint_white': (None, 0., 1., 0., .6, 0., (.72, .72, .70)),
    'paint_yellow': (None, 0., 1., 0., .6, 0., (.70, .48, .05)),
    'sidewalk': ('concrete_floor_03', .4, 2., .2, .88, 0., (.40, .39, .36)),
    'earth': ('dry_ground_01', .8, 3., 0., .95, 0., (.20, .17, .12)),
    'masonry': ('cracked_concrete', .8, 1.5, .6, .85, 0., (.45, .40, .33)),
    'stay': (None, 0., 1., .1, .35, .1, (.70, .70, .68)),
    'water': (None, 0., 1., 0., .05, 0., (.02, .04, .05)),
}
SLOTS = {'galv': ((.55, .56, .57), .5, .35, 0.), 'ceramic': ((.30, .18, .10), .25, 0., 0.), 'trim': ((.85, .85, .83), .45, .1, 0.),
         'lens': ((1., .85, .6), .3, 0., 1.), 'window': ((.025, .032, .036), .06, .1, 0.), 'under': ((.055, .052, .05), .7, .3, 0.)}


def cap(s):
    return ''.join(p[:1].upper() + p[1:] for p in s.split('_'))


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

    def custom(self, code, inputs, otype='CMOT_FLOAT3', outputs=(), desc='INF'):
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


def base_material(white):
    g = G(make('M_INF_Base')); usage(g.mat)
    c = g.custom(NOISE + r'''
float3 basec = UseVC > 0.5 ? VC * VC : (UseInst > 0.5 ? Inst : Col);
float3 w = pow(abs(Nw), 4.0); w /= (w.x + w.y + w.z + 1e-5);
float3 pm = P / 100.0 / max(TileM, 0.05);
float3 t = Tex.Sample(TexSampler, pm.yz).rgb * w.x + Tex.Sample(TexSampler, pm.xz).rgb * w.y + Tex.Sample(TexSampler, pm.xy).rgb * w.z;
float3 mn = Tex.SampleLevel(TexSampler, float2(0.5, 0.5), 14.0).rgb;
float lum = dot(t, float3(0.2126, 0.7152, 0.0722)) / max(dot(mn, float3(0.2126, 0.7152, 0.0722)), 1e-3);
float3 c = basec * lerp(1.0, clamp(lum, 0.35, 1.9), Strength);
float n = INF_VN(P.xy / 900.0 + P.z / 1300.0) * 0.5 + INF_VN(P.xz / 260.0) * 0.5;
c *= 0.93 + 0.14 * n;
float g = saturate(Grime * (UseInst > 0.5 ? CdGrime : (UseVC > 0.5 ? VCA : 1.0)));
float st = INF_VN(float2((P.x + P.y) * 0.04, P.z * 0.003)) * INF_VN(float2((P.x - P.y) * 0.011, P.z * 0.0011));
c = lerp(c, c * 0.62, saturate(g * st * Streak * 2.0));
R = saturate((UseInst > 0.5 ? CdRough : Rough) + 0.12 * g);
M = UseInst > 0.5 ? CdMetal : Metal;
E = basec * ((UseInst > 0.5 ? CdEmis : 0.0) * EmisGain + Night * NightGain);
return max(c, 0.0);
''', ['Col', 'Inst', 'UseInst', 'VC', 'VCA', 'UseVC', 'P', 'Nw', 'Tex', 'TileM', 'Strength', 'Rough', 'CdRough', 'Metal', 'CdMetal', 'CdEmis',
      'Grime', 'CdGrime', 'Streak', 'Night', 'NightGain', 'EmisGain'],
        outputs=[('R', 'CMOT_FLOAT1'), ('M', 'CMOT_FLOAT1'), ('E', 'CMOT_FLOAT3')], desc='INFBase')
    vc = g.node('VertexColor')
    tex = g.node('TextureObjectParameter', parameter_name='Detail', texture=white)
    srcs = [(g.vector('Color', (.5, .5, .5)), '', 'Col'), (g.node('PerInstanceCustomData3Vector', data_index=0, const_default_value=unreal.LinearColor(.5, .5, .5, 1)), '', 'Inst'),
            (g.scalar('UseInstance', 0.), '', 'UseInst'), (vc, '', 'VC'), (vc, 'A', 'VCA'), (g.scalar('UseVertexColor', 0.), '', 'UseVC'),
            (g.node('WorldPosition'), '', 'P'), (g.node('VertexNormalWS'), '', 'Nw'), (tex, '', 'Tex'), (g.scalar('TileM', 2.), '', 'TileM'),
            (g.scalar('Strength', 0.), '', 'Strength'), (g.scalar('Roughness', .5), '', 'Rough'),
            (g.node('PerInstanceCustomData', data_index=3, const_default_value=.5), '', 'CdRough'), (g.scalar('Metallic', 0.), '', 'Metal'),
            (g.node('PerInstanceCustomData', data_index=4, const_default_value=0.), '', 'CdMetal'),
            (g.node('PerInstanceCustomData', data_index=5, const_default_value=0.), '', 'CdEmis'), (g.scalar('Grime', .5), '', 'Grime'),
            (g.node('PerInstanceCustomData', data_index=6, const_default_value=.35), '', 'CdGrime'), (g.scalar('Streak', .5), '', 'Streak'),
            (g.scalar('Night', 0.), '', 'Night'), (g.scalar('NightGain', 0.), '', 'NightGain'), (g.scalar('EmisGain', 0.), '', 'EmisGain')]
    for src, pin, nm in srcs:
        g.link(src, pin, c, nm)
    EDIT.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(c, 'R', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(c, 'M', unreal.MaterialProperty.MP_METALLIC)
    EDIT.connect_material_property(c, 'E', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    return g.mat


def glass_material():
    g = G(make('M_INF_Glass'))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
    try:
        g.mat.set_editor_property('translucency_lighting_mode', unreal.TranslucencyLightingMode.TLM_SURFACE)
    except Exception:
        pass
    g.mat.set_editor_property('two_sided', True)
    g.mat.set_editor_property('used_with_instanced_static_meshes', True)
    for prop, (node, pin) in ((unreal.MaterialProperty.MP_BASE_COLOR, (g.vector('Color', (.03, .04, .04)), '')),
                              (unreal.MaterialProperty.MP_ROUGHNESS, (g.scalar('Roughness', .06), '')),
                              (unreal.MaterialProperty.MP_OPACITY, (g.scalar('Opacity', .25), '')),
                              (unreal.MaterialProperty.MP_SPECULAR, (g.scalar('Specular', .8), ''))):
        EDIT.connect_material_property(node, pin, prop)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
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


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def import_meshes(slot_mi):
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_INF_') and f.endswith('.fbx')):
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
        unreal.log(f'TRUTHTRACKS_INF_MESH {short} slots={slots} min={b.min} max={b.max}')
    return rows


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    white = unreal.load_asset('/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture')
    mb = base_material(white); glass = glass_material()
    mats = {}
    for role, (scan, strength, tile, streak, rough, metal, col) in ROLES.items():
        tex = unreal.load_asset(SCANS.format(scan)) if scan else None
        if scan and tex is None:
            unreal.log_warning(f'TRUTHTRACKS_INF_SCAN_MISSING {scan}')
        common = dict(Strength=strength if tex else 0., TileM=tile, Streak=streak, Roughness=rough, Metallic=metal, Grime=.6)
        if role == 'lens':
            common.update(EmisGain=25., NightGain=6.)
        texs = {'Detail': tex} if tex else {}
        mats[f'MI_INF_{cap(role)}'] = mi(f'MI_INF_{cap(role)}', mb, dict(common, UseInstance=1.), {'Color': col}, texs)
        mats[f'MI_INF_VC_{cap(role)}'] = mi(f'MI_INF_VC_{cap(role)}', mb, dict(common, UseVertexColor=1.), {'Color': col}, texs)
    for slot, (col, rough, metal, emis) in SLOTS.items():
        sc = dict(Roughness=rough, Metallic=metal, Grime=.3, Strength=0.)
        if emis:
            sc.update(NightGain=6.)
        mats[f'MI_INF_Slot_{cap(slot)}'] = mi(f'MI_INF_Slot_{cap(slot)}', mb, sc, {'Color': col})
    slot_mi = {'main': mats['MI_INF_Paint'], 'galv': mats['MI_INF_Slot_Galv'], 'ceramic': mats['MI_INF_Slot_Ceramic'], 'trim': mats['MI_INF_Slot_Trim'],
               'lens': mats['MI_INF_Slot_Lens'], 'glass': glass, 'window': mats['MI_INF_Slot_Window'], 'under': mats['MI_INF_Slot_Under']}
    rows = import_meshes(slot_mi)
    out = os.path.join(PROJ, 'data/assets/infrastructure_v1')
    os.makedirs(out, exist_ok=True)
    rec = dict(schema_version=1, generator='tools/author_infrastructure_v1.py', meshes=rows, materials={k: v.get_path_name() for k, v in mats.items()},
               detail_scans={r: v[0] for r, v in ROLES.items() if v[0]},
               license='Original procedural geometry and materials (MIT): tools/infrastructure_kit_v1.py, tools/infrastructure_kit_v1_blender.py. '
                       'Detail textures: CC0 scans already in the project (Poly Haven / ambientCG, data/assets/surfaces_v3/ATTRIBUTION.md).')
    with open(os.path.join(out, 'infrastructure_assets_v1.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    unreal.log(f'TRUTHTRACKS_INFRASTRUCTURE_V1_AUTHORED meshes={len(rows)} materials={len(mats)}')
except Exception:
    unreal.log_error('TRUTHTRACKS_INFRASTRUCTURE_V1_FAILED ' + traceback.format_exc())
