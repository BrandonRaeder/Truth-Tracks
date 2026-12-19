"""MIT. Editor-python half of tools/asset_sandbox_v1.py (run inside ue_lock): builds /Game/Maps/AssetReview/AssetSandboxV1.

A new empty level (replacing only an earlier sandbox map): sun + sky atmosphere + sky light + height fog, an 18 % grey plaza,
then every district of plan.json packed in rows by the real mesh bounds. VAT meshes (animals, people) are instanced with the
runtime's per-instance custom-data layout set to a held idle / stand frame. Writes layout.json (district rectangles) for views.
"""
import json
import math
import os
import random
import traceback

import unreal

assets = unreal.EditorAssetLibrary
level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
edit = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
registry = unreal.AssetRegistryHelpers.get_asset_registry()
sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
MAT_DIR = '/Game/AssetReview/SandboxV1'
PLANE = CUBE = CYL = None
STATS = dict(actors=0, missing=[], vat=0, swatches=0)
_mesh_cache, _bounds_cache = {}, {}


def load_mesh(path):
    if path not in _mesh_cache:
        m = assets.load_asset(path) if path and assets.does_asset_exist(path) else None
        _mesh_cache[path] = m if isinstance(m, unreal.StaticMesh) else None
        if _mesh_cache[path] is None:
            STATS['missing'].append(path)
    return _mesh_cache[path]


def mesh_box(m):
    k = m.get_path_name()
    if k not in _bounds_cache:
        b = m.get_bounding_box()
        _bounds_cache[k] = ((b.min.x, b.min.y, b.min.z), (b.max.x, b.max.y, b.max.z))
    return _bounds_cache[k]


# ---------------------------------------------------------------- materials
def const_material(name, colour, rough=.8, metal=0., spec=.5):
    path = f'{MAT_DIR}/{name}'
    if assets.does_asset_exist(path):
        return assets.load_asset(path)
    m = tools.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
    c = edit.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -300, 0); c.set_editor_property('constant', unreal.LinearColor(*colour, 1))
    edit.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR)
    for v, prop, y in ((rough, unreal.MaterialProperty.MP_ROUGHNESS, 200), (metal, unreal.MaterialProperty.MP_METALLIC, 300), (spec, unreal.MaterialProperty.MP_SPECULAR, 400)):
        k = edit.create_material_expression(m, unreal.MaterialExpressionConstant, -300, y); k.set_editor_property('r', v); edit.connect_material_property(k, '', prop)
    edit.recompile_material(m); assets.save_loaded_asset(m)
    return m


def swatch_master():
    path = f'{MAT_DIR}/M_SandboxSwatch'
    if assets.does_asset_exist(path):
        return assets.load_asset(path)
    m = tools.create_asset('M_SandboxSwatch', MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
    uv = edit.create_material_expression(m, unreal.MaterialExpressionTextureCoordinate, -900, 0)
    til = edit.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -900, 150); til.set_editor_property('parameter_name', 'Tiling'); til.set_editor_property('default_value', 1.0)
    mul = edit.create_material_expression(m, unreal.MaterialExpressionMultiply, -700, 50)
    edit.connect_material_expressions(uv, '', mul, 'A'); edit.connect_material_expressions(til, '', mul, 'B')
    col = edit.create_material_expression(m, unreal.MaterialExpressionTextureSampleParameter2D, -450, -100)
    col.set_editor_property('parameter_name', 'BaseColor'); col.set_editor_property('texture', assets.load_asset('/Engine/EngineResources/DefaultTexture'))
    edit.connect_material_expressions(mul, '', col, 'UVs'); edit.connect_material_property(col, 'RGB', unreal.MaterialProperty.MP_BASE_COLOR)
    nrm = edit.create_material_expression(m, unreal.MaterialExpressionTextureSampleParameter2D, -450, 200)
    nrm.set_editor_property('parameter_name', 'Normal'); nrm.set_editor_property('sampler_type', unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    nrm.set_editor_property('texture', assets.load_asset('/Engine/EngineMaterials/FlatNormal'))
    edit.connect_material_expressions(mul, '', nrm, 'UVs'); edit.connect_material_property(nrm, 'RGB', unreal.MaterialProperty.MP_NORMAL)
    r = edit.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -300, 450); r.set_editor_property('parameter_name', 'Roughness'); r.set_editor_property('default_value', .8)
    edit.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(m); assets.save_loaded_asset(m)
    return m


def texture_sets(root):
    """{stem: {'color': tex, 'normal': tex}} for every Texture2D under root (suffix naming: _color / _normal)."""
    sets = {}
    for a in registry.get_assets_by_path(root, recursive=True):
        if str(a.asset_class_path.asset_name) != 'Texture2D':
            continue
        n = str(a.asset_name)
        low = n.lower()
        for suf, role in (('_color', 'color'), ('_basecolor', 'color'), ('_diffuse', 'color'), ('_normal', 'normal')):
            if low.endswith(suf):
                stem = n[:-len(suf)]
                stem = stem[2:] if stem.startswith('T_') else stem
                sets.setdefault(stem, {})[role] = str(a.package_name)
    return {k: v for k, v in sets.items() if 'color' in v}


def swatch_mi(stem, texs, tiling):
    name = 'MI_Swatch_' + ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in stem)
    path = f'{MAT_DIR}/Swatches/{name}'
    if assets.does_asset_exist(path):
        return assets.load_asset(path)
    mi = tools.create_asset(name, f'{MAT_DIR}/Swatches', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    edit.set_material_instance_parent(mi, swatch_master())
    c = assets.load_asset(texs['color'])
    if isinstance(c, unreal.Texture2D):
        edit.set_material_instance_texture_parameter_value(mi, 'BaseColor', c)
    n = assets.load_asset(texs['normal']) if texs.get('normal') else None
    if isinstance(n, unreal.Texture2D) and n.get_editor_property('compression_settings') == unreal.TextureCompressionSettings.TC_NORMALMAP:
        edit.set_material_instance_texture_parameter_value(mi, 'Normal', n)
    edit.set_material_instance_scalar_parameter_value(mi, 'Tiling', tiling)
    assets.save_loaded_asset(mi); STATS['swatches'] += 1
    return mi


# ---------------------------------------------------------------- actors
def spawn_mesh(mesh, loc_cm, rot=None, scale=(1, 1, 1), label='', mat=None, folder=''):
    a = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(*loc_cm), rot or unreal.Rotator())
    a.static_mesh_component.set_static_mesh(mesh); a.set_actor_scale3d(unreal.Vector(*scale))
    a.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    if mat:
        for i in range(max(1, a.static_mesh_component.get_num_materials())):
            a.static_mesh_component.set_material(i, mat)
    if label:
        a.set_actor_label(label)
    if folder:
        a.set_folder_path(folder)
    STATS['actors'] += 1
    return a


def box(loc_cm, size_cm, mat, label='', folder=''):
    """Engine cube (100 cm, centred) scaled to size."""
    return spawn_mesh(CUBE, loc_cm, None, (size_cm[0] / 100, size_cm[1] / 100, size_cm[2] / 100), label, mat, folder)


def plane(cx, cy, z, sx_m, sy_m, mat, label='', folder=''):
    return spawn_mesh(PLANE, (cx, cy, z), None, (sx_m, sy_m, 1), label, mat, folder)


def text(s, loc_cm, size_cm, folder='', colour=(1, 1, 1), flat=False):
    rot = unreal.Rotator(roll=0, pitch=90, yaw=180) if flat else unreal.Rotator(roll=0, pitch=0, yaw=-90)
    a = actors.spawn_actor_from_class(unreal.TextRenderActor, unreal.Vector(*loc_cm), rot)
    t = a.text_render
    t.set_editor_property('text', s)
    t.set_editor_property('world_size', size_cm)
    t.set_editor_property('horizontal_alignment', unreal.HorizTextAligment.EHTA_CENTER)
    t.set_editor_property('text_render_color', unreal.Color(r=int(colour[0] * 255), g=int(colour[1] * 255), b=int(colour[2] * 255), a=255))
    a.set_actor_label('Label ' + s[:40]); a.set_folder_path(folder or 'Labels'); STATS['actors'] += 1
    return a


def ism_actor(mesh, label, folder, n_floats):
    a = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator())
    a.set_actor_label(label); a.set_folder_path(folder)
    a.static_mesh_component.set_mobility(unreal.ComponentMobility.STATIC)
    root = sds.k2_gather_subobject_data_for_instance(a)[0]
    handle, fail = sds.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=root, new_class=unreal.InstancedStaticMeshComponent))
    comp = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(unreal.SubobjectDataBlueprintFunctionLibrary.get_data(handle))
    comp.set_static_mesh(mesh)
    comp.set_editor_property('num_custom_data_floats', n_floats)
    comp.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    STATS['actors'] += 1
    return comp


# ---------------------------------------------------------------- item geometry
def item_box(it):
    """Union bounds (cm, item frame) of all parts; None if no part loads."""
    lo, hi = [1e18] * 3, [-1e18] * 3
    ok = False
    for p in it['parts']:
        pos = [v * 100 for v in p['pos']]
        if p.get('cyl'):
            r = max(p['scale']) * 50
            for k in range(3):
                lo[k] = min(lo[k], pos[k] - r); hi[k] = max(hi[k], pos[k] + r)
            continue
        m = load_mesh(p['mesh'])
        if not m:
            continue
        ok = True
        (a, b) = mesh_box(m)
        for k in range(3):
            s = p['scale'][k]
            u, v = a[k] * s, b[k] * s
            lo[k] = min(lo[k], pos[k] + min(u, v)); hi[k] = max(hi[k], pos[k] + max(u, v))
    return (lo, hi) if ok else None


def place_item(it, origin, folder, gear_mats):
    ox, oy, oz = origin
    for i, p in enumerate(it['parts']):
        loc = (ox + p['pos'][0] * 100, oy + p['pos'][1] * 100, oz + p['pos'][2] * 100)
        if p.get('cyl'):
            rot = unreal.Rotator(roll=90) if p['axis'] == 'y' else unreal.Rotator(pitch=90) if p['axis'] == 'x' else unreal.Rotator()
            spawn_mesh(CYL, loc, rot, p['scale'], f"{it['label']} gear{i}", gear_mats[p['cyl']], folder)
            continue
        m = load_mesh(p['mesh'])
        if not m:
            continue
        if p.get('vat'):
            comp = ism_actor(m, it['label'], folder, len(p['vat']))
            idx = comp.add_instance(unreal.Transform(unreal.Vector(*loc), unreal.Rotator(), unreal.Vector(*p['scale'])), True)
            for k, v in enumerate(p['vat']):
                comp.set_custom_data_value(idx, k, v, True)
            STATS['vat'] += 1
        else:
            spawn_mesh(m, loc, None, p['scale'], f"{it['label']} {i}" if i else it['label'], None, folder)


class Packer:
    """Rows along +X inside [x0, x0 + width]; rows advance along +Y (the viewer stands at -Y, labels face -Y)."""

    def __init__(self, x0, y0, width_cm):
        self.x0, self.y0, self.w = x0, y0, width_cm
        self.x, self.y, self.row_d = x0, y0, 0.0
        self.max_x = x0

    def newline(self, extra=0.0):
        if self.x > self.x0:
            self.y += self.row_d + extra
        self.x, self.row_d = self.x0, 0.0

    def cell(self, dx, dy, gap):
        if self.x > self.x0 and self.x + dx > self.x0 + self.w:
            self.newline(gap)
        cx, cy = self.x + dx / 2, self.y + dy / 2
        self.x += dx + gap; self.row_d = max(self.row_d, dy); self.max_x = max(self.max_x, self.x)
        return cx, cy

    def depth(self):
        return self.y + self.row_d - self.y0


def build_groups(d, x0, y0, mats):
    folder = 'Sandbox/' + d['title']
    width = d['width_m'] * 100
    pk = Packer(x0, y0 + 1500, width)
    lift = d.get('lift_m', 0) * 100
    for g in d.get('groups', []):
        pk.newline(800)
        text(g['title'].upper(), (x0 + 600, pk.y - 300, 60), 250, folder)
        pk.y += 200
        for it in g['items']:
            bb = item_box(it)
            if not bb:
                continue
            lo, hi = bb
            dx, dy = hi[0] - lo[0], hi[1] - lo[1]
            if it.get('pen'):
                side = max(400.0, 2.2 * max(dx, dy))
                cx, cy = pk.cell(side, side, 150)
                fence(cx, cy, side, mats['wood'], folder)
            else:
                gap = max(150.0, .25 * dx)
                cx, cy = pk.cell(dx, dy + 150, gap)
                cy += 75
            z = (0 if it.get('keep_origin_z') else -lo[2]) + lift
            origin = (cx - (lo[0] + hi[0]) / 2, cy - (lo[1] + hi[1]) / 2, z)
            if d.get('rails'):
                for s in (-71.75, 71.75):
                    box((cx, cy + s, -8), (dx + 300, 7, 16), mats['steel'], '', folder + '/rails')
            place_item(it, origin, folder, mats['gear'])
            label_y = cy - (dy / 2 if not it.get('pen') else max(400.0, 2.2 * max(dx, dy)) / 2) - 60
            text(it['label'], (cx, label_y, 25), max(25.0, min(400.0, .07 * max(dx, 300))), folder + '/labels')
    return pk.max_x - x0, pk.depth() + 1500


def fence(cx, cy, side, mat, folder):
    h, t = 110.0, 8.0
    for sx, sy, lx, ly in ((0, -side / 2, side, t), (0, side / 2, side, t), (-side / 2, 0, t, side), (side / 2, 0, t, side)):
        for z in (40.0, 95.0):
            box((cx + sx, cy + sy, z), (lx, ly, 10), mat, '', folder + '/pens')
    for sx in (-side / 2, side / 2):
        for sy in (-side / 2, side / 2):
            box((cx + sx, cy + sy, h / 2), (14, 14, h), mat, '', folder + '/pens')


_veg_index = {}


def find_mesh_by_name(name, roots=('/Game/Vegetation', '/Game/Nature')):
    if not _veg_index:
        for r in roots:
            for a in registry.get_assets_by_path(r, recursive=True):
                if str(a.asset_class_path.asset_name) == 'StaticMesh':
                    _veg_index.setdefault(str(a.asset_name), str(a.package_name))
    for n in ('SM_' + name, name):
        if n in _veg_index:
            return load_mesh(_veg_index[n])
    STATS['missing'].append('veg:' + name)
    return None


def build_scan(d, x0, y0, mats):
    groups = {}
    for root in d['scan']:
        for a in registry.get_assets_by_path(root, recursive=True):
            if str(a.asset_class_path.asset_name) == 'StaticMesh':
                pkg = str(a.package_name)
                groups.setdefault(pkg.rsplit('/', 1)[0], []).append(pkg)
    d = dict(d, groups=[dict(title=k.replace('/Game/', ''), items=[dict(label=p.rsplit('/', 1)[1].replace('SM_', ''), parts=[dict(mesh=p, pos=[0, 0, 0], scale=[1, 1, 1])]) for p in sorted(v)])
                        for k, v in sorted(groups.items())])
    return build_groups(d, x0, y0, mats)


def build_swatches(d, x0, y0, mats):
    folder = 'Sandbox/' + d['title']
    pk = Packer(x0, y0 + 1500, d['width_m'] * 100)
    for title, root in d['swatches']:
        pk.newline(800)
        text(title.upper(), (x0 + 600, pk.y - 300, 60), 250, folder)
        pk.y += 200
        for stem, texs in sorted(texture_sets(root).items()):
            cx, cy = pk.cell(400, 520, 100)
            plane(cx, cy + 60, 2, 4, 4, swatch_mi(stem, texs, 2.0), stem, folder)
            text(stem, (cx, cy - 170, 20), 30, folder + '/labels')
    return pk.max_x - x0, pk.depth() + 1500


def build_biomes(d, x0, y0, mats):
    folder = 'Sandbox/' + d['title']
    surf = texture_sets('/Game/Materials/SurfacesV3')
    plot_w, plot_d = 22000, 14000
    per_row = max(1, int(d['width_m'] * 100 // (plot_w + 2000)))
    rnd = random.Random(20261116)
    for n, b in enumerate(d['biomes']):
        px = x0 + (n % per_row) * (plot_w + 2000); py = y0 + 1500 + (n // per_row) * (plot_d + 3000)
        text(b['biome'].replace('_', ' ').upper(), (px + plot_w / 2, py - 300, 80), 400, folder)
        # ground class tiles: 7 x 4 grid of 8 m tiles (one per class of this biome's palette)
        grass_mi = None
        for k, t in enumerate(b['tiles']):
            tx = px + 500 + (k % 7) * 950 + 400; ty = py + 300 + (k // 7) * 1100 + 400
            texs = surf.get(t['surface'])
            if not texs:
                STATS['missing'].append('surface:' + t['surface']); continue
            mi = swatch_mi(t['surface'], texs, 4.0)
            plane(tx, ty, 2, 8, 8, mi, f"{b['biome']} {t['ground_class']}", folder + '/tiles')
            text(f"{t['ground_class']}: {t['surface']}", (tx, ty - 470, 20), 45, folder + '/labels')
            if t['ground_class'] == 'grass' or (grass_mi is None and t['ground_class'] in ('dry_grass', 'soil', 'sand', 'forest_floor')):
                grass_mi = mi
        # planted area (right): biome ground + its trees in a jittered 12 m grid + grass ISM patches
        ax0, ay0, aw, ad = px + 7400, py + 300, plot_w - 7600, plot_d - 600
        if grass_mi:
            plane(ax0 + aw / 2, ay0 + ad / 2, 1, aw / 100, ad / 100, grass_mi, f"{b['biome']} planted ground", folder)
        meshes = [m for m in (find_mesh_by_name(t) for t in b['trees']) if m]
        if meshes:
            gx, gy = int(aw // 1200), int(ad // 1200)
            for i in range(gx):
                for jj in range(gy):
                    m = meshes[(i * gy + jj) % len(meshes)]
                    spawn_mesh(m, (ax0 + 600 + i * 1200 + rnd.uniform(-250, 250), ay0 + 600 + jj * 1200 + rnd.uniform(-250, 250), 0),
                               unreal.Rotator(roll=0, pitch=0, yaw=rnd.uniform(0, 360)), (1, 1, 1), m.get_name(), None, folder + '/' + b['biome'])
        for g_i, gname in enumerate(b['grasses']):
            m = find_mesh_by_name(gname)
            if not m:
                continue
            comp = ism_actor(m, f"{b['biome']} {gname}", folder + '/' + b['biome'], 0)
            gx0 = ax0 + 300 + (g_i % 5) * (aw - 600) / 5; gy0 = ay0 + 300
            xs = [unreal.Transform(unreal.Vector(gx0 + rnd.uniform(0, (aw - 600) / 5), gy0 + rnd.uniform(0, 2500), 0), unreal.Rotator(roll=0, pitch=0, yaw=rnd.uniform(0, 360)), unreal.Vector(1, 1, 1))
                  for _ in range(2500)]
            comp.add_instances(xs, False)
    rows = (len(d['biomes']) + per_row - 1) // per_row
    return per_row * (plot_w + 2000), rows * (plot_d + 3000) + 1500


def environment():
    sun = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0, 0, 50000), unreal.Rotator(roll=0, pitch=-42, yaw=-130))
    sun.set_actor_label('Sun'); lc = sun.get_component_by_class(unreal.DirectionalLightComponent)
    lc.set_editor_property('atmosphere_sun_light', True); lc.set_editor_property('intensity', 10.0); lc.set_editor_property('mobility', unreal.ComponentMobility.MOVABLE)
    actors.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0)).set_actor_label('Sky atmosphere')
    sky = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 2000)); sky.set_actor_label('Sky light')
    sc = sky.get_component_by_class(unreal.SkyLightComponent); sc.set_editor_property('real_time_capture', True); sc.set_editor_property('mobility', unreal.ComponentMobility.MOVABLE)
    fog = actors.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 0)); fog.set_actor_label('Height fog')
    fog.get_component_by_class(unreal.ExponentialHeightFogComponent).set_editor_property('fog_density', .002)
    actors.spawn_actor_from_class(unreal.VolumetricCloud, unreal.Vector(0, 0, 0)).set_actor_label('Clouds')
    pp = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0)); pp.set_actor_label('Post process (unbound)')
    pp.set_editor_property('unbound', True)


def main():
    global PLANE, CUBE, CYL
    plan = json.loads(open(os.environ['TT_SANDBOX_PLAN'], encoding='utf-8').read())
    out = os.environ['TT_SANDBOX_OUT']
    target = plan['map']
    if assets.does_asset_exist(target):
        assert assets.delete_asset(target), 'cannot delete old sandbox map'
    assert level.new_level(target), 'new_level failed'
    PLANE = assets.load_asset('/Engine/BasicShapes/Plane'); CUBE = assets.load_asset('/Engine/BasicShapes/Cube'); CYL = assets.load_asset('/Engine/BasicShapes/Cylinder')
    mats = dict(grey=const_material('M_SandboxGrey', (.18, .18, .18), .85), water=const_material('M_SandboxWater', (.012, .03, .04), .06, 0, .5),
                wood=const_material('M_SandboxWood', (.25, .16, .09), .8), steel=const_material('M_SandboxSteel', (.45, .45, .47), .4, 1.),
                road=const_material('M_SandboxDistrict', (.12, .12, .12), .9),
                gear={k: const_material('M_SandboxGear_' + k, c, r, m) for k, (c, r, m) in
                      dict(tyre=((.018, .018, .02), .9, 0.), hub=((.55, .56, .58), .35, 1.), strut=((.62, .63, .65), .3, 1.)).items()})
    environment()
    layout, x, y, band_d, BAND_W, STREET = [], 0.0, 0.0, 0.0, 300000.0, 8000.0
    for d in plan['districts']:
        if x > 0 and x + d['width_m'] * 100 > BAND_W:
            x, y, band_d = 0.0, y + band_d + STREET, 0.0
        if 'biomes' in d:
            w, dep = build_biomes(d, x, y, mats)
        elif 'swatches' in d:
            w, dep = build_swatches(d, x, y, mats)
        elif 'scan' in d:
            w, dep = build_scan(d, x, y, mats)
        else:
            w, dep = build_groups(d, x, y, mats)
        w = max(w, d['width_m'] * 100)
        under = mats['water'] if d.get('water') else mats['road']
        plane(x + w / 2, y + dep / 2, 0.5, w / 100 + 20, dep / 100 + 20, under, d['title'] + ' ground', 'Sandbox/' + d['title'])
        text(d['title'], (x + w / 2, y + 400, 150), 1200, 'Sandbox/' + d['title'])
        layout.append(dict(key=d['key'], title=d['title'], x0_m=x / 100, y0_m=y / 100, w_m=w / 100, d_m=dep / 100, lift_m=d.get('lift_m', 0)))
        unreal.log(f"TT_SANDBOX district {d['key']} {w / 100:.0f} x {dep / 100:.0f} m actors={STATS['actors']}")
        x += w + STREET; band_d = max(band_d, dep)
    total_w = max(l['x0_m'] + l['w_m'] for l in layout) * 100; total_d = max(l['y0_m'] + l['d_m'] for l in layout) * 100
    plane(total_w / 2, total_d / 2, -1, total_w / 100 + 400, total_d / 100 + 400, mats['grey'], 'Plaza', 'Sandbox')
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    # Play-in-editor must not run the project's global TruthGameMode (it spawns ATruthSimulation, which loads a scene on top
    # of the sandbox): override with the engine's plain game mode (free-flying default pawn).
    ws = world.get_world_settings()
    ws.set_editor_property('default_game_mode', unreal.GameModeBase.static_class())
    assert ws.get_editor_property('default_game_mode') == unreal.GameModeBase.static_class(), 'game mode override not set'
    assert unreal.EditorLoadingAndSavingUtils.save_map(world, target)
    json.dump(dict(map=target, districts=layout, stats=dict(STATS, missing=sorted(set(STATS['missing'])))), open(os.path.join(out, 'layout.json'), 'w'), indent=1)
    unreal.log(f"TT_SANDBOX_BUILD_DONE actors={STATS['actors']} vat={STATS['vat']} swatches={STATS['swatches']} missing={len(set(STATS['missing']))} {sorted(set(STATS['missing']))[:8]}")


try:
    main()
except Exception:
    unreal.log_error('TT_SANDBOX_BUILD_FAILED ' + traceback.format_exc())
    raise
