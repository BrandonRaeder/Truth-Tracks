"""MIT. Number plates v1: region-plausible random plates on every rigged road vehicle and two-wheeler.

    .venv/Scripts/python.exe tools/vehicle_plates_v1.py atlas      # data/assets/vehicles/plates_v1/plate_atlas_v1.png + cells
    .venv/Scripts/python.exe tools/vehicle_plates_v1.py anchors    # Blender ray casts -> plate anchors per catalogue row
    .venv/Scripts/python.exe tools/ue_lock.py --label vehicles -- .venv/Scripts/python.exe tools/vehicle_plates_v1.py unreal
    (all three)  -> data/assets/vehicles/vehicle_plates_v1.json (read natively by TruthGroundVehicles.cpp)

Plates are generated, never copied: every string is drawn at random from the region's format pattern (letters / digits
/ separators), so no real registration is reproduced on purpose. Formats are coarse regional conventions (colours,
aspect, layout); place / province / country marks are fictional or generic. Sizes are the regions' nominal plate
dimensions. Anchors come from the prepared Body FBX: rays along +-X through the vehicle centre plane find the flattest
near-vertical rear / front patch 0.2-1.3 m above the ground (the source's own plate recess or bumper face); the plate
quad is placed 6 mm outside the outermost hit. Natively (TruthGroundVehicles.cpp) each vehicle gets the rear plate
(and the front plate where the region uses one) as plane components of its body (label owner = the vehicle, so
class / instance = its track id); the cell is chosen by hash(seed, vehicle id) inside the region pool from the prepared
lane traffic vehicle_mix.region. Mirrored rigs (steering side) un-mirror the plate text.
"""
from tt_paths import BLENDER, UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/assets/vehicles/plates_v1'
OUT = ROOT / 'data/assets/vehicles/vehicle_plates_v1.json'
WORK = ROOT / 'Saved/AssetReview/plates_v1'
BLENDER = str(BLENDER)
EDITOR = str(UE_EDITOR_CMD)
ATLAS_W, ATLAS_H, CW, CH = 4096, 8192, 384, 192
F = 'C:/Windows/Fonts/'
L, D = 'ABCDEFGHJKLMNPRSTUVWXYZ', '0123456789'


def pat(p, rng):
    return ''.join(rng.choice(L) if c == 'A' else rng.choice(D) if c == '9' else c for c in p)


# region: (car formats [(weight, spec)], moto spec); spec = dict(size_mm, bg, fg, text pattern(s), band)
FICT_NA = ['NORTHVALE', 'LAKELAND', 'PINE COAST', 'RED MESA', 'HIGH PLAINS', 'GULF SHORE', 'ELK RIVER', 'SILVER BAY']
REGIONS = {
    'north_america': [dict(w=1, size=(305, 152), bg='#f4f4ef', fg='#1b2a5c', lines=['999 AAA', 'AAA 9999', '9AAA999'], top='na', border='#1b2a5c', front=.7)],
    'latin_america': [dict(w=1, size=(400, 130), bg='#f6f6f2', fg='#111111', lines=['AAA9A99'], band='#1f3c8f', front=1)],
    'europe': [dict(w=.85, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['AA-999-AA', 'A AA 9999', 'AA99 AAA', 'AA 999 AA'], eu=True, front=1),
               dict(w=.15, size=(520, 111), bg='#f5c400', fg='#111111', lines=['AA99 AAA'], front_bg='#f5f5f2', front=1)],
    'middle_east': [dict(w=1, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['99999 A', 'A 99999'], band='#8a1c1c', front=1)],
    'east_africa': [dict(w=1, size=(520, 113), bg='#f2c200', fg='#111111', lines=['KAA 999A'], front_bg='#f5f5f2', front=1)],
    'southern_africa': [dict(w=1, size=(520, 113), bg='#f5f5f2', fg='#111111', lines=['AA 99 AA GP', 'AAA 999 AA', 'AA 999-999'], front=1)],
    'africa': [dict(w=1, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['AA 999 AA', 'AA-9999-A'], band='#1c6b3a', front=1)],
    'south_asia': [dict(w=1, size=(500, 120), bg='#f5f5f2', fg='#111111', lines=['AA 99 AA 9999'], front=1)],
    'southeast_asia': [dict(w=.6, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['99A-999.99'], front=1),
                       dict(w=.4, size=(330, 165), bg='#f5f5f2', fg='#111111', lines=['99A-9', '999.99'], multiline=True, front=1)],
    'east_asia': [dict(w=.4, size=(330, 165), bg='#f1f3ee', fg='#1d5b2e', lines=['jp'], border='#1d5b2e', front=1),
                  dict(w=.35, size=(440, 140), bg='#1546a0', fg='#f5f5f5', lines=['cn'], border='#f5f5f5', front=1),
                  dict(w=.25, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['kr'], front=1)],
    'oceania': [dict(w=1, size=(372, 134), bg='#f6f6f1', fg='#13284f', lines=['AAA99A', 'A99AA'], top='oc', front=1)],
    'default': [dict(w=1, size=(520, 110), bg='#f5f5f2', fg='#111111', lines=['AA 999 AA'], front=1)],
}
CAR_PER_REGION, MOTO_PER_REGION = 24, 6


def font(path, px):
    return ImageFont.truetype(F + path, px)


def fit(d, text, fnt_path, box_w, box_h, start):
    px = start
    while px > 8:
        fnt = font(fnt_path, px); b = d.textbbox((0, 0), text, font=fnt)
        if b[2] - b[0] <= box_w and b[3] - b[1] <= box_h:
            return fnt, b
        px -= 2
    return font(fnt_path, 8), d.textbbox((0, 0), text, font=font(fnt_path, 8))


def draw_text(d, text, cx, cy, box_w, box_h, fg, fnt='bahnschrift.ttf'):
    fnt, b = fit(d, text, fnt, box_w, box_h, int(box_h * 1.3))
    d.text((cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2), text, font=fnt, fill=fg)


def render(spec, rng, w_px, moto=False, front=False):
    wmm, hmm = spec['size'] if not moto else (180, 130)
    h_px = int(round(w_px * hmm / wmm))
    bg = spec.get('front_bg', spec['bg']) if front else spec['bg']
    img = Image.new('RGB', (w_px, h_px), bg); d = ImageDraw.Draw(img)
    s = w_px / wmm
    d.rounded_rectangle([1, 1, w_px - 2, h_px - 2], radius=int(6 * s), outline=spec.get('border', '#333333'), width=max(2, int(3 * s)))
    x0, x1, y0, y1 = 10 * s, w_px - 10 * s, 8 * s, h_px - 8 * s
    kind = spec['lines'][0]
    text_lines = None
    if kind == 'jp':
        top = rng.choice(['北山', '東原', '南浜', '西野', '中川', '青葉']) + ' ' + pat(rng.choice(['999', '99', '599']), rng)
        bot = rng.choice('さすせそたちつてとなにぬねのはひふほまみむめもやゆよらりるれろわ') + ' ' + pat('99-99', rng)
        draw_text(d, top, w_px / 2, h_px * .3, w_px * .55, h_px * .26, spec['fg'], 'YuGothB.ttc')
        draw_text(d, bot, w_px / 2, h_px * .68, w_px * .86, h_px * .5, spec['fg'], 'YuGothB.ttc')
        return img, top + ' ' + bot
    if kind == 'cn':
        t = rng.choice('京沪津渝冀晋辽吉黑苏浙皖闽赣鲁豫鄂湘粤琼川贵云陕甘青') + rng.choice(L) + '·' + ''.join(rng.choice(L + D * 2) for _ in range(5))
        draw_text(d, t, w_px / 2, h_px / 2, w_px * .9, h_px * .72, spec['fg'], 'msyhbd.ttc')
        return img, t
    if kind == 'kr':
        t = pat('99', rng) + rng.choice('가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주') + ' ' + pat('9999', rng)
        draw_text(d, t, w_px / 2, h_px / 2, w_px * .86, h_px * .74, spec['fg'], 'malgunbd.ttf')
        return img, t
    if spec.get('eu'):
        bw = 42 * s; d.rectangle([2, 2, bw, h_px - 3], fill='#1d3d9b')
        import math
        for k in range(12):
            a = 2 * math.pi * k / 12; r = 11 * s
            d.ellipse([bw / 2 + r * math.cos(a) - 1.6 * s, h_px * .36 + r * math.sin(a) - 1.6 * s, bw / 2 + r * math.cos(a) + 1.6 * s, h_px * .36 + r * math.sin(a) + 1.6 * s], fill='#f0c800')
        draw_text(d, rng.choice(['TV', 'XA', 'LN', 'Q', 'RV']), bw / 2, h_px * .78, bw * .8, h_px * .28, '#ffffff', 'arialbd.ttf')
        x0 = bw + 6 * s
    if spec.get('band'):
        if spec['size'][0] == 400:   # top band (Mercosur style)
            d.rectangle([2, 2, w_px - 3, 22 * s], fill=spec['band']); y0 = 24 * s
        else:
            bw = 36 * s; d.rectangle([2, 2, bw, h_px - 3], fill=spec['band']); x0 = bw + 6 * s
    if spec.get('top') == 'na':
        draw_text(d, rng.choice(FICT_NA), w_px / 2, 18 * s, w_px * .6, 20 * s, '#a3262a', 'arialbd.ttf'); y0 = 32 * s; y1 = h_px - 22 * s
    if spec.get('top') == 'oc':
        draw_text(d, rng.choice(['- SUNSHINE COAST -', '- RIVER STATE -', '- THE ISLANDS -']), w_px / 2, h_px - 14 * s, w_px * .6, 16 * s, spec['fg'], 'arialbd.ttf'); y1 = h_px - 26 * s
    lines = spec['lines'] if spec.get('multiline') else [rng.choice(spec['lines'])]
    if moto:
        t = pat(rng.choice(spec['lines']) if spec['lines'][0] not in ('jp', 'cn', 'kr') else 'AA 9999', rng).replace(' ', '')
        half = max(2, len(t) // 2); text_lines = [t[:half], t[half:]]
    else:
        text_lines = [pat(x, rng) for x in lines]
    n = len(text_lines)
    for i, t in enumerate(text_lines):
        cy = y0 + (y1 - y0) * (i + .5) / n
        draw_text(d, t, (x0 + x1) / 2, cy, (x1 - x0) * .94, (y1 - y0) / n * .86, spec['fg'])
    return img, ' / '.join(text_lines)


def atlas():
    DATA.mkdir(parents=True, exist_ok=True)
    img = Image.new('RGB', (ATLAS_W, ATLAS_H), '#202020')
    cols, rows = ATLAS_W // CW, ATLAS_H // CH
    cells, pools, k = [], {}, 0

    def put(im, meta):
        nonlocal k
        c, r = k % cols, k // cols
        assert r < rows, 'atlas full'
        im.thumbnail((CW, CH)); img.paste(im, (c * CW, r * CH))
        cells.append(dict(meta, id=k, uv_offset=[c * CW / ATLAS_W, r * CH / ATLAS_H], uv_scale=[im.width / ATLAS_W, im.height / ATLAS_H]))
        k += 1
        return k - 1

    for region, specs in REGIONS.items():
        rng = random.Random('plates_v1/' + region)
        pool = dict(car=[], moto=[])
        for i in range(CAR_PER_REGION):
            spec = rng.choices(specs, weights=[s['w'] for s in specs])[0]
            seed = rng.random()
            im, text = render(spec, random.Random(seed), CW)
            size = [spec['size'][0] / 1000, spec['size'][1] / 1000]
            rear = put(im, dict(region=region, kind='car', size_m=size))
            front = None
            if rng.random() < spec.get('front', 1):
                front = rear
                if spec.get('front_bg'):
                    im2, _ = render(spec, random.Random(seed), CW, front=True); front = put(im2, dict(region=region, kind='car_front', size_m=size))
            pool['car'].append(dict(rear=rear, front=front))
        for i in range(MOTO_PER_REGION):
            spec = specs[0]
            im, text = render(spec, random.Random(rng.random()), CW, moto=True)
            pool['moto'].append(dict(rear=put(im, dict(region=region, kind='moto', size_m=[.18, .13])), front=None))
        pools[region] = pool
    path = DATA / 'plate_atlas_v1.png'; img.save(path)
    img.resize((1024, 2048)).save(WORK / 'plate_atlas_v1_preview.jpg') if WORK.mkdir(parents=True, exist_ok=True) is None else None
    meta = dict(file=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size=[ATLAS_W, ATLAS_H], cells=cells, pools=pools)
    (DATA / 'plate_atlas_v1.json').write_text(json.dumps(meta))
    print('atlas', len(cells), 'cells')
    return meta


def catalog_rows():
    rows = {}
    for cat in ('data/assets/vehicles/ground_catalog_v3.json', 'data/assets/vehicles/ground_catalog_v4.json'):
        p = ROOT / cat
        if not p.exists():
            continue
        for k, r in json.loads(p.read_text())['models'].items():
            if r.get('rig') == 'vehicles_v2' and k not in rows:
                man = json.loads((ROOT / r['preparation_manifest']).read_text())
                rows[k] = dict(fbx=str(ROOT / man['parts']['Body']['file']), bounds=man['parts']['Body']['bounds_local_m'],
                               dims=r['dimensions_m'], two_wheeler=r.get('vehicle_class') == 'motorcycle')
    return rows


BLENDER_SCRIPT = r'''
import bpy, json, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
job = json.load(open(sys.argv[sys.argv.index('--') + 1])); out = {}
for k, m in job.items():
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=m['fbx'])
    dg = bpy.context.evaluated_depsgraph_get(); V, P = [], []
    for o in [o for o in bpy.context.scene.objects if o.type == 'MESH']:
        me = o.evaluated_get(dg).to_mesh(); b = len(V); V += [o.matrix_world @ v.co for v in me.vertices]; P += [[b + i for i in p.vertices] for p in me.polygons]
    lo = [min(v[i] for v in V) for i in range(3)]; hi = [max(v[i] for v in V) for i in range(3)]
    bvh = BVHTree.FromPolygons(V, P); res = {}
    two = m['two_wheeler']; ys = [0] if two else [-.22, -.11, 0, .11, .22]; ph = .06 if two else .13
    for side, sx in (('rear', 1), ('front', -1)):
        if two and side == 'front':
            continue
        best = None; z = .5 if two else .2; L = hi[0] - lo[0]
        while z < min(1.0 if two else 1.3, hi[2] * .85):
            pts = []
            for y in ys:
                for dz in (0, ph / 2, ph):
                    o = Vector(((lo[0] - 1) if sx > 0 else (hi[0] + 1), y, z + dz)); h = bvh.ray_cast(o, Vector((sx, 0, 0)), 20)
                    if h[0] is None: pts = None; break
                    pts.append((h[0].x, h[1].x * -sx))
                if pts is None: break
            if pts:
                xs = [p[0] for p in pts]; facing = min(p[1] for p in pts)
                spread = max(xs) - min(xs)
                end_ok = min(xs) < lo[0] + .25 * L if sx > 0 else max(xs) > hi[0] - .25 * L   # the patch must be on that end of the vehicle
                if facing > (.3 if two else .6) and spread < (.1 if two else .06) and end_ok:
                    score = spread + .04 * abs(z + ph / 2 - (.75 if two else .55))
                    outer = min(xs) if sx > 0 else max(xs)
                    if best is None or score < best[0]: best = (score, z + ph / 2, outer, spread)
            z += .01
        if best: res[side] = dict(centre_z=best[1], x=best[2] - .006 * sx, spread=best[3])
    out[k] = dict(lo=lo, hi=hi, **res); print('PLATE', k, res)
json.dump(out, open(sys.argv[sys.argv.index('--') + 2], 'w'))
'''


def anchors():
    rows = catalog_rows(); WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'job.json').write_text(json.dumps(rows)); (WORK / 'anchors_blender.py').write_text(BLENDER_SCRIPT)
    with (WORK / 'blender.log').open('w', encoding='utf-8') as log:
        code = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(WORK / 'anchors_blender.py'), '--', str(WORK / 'job.json'),
                               str(WORK / 'anchors.json')], stdout=log, stderr=subprocess.STDOUT, timeout=3600).returncode
    if code:
        raise SystemExit('blender failed: ' + str(WORK / 'blender.log'))
    res = json.loads((WORK / 'anchors.json').read_text())
    models = {}
    for k, r in res.items():
        b = rows[k]['bounds']; err = max(abs(r['lo'][i] - b[0][i]) + abs(r['hi'][i] - b[1][i]) for i in range(3))
        if err > .03:
            print('SKIP (frame mismatch)', k, err); continue
        m = {}
        for side in ('rear', 'front'):
            if side in r:
                # FLU -> Unreal mesh-local cm (X forward, Y right, Z up); y = 0 (centre plane)
                m[side] = dict(location_cm=[round(r[side]['x'] * 100, 2), 0.0, round(r[side]['centre_z'] * 100, 2)], flat_spread_m=round(r[side]['spread'], 4))
        if m:
            models[k] = dict(m, two_wheeler=rows[k]['two_wheeler'])
    return models


UE_SCRIPT = r'''
import os, json, unreal
assets = unreal.EditorAssetLibrary; edit = unreal.MaterialEditingLibrary; tools = unreal.AssetToolsHelpers.get_asset_tools()
ROOT = os.environ['TT_ROOT']; D = '/Game/Vehicles/Plates'
task = unreal.AssetImportTask(); task.filename = os.path.join(ROOT, 'data/assets/vehicles/plates_v1/plate_atlas_v1.png'); task.destination_path = D
task.destination_name = 'T_PlateAtlas_v1'; task.automated = True; task.replace_existing = True; task.save = True; tools.import_asset_tasks([task])
tex = assets.load_asset(D + '/T_PlateAtlas_v1'); tex.set_editor_property('srgb', True); tex.set_editor_property('max_texture_size', 8192)
tex.set_editor_property('mip_gen_settings', unreal.TextureMipGenSettings.TMGS_SHARPEN4); assets.save_loaded_asset(tex, False)
if assets.does_asset_exist(D + '/M_VehPlate_v1'): assets.delete_asset(D + '/M_VehPlate_v1')
m = tools.create_asset('M_VehPlate_v1', D, unreal.Material, unreal.MaterialFactoryNew())
edit.set_base_material_usage(m, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, True)
def node(cls, x, y, **p):
    n = edit.create_material_expression(m, cls, x, y)
    for k, v in p.items(): n.set_editor_property(k, v)
    return n
lp = node(unreal.MaterialExpressionLocalPosition, -1400, 0)
mask_y = node(unreal.MaterialExpressionComponentMask, -1200, 0, r=False, g=True, b=False, a=False)
mask_x = node(unreal.MaterialExpressionComponentMask, -1200, 150, r=True, g=False, b=False, a=False)
edit.connect_material_expressions(lp, '', mask_y, ''); edit.connect_material_expressions(lp, '', mask_x, '')
# plane local X (-50..50 cm) points up the plate, local Y (-50..50) to the viewer's right: u = (y+50)/100, v = (50-x)/100
u0 = node(unreal.MaterialExpressionAdd, -1000, 0, const_b=50.); edit.connect_material_expressions(mask_y, '', u0, 'A')
u = node(unreal.MaterialExpressionMultiply, -850, 0, const_b=.01); edit.connect_material_expressions(u0, '', u, 'A')
v0 = node(unreal.MaterialExpressionSubtract, -1000, 150, const_a=50.); edit.connect_material_expressions(mask_x, '', v0, 'B')
v = node(unreal.MaterialExpressionMultiply, -850, 150, const_b=.01); edit.connect_material_expressions(v0, '', v, 'A')
uv = node(unreal.MaterialExpressionAppendVector, -700, 50); edit.connect_material_expressions(u, '', uv, 'A'); edit.connect_material_expressions(v, '', uv, 'B')
cell = node(unreal.MaterialExpressionVectorParameter, -700, 250, parameter_name='Cell', default_value=unreal.LinearColor(0, 0, .09375, .0234375))
off = node(unreal.MaterialExpressionComponentMask, -550, 250, r=True, g=True, b=False, a=False); edit.connect_material_expressions(cell, 'RGBA', off, '')
scl = node(unreal.MaterialExpressionComponentMask, -550, 400, r=False, g=False, b=True, a=True); edit.connect_material_expressions(cell, 'RGBA', scl, '')
mul = node(unreal.MaterialExpressionMultiply, -400, 100); edit.connect_material_expressions(uv, '', mul, 'A'); edit.connect_material_expressions(scl, '', mul, 'B')
add = node(unreal.MaterialExpressionAdd, -250, 100); edit.connect_material_expressions(mul, '', add, 'A'); edit.connect_material_expressions(off, '', add, 'B')
t = node(unreal.MaterialExpressionTextureSampleParameter2D, -100, 100, parameter_name='Atlas', texture=tex)
edit.connect_material_expressions(add, '', t, 'UVs')
dirt = node(unreal.MaterialExpressionScalarParameter, -100, 350, parameter_name='Dirt', default_value=0.)
grime = node(unreal.MaterialExpressionLinearInterpolate, 100, 150, const_b=0.)
edit.connect_material_expressions(t, 'RGB', grime, 'A'); edit.connect_material_expressions(dirt, '', grime, 'Alpha')
gc = node(unreal.MaterialExpressionConstant3Vector, -100, 450, constant=unreal.LinearColor(.16, .14, .11, 1)); edit.connect_material_expressions(gc, '', grime, 'B')
edit.connect_material_property(grime, '', unreal.MaterialProperty.MP_BASE_COLOR)
r = node(unreal.MaterialExpressionScalarParameter, 100, 350, parameter_name='Roughness', default_value=.42); edit.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)
edit.recompile_material(m); ok = assets.save_loaded_asset(m, False)
unreal.log('TT_PLATES_UNREAL ok=' + str(bool(ok and tex)))
'''


def unreal_step():
    WORK.mkdir(parents=True, exist_ok=True); s = WORK / 'plates_unreal.py'; s.write_text(UE_SCRIPT, encoding='utf-8'); log = WORK / 'unreal.log'
    code = subprocess.run([EDITOR, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + s.as_posix(), '-unattended', '-nosound', '-nosplash',
                           '-noxgeshadercompile', '-abslog=' + log.as_posix()], env=dict(os.environ, TT_ROOT=str(ROOT)), timeout=1800).returncode
    ok = code == 0 and 'TT_PLATES_UNREAL ok=True' in log.read_text(errors='replace')
    print('unreal', ok); raise SystemExit(0 if ok else 1)


def write(meta, models):
    out = dict(schema='truthtracks_vehicle_plates_v1', description=__doc__.strip().split('\n')[0], material='/Game/Vehicles/Plates/M_VehPlate_v1.M_VehPlate_v1',
               mesh='/Engine/BasicShapes/Plane.Plane', atlas=dict(file=meta['file'], sha256=meta['sha256'], size=meta['size']),
               cell_format='Cell vector = (u offset, v offset, u scale, v scale) of the plate content in the atlas', cells=[dict(id=c['id'], size_m=c['size_m'],
               cell=c['uv_offset'] + c['uv_scale']) for c in meta['cells']], pools=meta['pools'], models=models,
               region_source='lane_traffic_v1.vehicle_mix.region of the prepared scene (tools/vehicle_mix_v2.py); unknown -> default',
               dirt='Dirt = 0.35 x the vehicle appearance_v2 dirt value')
    OUT.write_text(json.dumps(out, indent=0) + '\n'); print('wrote', OUT, len(models), 'models')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode == 'unreal':
        unreal_step()
    meta = atlas() if mode in ('atlas', 'all', 'anchors') else None
    if mode in ('anchors', 'all'):
        write(meta, anchors())
