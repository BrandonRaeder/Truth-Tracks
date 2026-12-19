"""Generate biome grass-clump scatter meshes v1 (8 types x 5 seeded variants, LOD0..LOD2).

Run headless, CPU Cycles only (driven by tools/run_grass_clumps_v1.py):
  blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tools/generate_grass_clumps_v1_blender.py
      -- [--types tallgrass_prairie,...] [--no-render] [--samples 32]

Geometry: alpha cards (blade tufts + culm/seed-head cards) fanned around the clump centre, each card a
bent strip (2-4 rows) with outward-leaning top and hemispherical custom normals (soft, grass-like shading).
Textures: T_grass_<type>_Leaf / _Panicle atlases from tools/build_grass_textures_v1.py (CC0, generated).
Units metres, +Z up, pivot at the clump base (z=0). Material slots: M_grass_<type>_Leaf (masked),
M_grass_<type>_Panicle (masked); lawn has only the Leaf slot.
Vertex colour Col: R AO proxy (darker near the base), G normalised height (wind weight), B per-card random, A 1.
"""
import bpy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_procedural_vegetation_v1_blender as veg  # noqa: E402  (shared mesh/material/render helpers)

ROOT = veg.ROOT
OUT = veg.OUT
PANELS = ROOT / 'reports/screenshots/progress/grass_clumps_v1_panels'
GENERATOR = 'tools/generate_grass_clumps_v1_blender.py'
Z = veg.Z
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
ONLY = set(arg('--types', '').split(',')) - {''}
DO_RENDER = '--no-render' not in argv
SAMPLES = int(arg('--samples', '32'))
NVAR = 5

# atlas column aspect: column px = 512 x H; card width = h * 512 / H
TYPES = {
    'temperate_lawn': dict(H=512, leaf_h=.12, pan_h=None, leaf_n=240, pan_n=0, rows=2, footprint=('disk', .6), lean=(0, 10),
                           leaf_s=(.5, .78), pan_s=None, biomes=['temperate', 'mediterranean', 'boreal'],
                           land_use=['urban_lawn', 'park', 'residential', 'sports_field', 'golf'], height_range=(.05, .10), density=5.0,
                           density_note='0.6 m disc patches: 5 per m2 (grid ~0.45 m + jitter, random yaw) closes the turf'),
    'temperate_meadow': dict(H=1024, leaf_h=.55, pan_h=.75, leaf_n=130, pan_n=30, rows=4, footprint=('clump', (.18, .30)), lean=(4, 20),
                             leaf_s=(.6, 1.0), pan_s=(.5, .8), biomes=['temperate', 'boreal'],
                             land_use=['meadow', 'pasture', 'grassland', 'roadside_verge', 'fallow'], height_range=(.30, .60), density=8.0),
    'tallgrass_prairie': dict(H=2048, leaf_h=1.0, pan_h=1.85, leaf_n=120, pan_n=16, rows=4, footprint=('clump', (.22, .36)), lean=(3, 16),
                              leaf_s=(.72, 1.0), pan_s=(.5, .93), biomes=['temperate'],
                              land_use=['grassland', 'tallgrass_prairie', 'pasture', 'conservation_reserve'], height_range=(.8, 1.8), density=4.0),
    'savanna_tussock': dict(H=1024, leaf_h=.65, pan_h=1.0, leaf_n=130, pan_n=14, rows=4, footprint=('clump', (.12, .24)), lean=(4, 20),
                            leaf_s=(.5, 1.0), pan_s=(.4, 1.0), biomes=['tropical_savanna', 'arid_desert'],
                            land_use=['savanna', 'grassland', 'pasture', 'rangeland'], height_range=(.3, 1.0), density=2.5),
    'arid_sparse': dict(H=1024, leaf_h=.38, pan_h=.45, leaf_n=48, pan_n=16, rows=3, footprint=('clump', (.05, .11)), lean=(3, 18),
                        leaf_s=(.3, 1.0), pan_s=(.3, .82), biomes=['arid_desert', 'mediterranean', 'tropical_savanna'],
                        land_use=['desert_scrub', 'steppe', 'rangeland', 'bare_rock_edges'], height_range=(.10, .40), density=0.4,
                        density_note='sparse: 0.2-0.6 clumps per m2 with clustering; leave bare soil between'),
    'alpine_tussock': dict(H=512, leaf_h=.26, pan_h=.32, leaf_n=105, pan_n=20, rows=3, footprint=('clump', (.06, .12)), lean=(5, 22),
                           leaf_s=(.4, .95), pan_s=(.4, .8), biomes=['alpine', 'arctic_tundra', 'boreal'],
                           land_use=['alpine_meadow', 'grassland', 'pasture'], height_range=(.10, .25), density=6.0),
    'tundra_sedge': dict(H=512, leaf_h=.11, pan_h=.18, leaf_n=190, pan_n=30, rows=2, footprint=('patch_tufts', .36), lean=(3, 18),
                         leaf_s=(.3, .9), pan_s=(.5, 1.0), biomes=['arctic_tundra', 'alpine', 'boreal', 'wetland'],
                         land_use=['tundra', 'bog', 'fen'], height_range=(.03, .10), density=8.0,
                         density_note='0.36 m patch of sedge tufts + cotton-grass (moss left to the terrain material); 6-8 per m2; cotton-grass heads reach ~0.18 m'),
    'wetland_sedge': dict(H=2048, leaf_h=1.05, pan_h=1.25, leaf_n=130, pan_n=40, rows=4, footprint=('clump', (.14, .24)), lean=(3, 14),
                          leaf_s=(.5, 1.0), pan_s=(.5, .86), biomes=['wetland', 'temperate', 'boreal', 'tropical_savanna', 'tropical_rainforest'],
                          land_use=['marsh', 'riparian', 'wetland', 'wet_meadow', 'lake_shore'], height_range=(.5, 1.2), density=4.0),
}
LOD_G = {0: dict(keep=1.0, wscale=1.0, drow=0), 1: dict(keep=.45, wscale=1.15, drow=1), 2: dict(keep=.18, wscale=1.35, drow=9)}


def plan_clump(t, cfg, k, seed):
    rng = np.random.default_rng(seed)
    tv = k / (NVAR - 1)
    ls = cfg['leaf_s'][0] + (cfg['leaf_s'][1] - cfg['leaf_s'][0]) * tv * rng.uniform(.9, 1.05)
    ps = (cfg['pan_s'][0] + (cfg['pan_s'][1] - cfg['pan_s'][0]) * tv * rng.uniform(.9, 1.05)) if cfg['pan_s'] else 0
    fp = cfg['footprint']
    if fp[0] == 'clump':
        R = fp[1][0] + (fp[1][1] - fp[1][0]) * rng.uniform(.2, 1) * (.7 + .3 * tv)
    else:
        R = fp[1] / 2
    centers = None
    if fp[0] == 'patch_tufts':
        centers = [np.array([rng.uniform(-R * .8, R * .8), rng.uniform(-R * .8, R * .8), 0]) for _ in range(int(rng.integers(6, 10)))]
    cards = []
    nl = int(cfg['leaf_n'] * rng.uniform(.85, 1.0)); npn = int(cfg['pan_n'] * rng.uniform(.7, 1.0))
    for kind, n, h0, s in (('leaf', nl, cfg['leaf_h'], ls), ('pan', npn, cfg['pan_h'], ps)):
        if not n or not h0:
            continue
        for i in range(n):
            if fp[0] == 'patch':
                pos = np.array([rng.uniform(-R, R), rng.uniform(-R, R), 0])
            elif fp[0] == 'disk':
                rr = R * math.sqrt(rng.random()); a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
            elif fp[0] == 'patch_tufts':
                c = centers[int(rng.integers(len(centers)))]
                pos = c + np.array([*rng.normal(0, .025, 2), 0])
            else:
                rr = R * math.sqrt(rng.uniform(.12 if kind == 'leaf' else 0, 1)) * (.55 if kind == 'pan' else 1.0)  # thinner core
                a = rng.uniform(0, 2 * math.pi)
                pos = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
            hs = s * rng.uniform(.82, 1.12) * ((1 - .25 * (np.linalg.norm(pos[:2]) / max(R, 1e-3))) if fp[0] == 'clump' else 1.0)
            h = h0 * hs
            cards.append(dict(kind=kind, pos=pos, yaw=rng.uniform(0, math.pi), h=h, w=h * 512 / cfg['H'],
                              lean=math.radians(rng.uniform(*cfg['lean'])) * (1 if rng.random() < .5 else -1),
                              col=int(rng.integers(4)), key=rng.random(), rnd=rng.random()))
    moss = []
    if False:  # moss cushions removed (v1 review): moss comes from the terrain material
        for c in centers:
            moss.append((c + np.array([*rng.normal(0, .03, 2), 0]), rng.uniform(.05, .10), rng.uniform(.015, .035)))
        for _ in range(4):
            moss.append((np.array([rng.uniform(-R, R), rng.uniform(-R, R), 0]), rng.uniform(.04, .08), rng.uniform(.01, .025)))
    return dict(type=t, seed=seed, cards=cards, R=R, moss=moss, leaf_s=ls, pan_s=ps)


def mesh_clump(plan, cfg, lod):
    L = LOD_G[lod]
    mb = veg.MB()
    rows = max(2, cfg['rows'] - L['drow'])
    hmax = max(c['h'] for c in plan['cards'])
    for c in plan['cards']:
        if c['key'] >= L['keep']:
            continue
        right = np.array([math.cos(c['yaw']), math.sin(c['yaw']), 0])
        nrm = np.array([-math.sin(c['yaw']), math.cos(c['yaw']), 0])
        w = c['w'] * L['wscale']
        mat = 0 if c['kind'] == 'leaf' else 1
        u0, u1 = c['col'] / 4, (c['col'] + 1) / 4
        radial = c['pos'] / max(np.linalg.norm(c['pos']), 1e-6) if np.linalg.norm(c['pos']) > 1e-4 else nrm
        out_lean = radial * .25 * math.tan(abs(c['lean'])) + nrm * math.tan(c['lean'])
        ids = []
        for r in range(rows):
            v = r / (rows - 1)
            cen = c['pos'] + Z * c['h'] * v * math.cos(c['lean'] * v) + out_lean * c['h'] * v ** 1.5
            row = []
            for s in (-.5, .5):
                q = cen + right * w * s * (1 + .15 * v)
                hv = nz(Z * 1.0 + nz(np.array([q[0], q[1], 0]) + 1e-6 * right) * .55)
                fn = nrm if np.dot(nrm, hv) >= 0 else -nrm
                nn = nz(.3 * fn + .7 * hv)
                ao = .45 + .55 * min(1, v * 1.6)
                row.append((mb.v(q, nn, (ao, min(1, q[2] / hmax), c['rnd'], 1.)), (u0 if s < 0 else u1, v)))
            ids.append(row)
        for r in range(rows - 1):
            a, b = ids[r], ids[r + 1]
            mb.f([a[0][0], a[1][0], b[1][0], b[0][0]], [a[0][1], a[1][1], b[1][1], b[0][1]], mat)
    if plan['moss'] and lod < 2:
        for i, (p, r, hgt) in enumerate(plan['moss']):
            ns, nr = (8, 3) if lod == 0 else (6, 2)
            rings = []
            for k in range(nr + 1):
                th = (math.pi / 2) * k / nr
                ring = []
                for j in range(ns if k < nr else 1):
                    a = 2 * math.pi * j / ns
                    d = np.array([math.cos(th) * math.cos(a), math.cos(th) * math.sin(a), math.sin(th)])
                    q = p + np.array([d[0] * r, d[1] * r, d[2] * hgt - .005])
                    ring.append((mb.v(q, nz(d * np.array([hgt, hgt, r]))), (q[0] / .5, q[1] / .5)))
                rings.append(ring)
            for k in range(nr):
                a, b = rings[k], rings[k + 1]
                for j in range(ns):
                    if len(b) == 1:
                        mb.f([a[j][0], a[(j + 1) % ns][0], b[0][0]], [a[j][1], a[(j + 1) % ns][1], b[0][1]], 2)
                    else:
                        mb.f([a[j][0], a[(j + 1) % ns][0], b[(j + 1) % ns][0], b[j][0]], [a[j][1], a[(j + 1) % ns][1], b[(j + 1) % ns][1], b[j][1]], 2)
    return mb


def nz(v):
    return veg.nz(np.asarray(v, float))


# patch MB.v to accept (q, n) without colour for moss
_orig_v = veg.MB.v
def _v(self, p, n, c=(1., .1, .5, 1.)):
    return _orig_v(self, p, n, c)
veg.MB.v = _v


def materials(t):
    mats = [veg.atlas_mat(f'grass_{t}_Leaf', f'grass_{t}_Leaf', .6)]
    if TYPES[t]['pan_h']:
        mats.append(veg.atlas_mat(f'grass_{t}_Panicle', f'grass_{t}_Panicle', .6))
    if False:
        mats.append(veg.material('grass_tundra_sedge_Moss', 'T_grass_tundra_sedge_Moss_BaseColor.jpg', 'T_grass_tundra_sedge_Moss_Normal_GL.jpg',
                                 'T_grass_tundra_sedge_Moss_Roughness.jpg', roughness=.9))
    return mats


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def meter_scale():
    if 'MeterScale' in bpy.data.objects:
        return bpy.data.objects['MeterScale']
    mb = veg.MB()
    red = 0
    for k in range(10):  # vertical 1 m pole, 10 cm bands
        veg.tube(mb, [np.array([0, 0, .1 * k]), np.array([0, 0, .1 * (k + 1)])], [.012, .012], 8, k % 2, cap=(k == 9))
    for k in range(10):  # horizontal 1 m bar on the ground (+X)
        veg.tube(mb, [np.array([.05 + .1 * k, 0, .012]), np.array([.05 + .1 * (k + 1), 0, .012])], [.012, .012], 8, k % 2, cap=False)
    ob = veg.to_object(mb, 'MeterScale', [veg.material('scale_red', color=(.7, .05, .03), roughness=.5),
                                          veg.material('scale_white', color=(.9, .9, .9), roughness=.5)])
    return ob


def setup_grass_render():
    veg.setup_render(SAMPLES, False, 'AgX')
    # dense alpha cards: rays can cross >64 cards in a clump core; Cycles returns black past the limit
    bpy.context.scene.cycles.transparent_max_bounces = 512


def frame_and_render(objs, path, res, el_deg, lens=50, fill=1.12, target_z=None, extra=None):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = res
    setup_grass_render()
    veg.world(.55, (.80, .86, .96)); veg.sun(4.0, (math.radians(45), 0, math.radians(-30)))
    veg.only_visible(objs + [veg.ground()] + (extra or []))
    V = np.concatenate([veg.verts_world(o) for o in objs])
    lo, hi = V.min(0), V.max(0)
    cam = veg.camera(); cam.data.type = 'PERSP'; cam.data.lens = lens; cam.data.sensor_width = 36
    cam.data.clip_start, cam.data.clip_end = .01, 500
    width, height = hi[0] - lo[0], hi[2] - lo[2]
    hfov = 2 * math.atan(18 / lens); vfov = 2 * math.atan(18 * res[1] / res[0] / lens)
    el = math.radians(el_deg)
    dist = max(width / 2 / math.tan(hfov / 2), height / 2 / math.tan(vfov / 2) / max(math.cos(el), .3)) * fill + (hi[1] - lo[1]) / 2
    target = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, target_z if target_z is not None else height * .45])
    eye = target + np.array([0, -math.cos(el), math.sin(el)]) * dist
    veg.look_at(cam, eye, target)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_panels(records, objects):
    PANELS.mkdir(parents=True, exist_ok=True)
    veg.render_translucency(True)
    for m in bpy.data.materials:  # grass: more transmission in the review renders
        if m.name.startswith('M_grass_') and 'TT_mix' in m.node_tree.nodes:
            m.node_tree.nodes['TT_mix'].inputs[0].default_value = .45
    scale = meter_scale()
    layout = []
    for t in TYPES:
        ids = [r['asset_id'] for r in records if r['type'] == t]
        if not ids:
            continue
        obs = [objects[a][0] for a in ids]
        # 1) variants row with 1 m scale
        x = 0.0
        scale.location = (x, 0, 0); x += 1.25
        for ob in obs:
            v = veg.verts_world(ob) - np.array(ob.location)
            ob.location = (x - v[:, 0].min(), 0, 0); x += np.ptp(v[:, 0]) + .15
        p1 = PANELS / f'{t}_variants.png'
        frame_and_render(obs + [scale], p1, (1200, 600), 10)
        # 2) close-up of variant a (eye close to the clump)
        for ob in obs:
            ob.location = (0, 0, 0)
        ob = obs[min(2, len(obs) - 1)]
        v = veg.verts_world(ob)
        Hh = float(v[:, 2].max())
        scale.location = (float(v[:, 0].min()) - .15, 0, 0)
        p2 = PANELS / f'{t}_closeup.png'
        frame_and_render([ob], p2, (1200, 600), 8 if Hh > .4 else 22, lens=60, fill=.85, target_z=Hh * .5, extra=[scale])
        # 3) field patch at suggested density, eye-level camera (1.6 m) looking across
        p3 = PANELS / f'{t}_field.png'
        render_field(t, obs, p3, scale)
        layout.append({'type': t, 'variants': p1.relative_to(ROOT).as_posix(), 'closeup': p2.relative_to(ROOT).as_posix(),
                       'field': p3.relative_to(ROOT).as_posix(), 'assets': ids})
        print('TT_GRASS_PANEL', t, flush=True)
    pf = OUT / '_build/grass_panels_v1.json'
    if ONLY and pf.exists():
        old = json.loads(pf.read_text(encoding='utf-8'))
        new = {e['type']: e for e in layout}
        layout = [new.pop(e['type'], e) for e in old] + list(new.values())
    pf.write_text(json.dumps(layout, indent=2), encoding='utf-8')


def render_field(t, obs, path, scale):
    cfg = TYPES[t]
    rng = np.random.default_rng(77)
    size = 6.0
    dup = []
    if cfg['footprint'][0] in ('patch', 'disk'):
        step = .45
        xs = np.arange(-size / 2, size / 2, step)
        pts = [(x + rng.normal(0, .03), y + rng.normal(0, .03)) for x in xs for y in np.arange(0, size, step)]
    else:
        n = int(cfg['density'] * size * size)
        pts = [(rng.uniform(-size / 2, size / 2), rng.uniform(0, size)) for _ in range(n)]
    coll = bpy.data.collections.get('GrassField') or bpy.data.collections.new('GrassField')
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    for i, (x, y) in enumerate(pts):
        src = obs[int(rng.integers(len(obs)))]
        o = bpy.data.objects.new(f'GF_{t}_{i}', src.data)
        o.location = (x, y, 0); o.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
        coll.objects.link(o); dup.append(o)
    scale.location = (-.6, -.4, 0)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = 1200, 600
    setup_grass_render()
    veg.world(.55, (.80, .86, .96)); veg.sun(4.0, (math.radians(45), 0, math.radians(-30)))
    g = veg.ground(); soil = veg.material('ground_soil', color=(.22, .18, .13), roughness=.95)
    g.data.materials[0] = soil
    veg.only_visible(dup + [g, scale])
    cam = veg.camera(); cam.data.type = 'PERSP'; cam.data.lens = 35
    veg.look_at(cam, (0, -2.2, 1.6), (0, 2.5, min(.5, cfg['height_range'][1] * .5)))
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    for o in dup:
        bpy.data.objects.remove(o)
    g.data.materials[0] = veg.material('ground_white', color=(.82, .82, .80), roughness=.9)


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    veg.COLL = bpy.data.collections.new('Grass'); bpy.context.scene.collection.children.link(veg.COLL)
    tex = {x['name']: x for x in json.loads((veg.TEX / 'textures_v1.json').read_text(encoding='utf-8'))['textures']}
    records, objects = [], {}
    for ti, (t, cfg) in enumerate(TYPES.items()):
        if ONLY and t not in ONLY:
            continue
        mats = materials(t)
        for k in range(NVAR):
            v = 'abcde'[k]
            seed = 20261100 + 100 * ti + 7 * k
            aid = f'grass_{t}_{v}'
            plan = plan_clump(t, cfg, k, seed)
            objs = {}
            for lod in (0, 1, 2):
                mb = mesh_clump(plan, cfg, lod)
                if lod == 0 and mb.tris > 1500:
                    raise AssertionError(f'{aid} LOD0 {mb.tris} tris > 1500')
                objs[lod] = veg.to_object(mb, f'SM_{aid}_LOD{lod}', mats)
            vv = veg.verts_world(objs[0])
            rec = {'asset_id': aid, 'species': f'grass_{t}', 'type': t, 'variant': v, 'biomes': cfg['biomes'], 'land_use': cfg['land_use'],
                   'height_m': round(float(vv[:, 2].max()), 3), 'height_range_m': list(cfg['height_range']),
                   'footprint_diameter_m': round(float(max(np.ptp(vv[:, 0]), np.ptp(vv[:, 1]))), 3),
                   'density_per_m2': cfg['density'], 'density_note': cfg.get('density_note'),
                   'generator': GENERATOR, 'seed': seed, 'material_slots': [m.name for m in mats], 'lods': [],
                   'cards_lod0': sum(1 for c in plan['cards']), 'leaf_scale': round(plan['leaf_s'], 3), 'panicle_scale': round(plan['pan_s'], 3)}
            for lod, ob in objs.items():
                f = veg.export_fbx(ob, OUT / f'grass_{t}' / f'{aid}_LOD{lod}.fbx')
                rec['lods'].append({'lod': lod, 'tris': veg.tri_count(ob), 'vertices': len(ob.data.vertices), 'kind': 'mesh', 'file': f})
                ob.hide_render = True
            rec['tris_per_lod'] = {f"LOD{l['lod']}": l['tris'] for l in rec['lods']}
            names = [m.name.replace('M_', 'T_', 1) for m in mats]
            rec['textures'] = [{'texture_set': n, 'files': tex[n]['files'], 'license': tex[n]['license'], 'derived_from': tex[n]['derived_from'],
                                'generator': tex[n]['generator']} for n in names]
            records.append(rec); objects[aid] = objs
            print('TT_GRASS', aid, rec['tris_per_lod'], rec['height_m'], rec['footprint_diameter_m'], flush=True)
    (OUT / '_build').mkdir(exist_ok=True)
    bf = OUT / '_build/grass_assets_v1.json'
    allr = records
    if ONLY and bf.exists():
        old = json.loads(bf.read_text(encoding='utf-8'))['assets']
        new = {r['asset_id']: r for r in records}
        allr = [new.pop(r['asset_id'], r) for r in old] + list(new.values())
    bf.write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).isoformat(), 'blender': bpy.app.version_string,
                              'assets': allr, 'seconds': round(time.time() - t0, 1)}, indent=2), encoding='utf-8')
    if DO_RENDER:
        render_panels(records, objects)
    print('TT_GRASS_DONE', len(records), round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
