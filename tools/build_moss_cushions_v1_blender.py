"""MIT. Moss cushions and lichen mats from the Poly Haven moss_01 strands (CC0), for understory v2 (forest floor v3).

    blender -b --disable-autoexec data/assets/polyhaven/moss_01/moss_01.blend --python tools/build_moss_cushions_v1_blender.py

The source's own strand meshes (moss_01_{a..j,tall_a,tall_b}_LOD1, ~2-4 cm, one atlas material) are scattered with a
deterministic seed over low domes and joined into one mesh per variant (Nanite on import):
  moss_cushion_{a,b,c}   feather / cushion moss domes, 0.18-0.42 m radius, 6-13 cm high, ~22 000 strands / m2
  lichen_mat_{a,b,c}     reindeer-lichen mats (Cladonia-like): wider (0.35-0.6 m), low (4-7 cm), ragged edge, squat
                         strands at 1.8-2.6 x scale, ~9 000 / m2; material slot 'lichen_01' (pale grey-green in UE)
Writes data/assets/prepared/moss_cushions_v1/<name>.fbx + manifest.json in the export_vegetation_blender.py format
(tools/import_understory_v2.py imports them). The source blend is never saved.
"""
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
source = Path(bpy.data.filepath)
folder = root / 'data/assets/prepared/moss_cushions_v1'
folder.mkdir(parents=True, exist_ok=True)
STRANDS = [f'moss_01_{c}_LOD1' for c in 'abcdefghij'] + ['moss_01_tall_a_LOD1', 'moss_01_tall_b_LOD1']
VARIANTS = [  # name, radius m, height m, strands / m2, strand scale range, squash z, edge raggedness, slot
    ('moss_cushion_a', .18, .085, 22000, (.9, 1.4), 1., .12, 'moss_01'),
    ('moss_cushion_b', .28, .12, 22000, (.9, 1.5), 1., .15, 'moss_01'),
    ('moss_cushion_c', .42, .065, 20000, (.8, 1.3), .85, .25, 'moss_01'),
    ('lichen_mat_a', .35, .055, 9000, (1.8, 2.4), .7, .3, 'lichen_01'),
    ('lichen_mat_b', .48, .065, 9000, (1.9, 2.6), .7, .35, 'lichen_01'),
    ('lichen_mat_c', .6, .045, 8000, (1.8, 2.5), .65, .4, 'lichen_01'),
]


def strand_data(name):
    o = bpy.data.objects[name]
    me = o.data
    v = np.array([tuple(x.co) for x in me.vertices], np.float32)
    v -= [v[:, 0].mean(), v[:, 1].mean(), v[:, 2].min()]       # base at the origin
    polys = [list(p.vertices) for p in me.polygons]
    loops = [list(p.loop_indices) for p in me.polygons]
    uv = me.uv_layers.active.data
    uvs = np.array([tuple(uv[i].uv) for i in range(len(uv))], np.float32)
    return v, polys, loops, uvs


def build(name, R, Hgt, dens, srange, squash, rag, slot, data, rng):
    area = math.pi * R * R
    n = int(area * dens)
    verts, faces, fuv = [], [], []
    base = 0
    # ragged outline: radius modulated by 3 low harmonics (a mat is not a disc)
    ph = rng.uniform(0, 2 * math.pi, 3)
    def edge(a):
        return R * (1 + rag * (.5 * np.sin(2 * a + ph[0]) + .3 * np.sin(3 * a + ph[1]) + .2 * np.sin(5 * a + ph[2])))
    placed = 0
    while placed < n:
        a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform()) * R * (1 + rag)
        e = edge(a)
        if r > e:
            continue
        q = r / e
        z = Hgt * (1 - q * q) ** .7                                  # low dome surface
        # surface normal of the dome (tilts strands outwards near the rim)
        dz = Hgt * .7 * (1 - q * q) ** -.3 * 2 * q / max(e, 1e-3) if q < .999 else Hgt * 4
        nrm = np.array([math.cos(a) * dz, math.sin(a) * dz, 1.]); nrm /= np.linalg.norm(nrm)
        v, polys, loops, uvs = data[int(rng.integers(len(data)))]
        s = rng.uniform(*srange)
        yaw = rng.uniform(0, 2 * math.pi)
        cy, sy = math.cos(yaw), math.sin(yaw)
        P = v * [s, s, s * squash * rng.uniform(.8, 1.2)]
        P = P @ np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]], np.float32)
        # rotate z-up onto the normal plus a random lean
        lean = rng.normal(0, .25, 2)
        up = nrm + np.array([lean[0], lean[1], 0.]); up /= np.linalg.norm(up)
        k = np.cross([0, 0, 1.], up); sk = np.linalg.norm(k); ck = up[2]
        if sk > 1e-6:
            k /= sk; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Rm = np.eye(3) + sk * K + (1 - ck) * K @ K
            P = P @ Rm.T
        P = P + [r * math.cos(a), r * math.sin(a), z - .006]         # sink the base slightly into the dome
        verts.append(P)
        for f, lp in zip(polys, loops):
            faces.append([base + i for i in f]); fuv.append(uvs[lp])
        base += len(v); placed += 1
    V = np.concatenate(verts)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], faces)
    me.update()
    uvl = me.uv_layers.new(name='UVMap')
    flat = np.concatenate(fuv).astype(np.float32)
    assert len(flat) == len(uvl.data)
    uvl.data.foreach_set('uv', flat.ravel())
    mat = bpy.data.materials.get(slot) or bpy.data.materials.new(slot)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, n


def main():
    data = [strand_data(s) for s in STRANDS if s in bpy.data.objects]
    assert data, 'moss_01 strands missing'
    manifest = dict(source=str(source), license='CC0-1.0', source_lod=1, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    generator='tools/build_moss_cushions_v1_blender.py', assets=[])
    for i, (name, R, H, dens, sr, sq, rag, slot) in enumerate(VARIANTS):
        rng = np.random.default_rng(1009 + i)
        ob, n = build(name, R, H, dens, sr, sq, rag, slot, data, rng)
        bpy.ops.object.select_all(action='DESELECT')
        ob.select_set(True); bpy.context.view_layer.objects.active = ob
        target = folder / f'{name}.fbx'
        bpy.ops.export_scene.fbx(filepath=str(target), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        xyz = np.array([tuple(v.co) for v in ob.data.vertices])
        manifest['assets'].append(dict(name=name, file=str(target), height_m=float(ob.dimensions.z), dimensions_m=list(ob.dimensions),
                                       footprint_radius_m=float(np.linalg.norm(xyz[:, :2], axis=1).max()), polygons=len(ob.data.polygons),
                                       strands=n, materials=[slot]))
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('TRUTHTRACKS_MOSS_CUSHIONS_EXPORTED', folder, [a['polygons'] for a in manifest['assets']])


main()
