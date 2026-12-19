"""MIT. G0: export the LOD0 render geometry of every ship hull in data/assets/vehicles/fleet_catalog.json straight from the
Unreal assets (the meshes Unreal draws), for the radar ray tracer and for the labels. Run inside the editor:

    UnrealEditor-Cmd.exe TruthTracks.uproject -run=pythonscript -script="tools/ocean_mesh/ue_export_hulls.py" -unattended -nullrhi

Per hull, in <out>/<hull>/: verts.f32 (N,3) and tris.i32 (M,3) in the catalogue frame FLU metres (x forward, y port, z up,
still-water plane at z = 0, parts placed at position_flu_m), mat.i16 (M,) material index per triangle, meta.json (asset paths,
material slot names and material asset paths, counts, bounds). Unreal is left-handed (x fwd, y right, z up, cm), so y is negated
and the triangle winding reversed to keep outward normals.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
import os
import struct
import sys
import time

import unreal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.environ.get('TT_MESH_OUT', str(WORK_ROOT / 'Runs/mesh_v1/export'))


def log(*a):
    unreal.log('[ue_export_hulls] ' + ' '.join(str(x) for x in a))


def part_geometry(mesh, pos_flu):
    vs, ts, ms, slots = [], [], [], []
    n_sec = mesh.get_num_sections(0)
    mats = mesh.static_materials
    for s in range(n_sec):
        v, t, n, uv, tg = unreal.ProceduralMeshLibrary.get_section_from_static_mesh(mesh, 0, s)
        try:
            mi = int(unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem).get_lod_material_slot(mesh, 0, s))
        except Exception:
            mi = s
        base = len(vs)
        for p in v:
            vs.append((p.x / 100.0 + pos_flu[0], -p.y / 100.0 + pos_flu[1], p.z / 100.0 + pos_flu[2]))
        for k in range(0, len(t), 3):
            ts.append((base + t[k], base + t[k + 2], base + t[k + 1]))   # reversed winding for the y flip
            ms.append(mi)
    for m in mats:
        mi = m.material_interface
        slots.append(dict(slot=str(m.material_slot_name), material=mi.get_path_name() if mi else None))
    return vs, ts, ms, slots, n_sec


def main():
    cat = json.load(open(os.path.join(ROOT, 'data/assets/vehicles/fleet_catalog.json')))['models']
    only = [s for s in os.environ.get('TT_MESH_ONLY', '').split(',') if s]
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for hid, h in cat.items():
        if h.get('class_name') != 'ship' or (only and hid not in only):
            continue
        t0 = time.time()
        V, T, M, parts = [], [], [], []
        ok = True
        for pname, p in h['parts'].items():
            path = p['path'].split('.')[0]
            mesh = unreal.EditorAssetLibrary.load_asset(path)
            if mesh is None or not isinstance(mesh, unreal.StaticMesh):
                log('MISSING', hid, pname, path)
                ok = False
                continue
            pos = [float(x) for x in str(p.get('position_flu_m', '0 0 0')).split()] if isinstance(p.get('position_flu_m'), str) else list(p.get('position_flu_m') or [0, 0, 0])
            vs, ts, ms, slots, n_sec = part_geometry(mesh, pos)
            off = len(V)
            V += vs
            T += [(a + off, b + off, c + off) for a, b, c in ts]
            m_off = sum(len(q['slots']) for q in parts)
            M += [m + m_off for m in ms]
            parts.append(dict(part=pname, asset=path, sections=n_sec, slots=slots, vertices=len(vs), triangles=len(ts),
                              lod0_triangles_reported=mesh.get_num_triangles(0) if hasattr(mesh, 'get_num_triangles') else None))
        if not V:
            summary[hid] = dict(ok=False)
            continue
        d = os.path.join(OUT, hid)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'verts.f32'), 'wb') as f:
            f.write(struct.pack('<%df' % (3 * len(V)), *[c for p in V for c in p]))
        with open(os.path.join(d, 'tris.i32'), 'wb') as f:
            f.write(struct.pack('<%di' % (3 * len(T)), *[c for p in T for c in p]))
        with open(os.path.join(d, 'mat.i16'), 'wb') as f:
            f.write(struct.pack('<%dh' % len(M), *M))
        lo = [min(p[i] for p in V) for i in range(3)]
        hi = [max(p[i] for p in V) for i in range(3)]
        meta = dict(hull=hid, frame='FLU metres, still water z=0', vertices=len(V), triangles=len(T), bounds_flu_m=[lo, hi],
                    catalogue=dict(length_m=h.get('length_m'), beam_m=h.get('beam_m'), draft_m=h.get('draft_m'), height_m=h.get('height_m')),
                    parts=parts, complete=ok, export_s=round(time.time() - t0, 2), source='Unreal LOD0 render geometry (ProceduralMeshLibrary.get_section_from_static_mesh)')
        json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
        summary[hid] = dict(ok=ok, vertices=len(V), triangles=len(T), size_m=[hi[i] - lo[i] for i in range(3)])
        log(hid, len(V), len(T), ['%.2f' % (hi[i] - lo[i]) for i in range(3)])
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    log('done', len(summary))


main()
