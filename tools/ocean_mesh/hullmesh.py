"""MIT. Load an exported hull (tools/ocean_mesh/ue_export_hulls.py output) and build a Mitsuba 3 scene for GPU ray casting."""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
from pathlib import Path

import numpy as np

EXPORT = Path(str(WORK_ROOT / 'Runs/mesh_v1/export'))


def ensure_export(root=EXPORT):
    """First use on a machine: export every hull from the Unreal assets (tools/ocean_mesh/ue_export_hulls.py, headless
    UnrealEditor-Cmd under tools/ue_lock.py). Later calls reuse <root>."""
    root = Path(root)
    if (root / '.complete').is_file():
        return root
    import os
    import subprocess
    from tt_paths import REPO_ROOT, UE_EDITOR_CMD
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TT_MESH_OUT=str(root))
    py = REPO_ROOT / '.venv/Scripts/python.exe'
    cmd = [str(py if py.is_file() else _tt_sys.executable), str(REPO_ROOT / 'tools/ue_lock.py'), '--label', 'hulls', '--', str(UE_EDITOR_CMD),
           str(REPO_ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + str(REPO_ROOT / 'tools/ocean_mesh/ue_export_hulls.py'),
           '-unattended', '-nullrhi', '-nosplash']
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, env=env)
    if not any(root.glob('*/verts.f32')):
        raise RuntimeError(f'hull export produced nothing in {root} (see the editor log in Saved/Logs)')
    (root / '.complete').write_text('ok')
    return root


def load(hull, root=EXPORT):
    if Path(root) == EXPORT and not (Path(root) / hull / 'verts.f32').is_file():
        ensure_export(root)
    d = Path(root) / hull
    v = np.fromfile(d / 'verts.f32', '<f4').reshape(-1, 3).astype(np.float64)
    t = np.fromfile(d / 'tris.i32', '<i4').reshape(-1, 3)
    m = np.fromfile(d / 'mat.i16', '<i2')
    meta = json.loads((d / 'meta.json').read_text())
    return v, t, m, meta


def weld(v, t, tol=1e-4):
    """merge duplicate vertices (Unreal splits them at UV / normal seams) so the mesh is closed where it is closed"""
    q = np.round(v / tol).astype(np.int64)
    u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.reshape(-1)[t]


def mitsuba_mesh(v, t, name='hull'):
    import mitsuba as mi
    m = mi.Mesh(name, vertex_count=len(v), face_count=len(t), has_vertex_normals=False, has_vertex_texcoords=False)
    p = mi.traverse(m)
    p['vertex_positions'] = mi.Float(np.ascontiguousarray(v, np.float32).ravel())
    p['faces'] = mi.UInt32(np.ascontiguousarray(t, np.uint32).ravel())
    p.update()
    return m
