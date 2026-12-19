"""MIT. G0 contact sheet: every exported hull ray-cast from above (plan view, the label's view) and from the side, shaded by facet
normal, with the catalogue length / beam / height and the triangle count. Same geometry the radar ray tracer will use."""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mitsuba as mi  # noqa: E402

mi.set_variant('cuda_ad_mono')
import drjit as dr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import hullmesh as H  # noqa: E402


def cast(scene, lo, hi, view, res_px=700):
    """orthographic ray cast; view 'top' looks down -z (x right, y up), 'side' looks from starboard (+y) toward port (x right, z up)"""
    span = hi - lo
    if view == 'top':
        a, b, w, h = 0, 1, span[0], span[1]
    else:
        a, b, w, h = 0, 2, span[0], span[2]
    sc = res_px / w
    nx, ny = res_px, max(int(h * sc), 4)
    u = (np.arange(nx) + .5) / sc + lo[a]
    vv = (np.arange(ny) + .5) / sc + lo[b]
    U, V = np.meshgrid(u, vv)
    o = np.zeros((U.size, 3), np.float32)
    o[:, a], o[:, b] = U.ravel(), V.ravel()
    if view == 'top':
        o[:, 2] = hi[2] + 10
        d = (0, 0, -1)
    else:
        o[:, 1] = lo[1] - 10
        d = (0, 1, 0)
    ray = mi.Ray3f(mi.Point3f(o[:, 0], o[:, 1], o[:, 2]), mi.Vector3f(*[np.full(len(o), x, np.float32) for x in d]))
    si = scene.ray_intersect(ray)
    n = np.stack([np.array(si.n[i]) for i in range(3)], 1)
    ok = np.array(si.is_valid())
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    s = np.where(ok, 0.25 + 0.75 * np.abs(n @ light), 1.0)
    return s.reshape(ny, nx), (lo[a], hi[a], lo[b], hi[b])


def main(out):
    hulls = sorted(json.loads((H.EXPORT / 'summary.json').read_text()), key=lambda k: -json.loads((H.EXPORT / k / 'meta.json').read_text())['catalogue']['length_m'])
    fig, axs = plt.subplots(len(hulls), 2, figsize=(14, 2.1 * len(hulls)), gridspec_kw=dict(width_ratios=[1, 1]))
    for r, k in enumerate(hulls):
        v, t, m, meta = H.load(k)
        scene = mi.load_dict({'type': 'scene', 'hull': H.mitsuba_mesh(v, t)})
        lo, hi = v.min(0), v.max(0)
        c = meta['catalogue']
        for j, view in enumerate(('top', 'side')):
            img, ext = cast(scene, lo, hi, view)
            ax = axs[r, j]
            ax.imshow(img, origin='lower', extent=ext, cmap='gray', vmin=0, vmax=1, aspect='equal')
            ax.set_yticks([])
            ax.tick_params(labelsize=7)
            if view == 'side':
                ax.axhline(0, color='tab:blue', lw=0.8)
        axs[r, 0].set_title('%s  L %.1f  B %.1f  H %.1f m  |  %d triangles' % (k, c['length_m'], c['beam_m'], c['height_m'], meta['triangles']),
                            fontsize=8, loc='left')
        axs[r, 1].set_title('side (blue = still water)', fontsize=7, loc='left')
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print('wrote', out)


main(sys.argv[1] if len(sys.argv) > 1 else str(WORK_ROOT / 'Runs/mesh_v1/g0_contact_sheet.png'))
