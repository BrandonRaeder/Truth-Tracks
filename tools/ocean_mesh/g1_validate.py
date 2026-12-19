"""MIT. G1: the ray tracer (rtsar.py) against textbook physical-optics RCS of canonical PEC shapes at 9.8 GHz.
Pass: every case within 1 dB of the formula at its peak, and the plate's angular pattern within 1 dB down to -20 dB below peak."""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtsar  # noqa: E402
if '--gpu' in sys.argv:
    import rtsar_gpu
    rtsar.Tracer = rtsar_gpu.TracerGPU
OUT_TAG = '_gpu' if '--gpu' in sys.argv else ''

OUT = Path(str(WORK_ROOT / 'Runs/mesh_v1/g1'))
OUT.mkdir(parents=True, exist_ok=True)
FC = 9.8e9
LAM = rtsar.C0 / FC
K = 2 * math.pi / LAM


def db(x):
    return 10 * math.log10(max(x, 1e-30))


def quad(p0, p1, p2, p3):
    v = np.array([p0, p1, p2, p3], float)
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def grid_quad(origin, ea, eb, na, nb):
    """flat rectangle subdivided na x nb (two triangles per cell)"""
    o, ea, eb = map(np.asarray, (origin, ea, eb))
    i, j = np.meshgrid(np.arange(na + 1), np.arange(nb + 1), indexing='ij')
    v = o + (i[..., None] / na) * ea + (j[..., None] / nb) * eb
    v = v.reshape(-1, 3)
    idx = lambda a, b: a * (nb + 1) + b  # noqa: E731
    t = []
    for a in range(na):
        for b in range(nb):
            t += [[idx(a, b), idx(a + 1, b), idx(a + 1, b + 1)], [idx(a, b), idx(a + 1, b + 1), idx(a, b + 1)]]
    return v, np.array(t)


def icosphere(r, n_sub):
    p = (1 + 5 ** .5) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
         (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(n_sub):
        cache, nf = {}, []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v) * r, np.array(f)


def cylinder(r, L, n_ang, n_len):
    th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    z = np.linspace(-L / 2, L / 2, n_len + 1)
    v = np.array([[r * math.cos(a), r * math.sin(a), zz] for zz in z for a in th])
    t = []
    for i in range(n_len):
        for j in range(n_ang):
            a, b = i * n_ang + j, i * n_ang + (j + 1) % n_ang
            c, d = a + n_ang, b + n_ang
            t += [[a, b, d], [a, d, c]]
    return v, np.array(t)


def dir_from(az_deg, el_deg):
    """propagation direction for a radar at azimuth az, elevation el above the target (pointing from radar to target)"""
    a, e = math.radians(az_deg), math.radians(el_deg)
    return -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def run():
    res = []
    # 1. square plate 1 x 1 m in the x = 0 plane, rotated view about z: pattern vs PO formula
    a = 1.0
    v, t = grid_quad((0, -a / 2, -a / 2), (0, a, 0), (0, 0, a), 4, 4)
    tr = rtsar.Tracer([(v, t, 'pec')], FC)
    pat = []
    for th in np.arange(0.0, 20.01, 0.25):
        sc = tr.scatterers(dir_from(th, 0.0), ds=0.05, max_bounces=1)
        sim = tr.rcs(sc)
        s = math.sin(math.radians(th))
        ref = 4 * math.pi * (a * a / LAM) ** 2 * math.cos(math.radians(th)) ** 2 * (np.sinc(2 * a * s / LAM)) ** 2
        pat.append((float(th), db(sim), db(ref)))
    pk = 4 * math.pi * (a * a / LAM) ** 2
    errs = [abs(p[1] - p[2]) for p in pat if p[2] > db(pk) - 20]
    res.append(dict(case='plate 1x1 m, normal', sim_dbsm=pat[0][1], ref_dbsm=pat[0][2], err_db=pat[0][1] - pat[0][2],
                    pattern_max_err_db_within_20db=max(errs)))
    # ds convergence on the plate at 7 deg (a sidelobe region)
    for ds in (0.2, 0.1, 0.05, 0.02):
        sc = tr.scatterers(dir_from(7.0, 0.0), ds=ds, max_bounces=1)
        s = math.sin(math.radians(7.0))
        ref = 4 * math.pi * (a * a / LAM) ** 2 * math.cos(math.radians(7.0)) ** 2 * (np.sinc(2 * a * s / LAM)) ** 2
        res.append(dict(case='plate at 7 deg (sidelobe), ds %.2f m' % ds, sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref), err_db=db(tr.rcs(sc)) - db(ref)))
    # 2. 90 deg dihedral, faces a = 0.5 m wide, b = 1 m long (fold along z), viewed on its symmetry axis
    aa, bb = 0.5, 1.0
    v1, t1 = grid_quad((0, 0, -bb / 2), (aa, 0, 0), (0, 0, bb), 4, 4)
    v2, t2 = grid_quad((0, 0, -bb / 2), (0, aa, 0), (0, 0, bb), 4, 4)
    v = np.vstack([v1, v2])
    t = np.vstack([t1, t2 + len(v1)])
    tr = rtsar.Tracer([(v, t, 'pec')], FC)
    sc = tr.scatterers(dir_from(45.0, 0.0), ds=0.02, max_bounces=3)
    ref = 8 * math.pi * aa ** 2 * bb ** 2 / LAM ** 2
    res.append(dict(case='dihedral 90 deg, 0.5 x 1 m faces, symmetric', sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref), err_db=db(tr.rcs(sc)) - db(ref),
                    share_double_bounce=float(np.sum(np.abs(sc['a'][sc['nb'] == 2]) ** 2) / np.sum(np.abs(sc['a']) ** 2))))
    # dihedral off-axis by 10 deg (double bounce stays strong: the retro-reflecting property)
    sc = tr.scatterers(dir_from(55.0, 0.0), ds=0.02, max_bounces=3)
    phi = math.radians(10.0)
    ref_off = 16 * math.pi * (aa * bb / LAM) ** 2 * math.sin(math.radians(45) - phi) ** 2   # Knott PO: 2-bounce, 45-phi < 45
    res.append(dict(case='dihedral 10 deg off symmetric axis', sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref_off), err_db=db(tr.rcs(sc)) - db(ref_off)))
    # 3. triangular trihedral, edge a = 0.5 m, on its symmetry axis
    e = 0.5
    o = np.zeros(3)
    tri = lambda p, q: (np.array([o, p, q]), np.array([[0, 1, 2]]))  # noqa: E731
    parts = [tri(np.array([e, 0, 0]), np.array([0, e, 0])), tri(np.array([0, e, 0]), np.array([0, 0, e])), tri(np.array([0, 0, e]), np.array([e, 0, 0]))]
    v = np.vstack([p[0] for p in parts])
    t = np.vstack([p[1] + 3 * i for i, p in enumerate(parts)])
    tr = rtsar.Tracer([(v, t, 'pec')], FC)
    sc = tr.scatterers(-np.array([1, 1, 1]) / math.sqrt(3), ds=0.01, max_bounces=4)
    ref = 4 * math.pi * e ** 4 / (3 * LAM ** 2)
    res.append(dict(case='triangular trihedral, edge 0.5 m, symmetric', sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref), err_db=db(tr.rcs(sc)) - db(ref)))
    # 4. sphere r = 1 m
    v, t = icosphere(1.0, 6)
    tr = rtsar.Tracer([(v, t, 'pec')], FC)
    vals = [tr.rcs(tr.scatterers(dir_from(az, el), ds=0.01, max_bounces=1)) for az, el in ((0, 0), (17, 23), (41, -12))]
    ref = math.pi
    res.append(dict(case='sphere r 1 m (mean of 3 looks, %d facets)' % len(t), sim_dbsm=db(np.mean(vals)), ref_dbsm=db(ref),
                    err_db=db(np.mean(vals)) - db(ref), spread_db=db(max(vals)) - db(min(vals))))
    # 5. cylinder r 0.5 m, L 2 m, broadside
    v, t = cylinder(0.5, 2.0, 720, 4)
    tr = rtsar.Tracer([(v, t, 'pec')], FC)
    sc = tr.scatterers(dir_from(0.3, 0.0), ds=0.01, max_bounces=1)
    ref = 2 * math.pi * 0.5 * 2.0 ** 2 / LAM
    res.append(dict(case='cylinder r 0.5 m, L 2 m, broadside', sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref), err_db=db(tr.rcs(sc)) - db(ref)))
    # 6. wall on sea: 1 m tall, 2 m long PEC wall standing on a flat sea plane, radar at 45 deg elevation facing the wall
    vw, tw = grid_quad((0, -1, 0), (0, 2, 0), (0, 0, 1), 2, 2)
    vs, ts = grid_quad((-0.01, -3, 0), (6, 0, 0), (0, 6, 0), 2, 2)
    vs = vs + np.array([-0.0, 0, 0])
    vs[:, 0] = -vs[:, 0] + 0.0      # sea in front of the wall (x < 0... radar side is +x)
    vs, ts = grid_quad((0.0, -3, 0), (6, 0, 0), (0, 6, 0), 2, 2)
    tr = rtsar.Tracer([(vw, tw, 'pec'), (vs, ts, 'sea')], FC)
    for pol in ('VV', 'HH'):
        sc = tr.scatterers(dir_from(0.0, 45.0), ds=0.02, max_bounces=3, pol=pol)
        g = rtsar.fresnel(math.cos(math.radians(45)), tr.eps_sea, pol)
        ref = 8 * math.pi * (1.0 * 2.0) ** 2 / LAM ** 2 * abs(g) ** 2     # 90 deg dihedral (wall x sea), 1 x 2 m faces, x |Gamma|^2
        res.append(dict(case='1 x 2 m wall on calm sea, 45 deg, %s (dihedral x |Fresnel|^2)' % pol, sim_dbsm=db(tr.rcs(sc)), ref_dbsm=db(ref),
                        err_db=db(tr.rcs(sc)) - db(ref), fresnel_abs=float(abs(g))))
    (OUT / ('g1_results%s.json' % OUT_TAG)).write_text(json.dumps(dict(results=res, plate_pattern=pat, eps_sea=str(tr.eps_sea)), indent=1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    pa = np.array(pat)
    ax[0].plot(pa[:, 0], pa[:, 2], 'k-', lw=2, label='PO formula')
    ax[0].plot(pa[:, 0], pa[:, 1], 'r--', lw=1.3, label='ray tracer')
    ax[0].set_ylim(db(pk) - 45, db(pk) + 3)
    ax[0].set_xlabel('angle off normal (deg)')
    ax[0].set_ylabel('RCS (dBsm)')
    ax[0].set_title('1 x 1 m plate, 9.8 GHz')
    ax[0].legend()
    ax[1].axis('off')
    rows = [[r['case'][:52], '%.2f' % r['ref_dbsm'], '%.2f' % r['sim_dbsm'], '%+.2f' % r['err_db']] for r in res]
    tb = ax[1].table(cellText=rows, colLabels=['case', 'formula dBsm', 'ray tracer dBsm', 'error dB'], loc='center', colWidths=[0.6, 0.14, 0.15, 0.11])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 1.35)
    fig.tight_layout()
    fig.savefig(OUT / ('g1_validation%s.png' % OUT_TAG), dpi=110)
    for r in res:
        print('%-62s ref %7.2f  sim %7.2f  err %+6.2f dB' % (r['case'][:62], r['ref_dbsm'], r['sim_dbsm'], r['err_db']))
    print('plate pattern max err within 20 dB of peak: %.2f dB' % res[0]['pattern_max_err_db_within_20db'])


run()
