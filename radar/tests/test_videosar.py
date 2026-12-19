import os

import numpy as np
import pytest

from rfecho import cphd_io as cio, movers as mv, moving_sim, regeom, videosar as vs
from rfecho.scene import synthetic_port
from rfecho.synth import synth_fx

HEAD = os.path.join(os.path.dirname(__file__), "..", "runs", "thacker", "head.cphd")


def _point_mover(v=(10.0, 0.0), p0=(-3.0, 30.0), dur=0.6):
    T = np.linspace(0, dur, int(dur * 120) + 1)
    pos = np.zeros((1, len(T), 3))
    pos[0, :, 0] = p0[0] + v[0] * T
    pos[0, :, 1] = p0[1] + v[1] * T
    quat = np.zeros((1, len(T), 4))
    quat[..., 0] = 1
    return mv.MoverSet(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), np.zeros(1, int), np.zeros(1, int),
                       np.array([2], np.uint8), [mv.Body("pt", 0, None, "rigid", np.zeros(3), np.array([0, 0, 1.0]))],
                       T, pos, quat)


@pytest.fixture(scope="module")
def setup():
    if not os.path.exists(HEAD):
        pytest.skip("no test collect")
    sc = synthetic_port(size_m=200)
    col = cio.load_collect(HEAD)
    col = regeom.retarget(col, *sc.origin_llh)
    prf = 1 / np.median(np.diff(col.pvp["TxTime"]))
    col = cio.decimate(col, pulse_step=1, sample_step=128, pulse_slice=slice(0, int(0.5 * prf)))
    M = _point_mover()
    ecef = sc.origin_ecef + np.array([[0.0, 0.0, 0.0]]) @ sc.enu_basis
    s_stat, _ = synth_fx(col, ecef, np.ones(1, np.complex64), device="cpu", progress=False)
    s_mov, _ = synth_fx(col, np.zeros((0, 3)), np.zeros(0, np.complex64), movers=M, scene=sc, device="cpu",
                        progress=False)
    return sc, col, M, s_stat + s_mov


def test_sinc_interp_exact_on_samples_and_bandlimited():
    n, r = 64, 4
    t = np.arange((n - 1) * r + 1) / r
    x = np.exp(2j * np.pi * 0.07 * t)[:, None] * np.ones((1, 3))
    y = moving_sim.sinc_interp_slow_time(x[::r].astype(np.complex64), r)
    assert np.allclose(y[::r], x[::r], atol=1e-6)
    mid = slice(20 * r, 40 * r)
    assert np.abs(y[mid] - x[mid]).max() < 1e-2


def test_actor_track_matches_pose():
    M = _point_mover()
    t = np.linspace(0, 0.6, 9)
    P, R = M.actor_track(0, t)
    for k in range(len(t)):
        R0, T0 = M.actor_pose(t[k])
        assert np.allclose(P[k], T0[0]) and np.allclose(R[k], R0[0])


def test_inactive_actor_is_silent():
    M = _point_mover()
    M.active = np.zeros((1, len(M.times)), bool)
    M._body_actor = np.array([0])
    dev = M.device_arrays(np, "X", "VV")
    _, amp = M.scatterers(np, dev, 0.1, np.array([0, 0, 5e5]), np.eye(3), np.zeros(3))
    assert np.all(amp == 0)


def test_static_point_focuses_and_mbp_refocuses_mover(setup):
    sc, col, M, sig = setup
    geo = vs.Geometry.from_collect(col)
    n = col.num_vectors
    grid, shp, xs, ys = vs.ground_grid(sc, col.srp, 16, 0.5, height=0.0)
    prof, L = vs.range_compress(sig, geo, 0, n)
    img = np.abs(vs.backproject(prof, L, geo, 0, n, grid).reshape(shp))
    i, j = np.unravel_index(np.argmax(img), shp)
    assert abs(xs[j]) <= 0.5 and abs(ys[i]) <= 0.5
    tc = 0.5 * (geo.t[0] + geo.t[-1])
    ic = int(np.argmin(np.abs(geo.t - tc)))
    P, R = M.actor_track(0, geo.t)
    chip, cs = vs.chip_grid(P[ic], 10, 0.25, sc, col.srp)
    track = vs.mbp(sig, geo, chip, 0, n, vs.track_xform(sc, col.srp, P, R, ic), device="cpu")
    still = vs.mbp(sig, geo, chip, 0, n, vs.cv_xform(sc, [0, 0, 0], geo.t, tc), device="cpu")
    a = np.abs(track).reshape(cs)
    k = np.unravel_index(np.argmax(a), cs)
    off = np.hypot(k[1] - (cs[1] - 1) / 2, k[0] - (cs[0] - 1) / 2) * 0.25
    assert off <= 0.5
    assert np.abs(track).max() > 3 * np.abs(still).max()


def test_cached_video_equals_direct_sum(setup):
    sc, col, M, sig = setup
    geo = vs.Geometry.from_collect(col)
    grid, shp, _, _ = vs.ground_grid(sc, col.srp, 6, 1.0, height=0.0)
    plan = vs.plan_frames(geo, cpi_s=0.2, step_s=0.05)
    frames = vs.videosar(sig, geo, grid, plan, taper=False, device="cpu", progress=False)
    k = 2
    p0, p1 = plan.starts[k] * plan.block, (plan.starts[k] + plan.n_blocks) * plan.block
    prof, L = vs.range_compress(sig, geo, p0, p1)
    direct = vs.backproject(prof, L, geo, p0, p1, grid)
    assert np.allclose(frames[k], direct, rtol=1e-3, atol=1e-3 * np.abs(direct).max())


def _box_mover(c=(0.0, 0.0, 10.0), size=(6.0, 4.0, 3.0), step=0.35, v=(0.0, 0.0), dur=0.6):
    """Surface samples of a box (body-local about its centre) moving at v from c."""
    hx, hy, hz = (s / 2 for s in size)
    g = lambda h: np.arange(-h, h + 1e-9, step)
    pts, nrm = [], []
    for ax, h in enumerate((hx, hy, hz)):
        o = [g(hx), g(hy), g(hz)]
        for sgn in (-1, 1):
            o[ax] = np.array([sgn * h])
            P = np.stack(np.meshgrid(*o, indexing="ij"), -1).reshape(-1, 3)
            n = np.zeros_like(P)
            n[:, ax] = sgn
            pts.append(P)
            nrm.append(n)
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    T = np.linspace(0, dur, int(dur * 120) + 1)
    pos = np.zeros((1, len(T), 3))
    pos[0] = np.asarray(c) + np.outer(T, [v[0], v[1], 0.0])
    quat = np.zeros((1, len(T), 4))
    quat[..., 0] = 1
    return mv.MoverSet(pts, nrm, np.zeros(len(pts), int), np.full(len(pts), 2), np.zeros(len(pts), np.uint8),
                       [mv.Body("box", 0, None, "rigid", np.zeros(3), np.array([0, 0, 1.0]))], T, pos, quat,
                       spacing_m=step), np.asarray(size)


def _ray_box_shadow(enu, tx_enu, P, R, size):
    """Exact: does the ray from each ENU point towards the antenna cross the box (centre P, rotation R)?"""
    d = tx_enu - enu
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x, dl = (enu - P) @ R, d @ R                 # box frame
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-size / 2 - x) / dl, (size / 2 - x) / dl
    tn, tf = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
    return (tn <= tf) & (tf > 0)


def _yaw(M, deg):
    a = np.radians(deg) / 2
    M.quat[..., 0], M.quat[..., 3] = np.cos(a), np.sin(a)
    return M


def test_mover_shadow_matches_ray_box(setup):
    from scipy import ndimage

    from rfecho.mover_shadow import ShadowedMovers

    sc, col, _, _ = setup
    e, n = np.meshgrid(np.arange(-40, 40, 0.5), np.arange(-40, 40, 0.5))
    enu = np.stack([e.ravel(), n.ravel(), np.zeros(e.size)], 1)
    ecef = sc.origin_ecef + enu @ sc.enu_basis
    p = col.num_vectors // 2
    o = np.asarray(sc.origin_ecef) - np.asarray(col.srp)
    tx = np.asarray(col.pvp["TxPos"][p]) - np.asarray(col.srp)
    tx_enu = (tx - o) @ np.asarray(sc.enu_basis).T
    t = float(col.pvp["TxTime"][p] - col.pvp["TxTime"][0])
    for h, yaw in ((1.0, 0.0), (10.0, 37.0)):
        M, size = _box_mover(c=(0.0, 0.0, h + 1.5))
        _yaw(M, yaw)
        S = ShadowedMovers(M, ecef, np.ones(len(enu), np.complex64), sc, col, progress=False)
        assert 0 < S.info["shadow_candidates"] < len(enu)
        m = np.zeros(len(enu), bool)
        m[S.sel] = S.shadow_mask(np, S.device_arrays(np), t, tx, np.asarray(sc.enu_basis), o)
        R, P = M.actor_pose(t)
        exact = _ray_box_shadow(enu, tx_enu, P[0], R[0], size)
        ex = exact.reshape(e.shape)
        assert exact.sum() > 100
        assert not (ndimage.binary_erosion(ex).ravel() & ~m).any()          # no holes inside
        assert not (m & ~ndimage.binary_dilation(ex, iterations=2).ravel()).any()  # at most 1 m outside


def test_mover_shadow_darkens_image(setup):
    """The image of the shadowed scene matches one made with exact ray-box occlusion on every pulse (edge points
    hidden for part of the aperture included), and the shadow is clearly dark (its depth is set by the test
    collect's sidelobes, about -10 dB here)."""
    from scipy import ndimage

    from rfecho.mover_shadow import ShadowedMovers

    sc, col, _, _ = setup
    rng = np.random.default_rng(1)
    e, n = np.meshgrid(np.arange(-30, 30, 0.25), np.arange(-30, 30, 0.25))
    enu = np.stack([e.ravel(), n.ravel(), np.zeros(e.size)], 1)
    ecef = sc.origin_ecef + enu @ sc.enu_basis
    amp = np.exp(2j * np.pi * rng.random(len(enu))).astype(np.complex64)
    # a 12 x 8 x 4 m box hovering 5 m up: its shadow spans many resolution cells even on this coarse test collect
    M, size = _box_mover(c=(0.0, 0.0, 7.0), size=(12.0, 8.0, 4.0), step=0.5)
    B = np.asarray(sc.enu_basis)

    class ExactShadow(ShadowedMovers):
        def shadow_mask(self, xp, dev, t, tx_local, enu_to_local, origin_local):
            R, P = self.movers.actor_pose(t)
            tx = (np.asarray(tx_local) - np.asarray(origin_local)) @ B.T
            return _ray_box_shadow(self.cand_rel @ B.T, tx, P[0], R[0], size)

    s_open, colf, _ = moving_sim.synth_scene_with_movers(col, ecef, amp, None, sc, static_step=4, device="cpu",
                                                         progress=False)
    # the box's own echo, removed so only the static scene and its shadow remain
    s_box, _ = synth_fx(colf, np.zeros((0, 3)), np.zeros(0, np.complex64), movers=M, scene=sc, device="cpu",
                        progress=False)
    sig = {"open": s_open}
    for name, mset in (("model", ShadowedMovers), ("exact", ExactShadow)):
        s_sh, _ = synth_fx(colf, np.zeros((0, 3)), np.zeros(0, np.complex64),
                           movers=mset(M, ecef, amp, sc, colf, progress=False), scene=sc, device="cpu", progress=False)
        sig[name] = s_open + s_sh - s_box
    geo = vs.Geometry.from_collect(colf)
    grid, shp, xs, ys = vs.ground_grid(sc, colf.srp, 40, 0.5, height=0.0)

    def power(x):
        prof, L = vs.range_compress(x, geo, 0, colf.num_vectors)
        return np.abs(vs.backproject(prof, L, geo, 0, colf.num_vectors, grid).reshape(shp)) ** 2

    img = {k: power(v) for k, v in sig.items()}
    p = colf.num_vectors // 2
    tx_enu = (np.asarray(colf.pvp["TxPos"][p]) - sc.origin_ecef) @ B.T
    R, P = M.actor_pose(float(colf.pvp["TxTime"][p] - colf.pvp["TxTime"][0]))
    X, Y = np.meshgrid(xs, ys)
    g = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    core = ndimage.binary_erosion(_ray_box_shadow(g, tx_enu, P[0], R[0], size).reshape(shp), iterations=4)
    assert core.sum() > 50
    db = lambda k: 10 * np.log10(img[k][core].mean() / img["open"][core].mean())
    print(f"shadow / open ground: model {db('model'):.1f} dB, exact per-pulse occlusion {db('exact'):.1f} dB")
    assert db("exact") < -6
    assert abs(db("model") - db("exact")) < 1.0


def test_mover_shadow_thread_safe(setup):
    """The CPU synth evaluates pulses in parallel threads: masks must not depend on that."""
    from concurrent.futures import ThreadPoolExecutor

    from rfecho.mover_shadow import ShadowedMovers

    sc, col, _, _ = setup
    e, n = np.meshgrid(np.arange(-30, 30, 0.5), np.arange(-30, 30, 0.5))
    enu = np.stack([e.ravel(), n.ravel(), np.zeros(e.size)], 1)
    ecef = sc.origin_ecef + enu @ sc.enu_basis
    M, _ = _box_mover(c=(0.0, 0.0, 7.0), size=(12.0, 8.0, 4.0), step=0.5, v=(20.0, 0.0))
    S = ShadowedMovers(M, ecef, np.ones(len(enu), np.complex64), sc, col, progress=False)
    dev = S.device_arrays(np)
    o = np.asarray(sc.origin_ecef) - np.asarray(col.srp)
    B = np.asarray(sc.enu_basis)
    pulses = np.linspace(0, col.num_vectors - 1, 64).astype(int)

    def mask(p):
        tx = np.asarray(col.pvp["TxPos"][p]) - np.asarray(col.srp)
        return S.shadow_mask(np, dev, float(col.pvp["TxTime"][p] - col.pvp["TxTime"][0]), tx, B, o)

    seq = [mask(p) for p in pulses]
    with ThreadPoolExecutor(16) as ex:
        par = list(ex.map(mask, np.repeat(pulses, 4)))
    assert all(np.array_equal(par[4 * k + j], seq[k]) for k in range(len(pulses)) for j in range(4))


def test_gpu_batched_movers_match_per_pulse(setup, monkeypatch):
    """mover_gpu (batched fused kernels) == the per-pulse cupy path, with shadows, a rotor and an inactive span."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
        import cufinufft  # noqa: F401
    except Exception:
        pytest.skip("no GPU")
    from rfecho import mover_gpu
    from rfecho.mover_shadow import ShadowedMovers

    sc, col, _, _ = setup
    M, _ = _box_mover(c=(0.0, 0.0, 6.0), v=(4.0, 1.0))
    _yaw(M, 25.0)
    # second body: a rotor on the box, and an actor switched off for the first third of the collect
    n0 = len(M.pts)
    M.pts = np.concatenate([M.pts, M.pts[:200] * 0.3])
    M.nrm = np.concatenate([M.nrm, M.nrm[:200]])
    M.body = np.concatenate([M.body, np.ones(200, np.int64)])
    M.mat = np.concatenate([M.mat, M.mat[:200]])
    M.edge = np.concatenate([M.edge, np.full(200, 2, np.uint8)])
    M.phase = np.concatenate([M.phase, M.phase[:200]])
    M.bodies.append(mv.Body("rotor", 0, 0, "rotor", np.array([0.0, 0.0, 2.0]), np.array([0, 0, 1.0]), 7.0, 0.3))
    M._body_actor = np.array([0, 0])
    M._order = M._topo_order()
    M.active = np.ones((1, len(M.times)), bool)
    M.active[0, : len(M.times) // 3] = False
    assert len(M) == n0 + 200
    e, n = np.meshgrid(np.arange(-30, 30, 0.5), np.arange(-30, 30, 0.5))
    enu = np.stack([e.ravel(), n.ravel(), np.zeros(e.size)], 1)
    ecef = sc.origin_ecef + enu @ sc.enu_basis
    amp = np.exp(2j * np.pi * np.random.default_rng(1).random(len(enu))).astype(np.complex64)
    for movers in (M, ShadowedMovers(M, ecef, amp, sc, col, progress=False)):
        assert mover_gpu.supported(movers, "double")
        kw = dict(movers=movers, scene=sc, device="gpu", progress=False, eps=1e-9)
        new, _ = synth_fx(col, np.zeros((0, 3)), np.zeros(0, np.complex64), **kw)
        monkeypatch.setenv("RFECHO_MOVER_BATCH", "0")
        old, _ = synth_fx(col, np.zeros((0, 3)), np.zeros(0, np.complex64), **kw)
        monkeypatch.delenv("RFECHO_MOVER_BATCH")
        assert np.abs(old).max() > 0
        assert np.linalg.norm(new - old) < 1e-5 * np.linalg.norm(old)
