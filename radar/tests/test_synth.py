import pytest
import numpy as np
from types import SimpleNamespace
from rfecho.synth import synth_fx, synth_fx_direct


def fake_collect(n_pulses=16, ns=256, sgn=-1):
    srp = np.array([-2511668.457, -4677228.027, 3523007.324])
    up = srp / np.linalg.norm(srp)
    east = np.cross([0, 0, 1.0], up); east /= np.linalg.norm(east)
    north = np.cross(up, east)
    t = np.linspace(-2, 2, n_pulses)
    arp = srp[None] + 500e3 * up[None] + 450e3 * east[None] + (7000.0 * t)[:, None] * north[None]
    fx1, bw = 9.5e9, 600e6
    pvp = dict(TxPos=arp, RcvPos=arp, SRPPos=np.repeat(srp[None], n_pulses, 0),
               SC0=np.full(n_pulses, fx1), SCSS=np.full(n_pulses, bw / ns))
    return SimpleNamespace(pvp=pvp, sgn=sgn, num_vectors=n_pulses, num_samples=ns, srp=srp), east, north, up


def test_nufft_matches_direct():
    col, e, n, u = fake_collect()
    rng = np.random.default_rng(0)
    off = rng.uniform(-60, 60, (300, 3)); off[:, 2] = rng.uniform(0, 30, 300)
    pts = col.srp + off[:, :1] * e + off[:, 1:2] * n + off[:, 2:3] * u
    amps = rng.normal(size=300) + 1j * rng.normal(size=300)
    for prec, tol in (("double", 1e-6), ("single", 1e-4)):
        s, st = synth_fx(col, pts, amps, eps=1e-10 if prec == "double" else 1e-6, precision=prec, progress=False)
        ref = synth_fx_direct(col, pts, amps)
        err = np.linalg.norm(s - ref) / np.linalg.norm(ref)
        assert err < tol, (prec, err)


def test_gpu_fused_matches_cpu():
    cp = pytest.importorskip("cupy")
    pytest.importorskip("cufinufft")
    col = fake_collect(8, 512, -1)
    col = col[0] if isinstance(col, tuple) else col
    rng = np.random.default_rng(3)
    pts = col.srp + rng.uniform(-200, 200, (5000, 3))
    a = rng.standard_normal(5000) + 1j * rng.standard_normal(5000)
    ref, _ = synth_fx(col, pts, a, progress=False)
    got, _ = synth_fx(col, pts, a, device="gpu", progress=False)
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert err < 1e-5, err
