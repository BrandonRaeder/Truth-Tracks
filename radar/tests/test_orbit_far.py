"""Tests for orbit.py, antenna.py and farclutter.py (CPU, a few seconds)."""
import numpy as np
import pytest

from rfecho import antenna, cphd_io as cio, farclutter as fc, geo, orbit


@pytest.fixture(scope="module")
def small():
    ps = orbit.design_pass((33.70, -118.215, -36.0), graze_deg=40, squint_deg=-8, side="L", node="asc", alt_km=520,
                           epoch="2026-03-01T06:00:00Z")
    col, info = orbit.build_collect(ps, duration_s=0.05, prf=6000.0, bandwidth_hz=20e6)
    return ps, col, info


def test_pass_geometry(small):
    ps, col, info = small
    assert abs(info["graze_deg"] - 40) < 1e-3 and abs(info["squint_deg"] + 8) < 1e-3 and info["side"] == "L"
    assert ps.node == "asc"
    assert abs(ps.inc_deg - orbit.sso_inclination_deg(520)) < 1e-9
    # orbit speed and altitude are LEO-like; receive later than transmit by the two-way delay
    v = np.linalg.norm(col.pvp["TxVel"], axis=1)
    assert 7000 < v.mean() < 7800
    dt = col.pvp["RcvTime"] - col.pvp["TxTime"]
    R = np.linalg.norm(col.pvp["TxPos"] - col.srp, axis=1) + np.linalg.norm(col.pvp["RcvPos"] - col.srp, axis=1)
    assert np.allclose(dt, R / cio.C, rtol=0, atol=1e-12)


def test_j2_energy_drift():
    r0, v0 = orbit._circular_state(np.array(geo.A_WGS84 + 525e3), np.radians(97.5), 0.3, 0.2)
    r, v = orbit.propagate(r0, v0, np.linspace(-30, 30, 7))
    # J2 changes the radius by metres over a minute, not kilometres
    rr = np.linalg.norm(r, axis=1)
    assert np.ptp(rr) < 2e3 and np.ptp(rr) > 0.01


def test_antenna_boresight_and_sidelobes(small):
    _, col, _ = small
    u = antenna.AntennaPattern.umbra()
    assert abs(u.peak_dbi - 46.0) < 0.1
    assert -3.5 < u.gain_rel_db(0.0052, 0.0) < -2.5
    g = antenna.two_way_gain_db(col, col.srp[None], [0, col.num_vectors - 1])
    assert np.all(np.abs(g) < 0.05)                    # spotlight steering keeps the SRP on boresight
    # beyond the table: the mean envelope sits below the ITU-R S.465 peak-sidelobe mask 32 - 25 log10(theta deg) dBi,
    # by less than 10 dB (the measured table's mean is ~6 dB under the mask at 3 deg)
    for th in (5.0, 10.0, 20.0):
        itu = 32 - 25 * np.log10(th)
        assert -10 < u.gain_db(np.sin(np.radians(th)), 0.0) - itu < 0
    assert u.gain_db(0.0, 0.0, front=False) == u.back_dbi


def test_far_synth_matches_direct(small):
    _, col, _ = small
    pri = 1 / 6000.0
    m = col.num_vectors // 2
    T = col.srp
    P = col.pvp["TxPos"][m]
    los = (P - T) / np.linalg.norm(P - T)
    nrm = geo.ellipsoid_normal(T)
    gr = -(los - (los @ nrm) * nrm)
    gr /= np.linalg.norm(gr)
    # points: one in band 0 off-scene, one in band +1 (one range ambiguity farther), one in band -1
    dR = cio.C * pri / 2 / np.cos(np.radians(col.graze_deg))
    pts = np.array([T + 300 * gr, T + dR * gr + 40 * gr, T - dR * gr])
    pts = np.array([geo.llh_to_ecef(*geo.ecef_to_llh(p)[:2], -36.0) for p in pts])
    far = fc.FarClutter(pts, np.array([1, 1j, 0.5], np.complex64), np.zeros(3, np.int8), np.zeros(3, np.uint8),
                        np.zeros(3, np.float32), 6000.0)
    # band assignment as make_far_clutter does it
    d0 = cio.delta_toa(col, pts, [m])[0]
    far.band[:] = np.round(d0 / pri).astype(np.int8)
    assert list(far.band) == [0, 1, -1]
    flat = antenna.AntennaPattern.circular(0.05, col.fxc)          # ~isotropic over this tiny geometry
    sig, _ = fc.synth_far(col, far, pat_tx=flat, pat_rx=flat, progress=False, nthreads=2)
    txf = fc.track_poly(col, "TxPos")
    n = np.arange(col.num_samples)
    for p in (0, m, col.num_vectors - 1):
        f = col.pvp["SC0"][p] + n * col.pvp["SCSS"][p]
        rx = col.pvp["RcvPos"][p]
        r0 = np.linalg.norm(col.pvp["TxPos"][p] - T) + np.linalg.norm(rx - T)
        ref = np.zeros(col.num_samples, complex)
        gref = antenna.two_way_gain_db(col, T[None], [p], flat, flat, relative=False)[0, 0]
        for x, a, k in zip(pts, far.amp, far.band):
            tx = col.pvp["TxPos"][p] if k == 0 else txf(col.pvp["TxTime"][p] - k * pri)
            d = (np.linalg.norm(tx - x) + np.linalg.norm(rx - x) - r0) / cio.C - k * pri
            g = antenna.two_way_gain_db(col, x[None], [p], flat, flat, relative=False)[0, 0]
            ref += a * 10 ** ((g - gref) / 20) * np.exp(col.sgn * 1j * 2 * np.pi * f * d)
        err = np.abs(sig[p] - ref).max() / np.abs(ref).max()
        assert err < 2e-3, (p, err)


def test_make_far_clutter_flat(small):
    _, col, _ = small
    far = fc.make_far_clutter(col, native_prf=6000.0, landcover="sea", cell_m=200, cell_far_m=400, k_max=1,
                              exclude_half_m=500, progress=False)
    assert len(far) > 1000
    assert set(np.unique(far.band)) <= {-1, 0, 1}
    rel = far.pos - col.srp
    assert np.all(np.linalg.norm(rel[far.band == 0], axis=1) > 400)
    # points sit on the ellipsoid (+ geoid), not on the tangent plane: far points are well below the SRP's plane
    up = geo.ellipsoid_normal(col.srp)
    d = np.linalg.norm(rel, axis=1)
    far_pts = d > 20e3
    assert np.all((rel[far_pts] @ up) < -20)
