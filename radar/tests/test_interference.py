import numpy as np
from types import SimpleNamespace

from rfecho import cphd_io as cio, interference as itf
from rfecho.emitter_antenna import RadarAntenna, itu_f699_dbi

C = itf.C


def fake_collect(n_pulses=64, ns=512, bw=150e6, fc=9.6e9, sgn=-1):
    srp = cio.llh_to_ecef(33.75, -118.25, 0.0)
    e, n, u = cio._enu_basis(33.75, -118.25)
    t = np.linspace(-1, 1, n_pulses)
    arp = srp[None] + 550e3 * u[None] + 550e3 * e[None] + (7500.0 * t)[:, None] * n[None]
    pvp = dict(TxPos=arp, RcvPos=arp.copy(), SRPPos=np.repeat(srp[None], n_pulses, 0), TxTime=t + 1.0,
               SC0=np.full(n_pulses, fc - bw / 2), SCSS=np.full(n_pulses, bw / ns),
               TxVel=np.repeat((7500.0 * n)[None], n_pulses, 0), RcvVel=np.repeat((7500.0 * n)[None], n_pulses, 0))
    pvp["TOA1"] = np.full(n_pulses, -0.5 / pvp["SCSS"][0])
    pvp["TOA2"] = -pvp["TOA1"]
    return SimpleNamespace(pvp=pvp, sgn=sgn, num_vectors=n_pulses, num_samples=ns, srp=srp, fxc=fc, fxbw=bw,
                           xml=""), (e, n, u)


def _ant():
    return RadarAntenna(gain0_dbi=45.0, dx_m=3.0, dy_m=3.0, freq0=9.6e9)


def test_barrage_jnr_matches_link_budget():
    col, _ = fake_collect()
    nv = 1.0
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="barrage_tracking", offset_enu=(0, 0, 0), power_w=1.0,
                                        antenna={"kind": "omni", "gain_dbi": 30.0})])
    lab = itf.apply(sig, col, em, nv, tsys_k=500.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    R = np.linalg.norm(col.pvp["RcvPos"] - col.srp, axis=1)
    g_r = _ant().gain_towards(col, col.srp)
    lam = C / col.fxc
    prx = 1.0 * 10 ** ((30 + g_r - 4.0) / 10) * lam ** 2 / (4 * np.pi * R) ** 2
    jnr = prx / 1.2e9 / (itf.KB * 500.0)
    meas = np.mean(np.abs(sig) ** 2, axis=1) / nv
    assert np.allclose(meas.mean(), jnr.mean(), rtol=0.05)
    assert abs(lab["emitters"][0]["jnr_per_bin_db_max"] - 10 * np.log10(jnr.max())) < 0.2


def test_sidelobe_and_earth_blockage():
    col, (e, n, u) = fake_collect()
    out = {}
    for name, off in (("main", (0, 0, 0)), ("side", (0, 30e3, 0)), ("blocked", (-3000e3, 0, 0))):
        sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
        em = itf.emitters_from_config([dict(preset="barrage_tracking", offset_enu=off)])
        itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
        out[name] = np.mean(np.abs(sig) ** 2)
    assert out["side"] < out["main"] * 1e-2
    assert out["blocked"] == 0.0


def test_spot_jammer_occupies_its_band_only():
    col, _ = fake_collect()
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="spot_tracking", offset_enu=(0, 0, 0), bandwidth=30e6,
                                        f_center_offset=30e6)])
    itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    f = col.pvp["SC0"][0] + np.arange(col.num_samples) * col.pvp["SCSS"][0] - col.fxc
    p = np.mean(np.abs(sig) ** 2, axis=0)
    inside = np.abs(f - 30e6) < 13e6
    outside = np.abs(f - 30e6) > 17e6
    assert p[outside].max() == 0 and p[inside].min() > 0


def test_tone_lands_in_its_bin():
    col, _ = fake_collect()
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="cw_rfi", offset_enu=(0, 0, 0), tones=[20e6], phase_noise_hz=0)])
    itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    f = col.pvp["SC0"][0] + np.arange(col.num_samples) * col.pvp["SCSS"][0]
    k = np.argmax(np.mean(np.abs(sig) ** 2, axis=0))
    assert abs(f[k] - (col.fxc + 20e6)) < 2 * col.pvp["SCSS"][0]


def test_repeater_false_targets_at_expected_range():
    col, _ = fake_collect()
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="drfm_false_targets", offset_enu=(0, 0, 0), false_ranges_m=[90.0],
                                        false_dopplers_hz=[0.0])])
    itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    # range profile: emitter at the SRP, delay 2*90 m / c
    up = 16
    prof = np.abs(np.fft.ifft(sig[col.num_vectors // 2], col.num_samples * up))
    t = np.fft.fftfreq(col.num_samples * up, d=col.pvp["SCSS"][0])
    assert abs(t[np.argmax(prof)] - 2 * 90.0 / C) < 0.5 / col.fxbw


def test_pulsed_same_chirp_compresses():
    col, _ = fake_collect(n_pulses=200)
    col.xml = "<TxWFParameters><LFMRate>3e12</LFMRate></TxWFParameters>"
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="pulsed_other_sar", offset_enu=(0, 0, 0), bandwidth=150e6,
                                        pulse_width=50e-6, chirp=3e12, prf=2000.0, power_w=10.0)])
    lab = itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    hit = np.nonzero(np.abs(sig).max(1) > 0)[0]
    assert 0 < len(hit) < col.num_vectors
    prof = np.abs(np.fft.ifft(sig[hit[0]]))
    assert prof.max() > 10 * np.median(prof)            # a compressed spike, not spread noise
    assert lab["emitters"][0]["pulses_hit_fraction"] > 0


def test_itu_pattern_and_cphd_fallback():
    g = itu_f699_dbi(np.array([0, 1, 10, 90]), 35.0)
    assert g[0] == 35 and g[1] < 35 and g[2] < g[1] and g[3] == -10
    col, _ = fake_collect()
    a = RadarAntenna.from_cphd(col, "rcv")
    assert a.source.startswith("default")
    assert a.gain_dbi(0, 0) > a.gain_dbi(0.05, 0) + 20


def test_cli_shorthand():
    d = itf.parse_jam_arg("barrage_tracking@80,-40m;power_w=2.5")
    assert d["offset_enu"] == (80.0, -40.0, 0.0) and d["power_w"] == 2.5
    d = itf.parse_jam_arg("cw_rfi@33.7,-118.2,10")
    assert d["lat"] == 33.7 and d["h"] == 10


def test_pulsed_hit_rate_with_jitter_late_in_orbit():
    col, _ = fake_collect(n_pulses=3000)
    col.pvp["TxTime"] = col.pvp["TxTime"] + 5000.0            # large absolute times must not break PRI jitter
    sig = np.zeros((col.num_vectors, col.num_samples), np.complex64)
    em = itf.emitters_from_config([dict(preset="pulsed_scan_radar", offset_enu=(0, 0, 0), prf_jitter=0.05,
                                        antenna={"kind": "omni", "gain_dbi": 30.0})])
    lab = itf.apply(sig, col, em, 1.0, rx_ant=_ant(), tx_ant=_ant(), progress=False)
    w = 1.0 / col.pvp["SCSS"][0]
    expect = (w + 1e-6 + 2 * 20e6 / abs(itf.radar_lfm_rate(col))) * 1200.0
    assert 0.3 * expect < lab["emitters"][0]["pulses_hit_fraction"] < 2.0 * expect
