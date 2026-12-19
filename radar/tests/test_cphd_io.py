import os

import numpy as np
import pytest

from rfecho import cphd_io as cio

HEAD = os.environ.get("RFECHO_CPHD_HEAD", "/home/user/umbra/cphd_head.bin")
pytestmark = pytest.mark.skipif(not os.path.exists(HEAD), reason="Umbra CPHD head not available")


@pytest.fixture(scope="module")
def full():
    return cio.load_collect(HEAD)


@pytest.fixture(scope="module")
def small(full):
    return cio.decimate(full, pulse_step=512, sample_step=64)


def test_load(full):
    assert full.num_vectors == 64932 and full.num_samples == 53760 and full.sgn == -1
    assert abs(full.fxc - 9.8e9) < 1e7 and abs(full.fxbw - 636e6) < 1e6
    for k in ("TxTime", "TxPos", "RcvTime", "RcvPos", "SRPPos", "SC0", "SCSS", "FX1", "FX2", "TOA1", "TOA2",
              "TDTropoSRP", "PulseNumber", "TxACX", "RcvEB"):
        assert k in full.pvp
    assert full.pvp["TxPos"].shape == (64932, 3) and full.pvp["PulseNumber"].dtype.kind == "u"
    assert np.allclose(full.pvp["SRPPos"], full.srp)
    assert np.all(np.diff(full.pvp["TxTime"]) > 0)
    assert 40 < full.graze_deg < 55 and 0 <= full.azimuth_deg < 360
    lat, lon, _ = full.iarp_llh
    assert abs(lat - 33.7457) < 1e-3 and abs(lon + 118.2358) < 1e-3
    assert np.isclose(np.linalg.norm(full.uIAX), 1) and np.isclose(np.linalg.norm(full.uIAY), 1)


def test_decimate(full, small):
    pidx = np.arange(full.num_vectors)[::512]
    assert small.num_vectors == len(pidx) and small.num_samples == 53760 // 64
    assert np.array_equal(small.pvp["TxTime"], full.pvp["TxTime"][pidx])
    assert np.array_equal(small.pvp["TxPos"], full.pvp["TxPos"][pidx])
    assert np.allclose(small.pvp["SCSS"], full.pvp["SCSS"][pidx] * 64)
    assert np.allclose(small.pvp["SC0"], full.pvp["SC0"][pidx])
    last = small.pvp["SC0"] + (small.num_samples - 1) * small.pvp["SCSS"]
    assert np.all(small.pvp["FX1"] >= small.pvp["SC0"]) and np.all(small.pvp["FX2"] <= last + 1e-3)
    assert np.all(small.pvp["TOA2"] - small.pvp["TOA1"] <= 1 / small.pvp["SCSS"])
    s = cio.decimate(full, pulse_slice=slice(1000, 3000), sample_slice=slice(100, 1100), sample_step=4)
    assert s.num_vectors == 2000 and s.num_samples == 250
    assert np.allclose(s.pvp["SC0"], full.pvp["SC0"][1000:3000] + 100 * full.pvp["SCSS"][1000:3000])
    assert s._ref_index < s.num_vectors


def test_delta_toa(small):
    srp = small.srp
    d = cio.delta_toa(small, srp[None], np.arange(5))
    assert d.shape == (5, 1) and np.allclose(d, 0, atol=1e-15)
    # a point 10 m further along the line of sight -> +2*10/c
    p = 0.5 * (small.pvp["TxPos"][0] + small.pvp["RcvPos"][0])
    u = (srp - p) / np.linalg.norm(srp - p)
    d = cio.delta_toa(small, (srp + 10 * u)[None], [0])
    assert abs(d[0, 0] - 20 / cio.C) < 1e-12
    dt = cio.delta_toa(small, srp[None], [0], tropo=True)
    assert np.isclose(dt[0, 0], small.pvp["TDTropoSRP"][0])


def test_enu_roundtrip(full):
    x = cio.enu_to_ecef(np.array([50.0, 80.0, 30.0]), full.srp)
    assert abs(np.linalg.norm(x - full.srp) - np.sqrt(50 ** 2 + 80 ** 2 + 30 ** 2)) < 1e-6
    lat, lon, h = cio.ecef_to_llh(cio.llh_to_ecef(33.7, -118.2, 12.0))
    assert np.allclose([lat, lon, h], [33.7, -118.2, 12.0], atol=1e-7)


def test_write_roundtrip(tmp_path, small):
    rng = np.random.default_rng(0)
    sig = (rng.standard_normal((small.num_vectors, small.num_samples))
           + 1j * rng.standard_normal((small.num_vectors, small.num_samples))).astype(np.complex64)
    path = str(tmp_path / "t.cphd")
    cio.write_cphd(path, small, sig)
    back = cio.load_collect(path)
    assert back.num_vectors == small.num_vectors and back.num_samples == small.num_samples
    assert np.array_equal(back.pvp["TxPos"], small.pvp["TxPos"])
    assert np.array_equal(back.pvp["PulseNumber"], small.pvp["PulseNumber"])
    assert np.all(back.pvp["TDTropoSRP"] == 0)          # tropo='zero' default
    cio.write_cphd(path, small, sig, tropo="keep")
    assert np.array_equal(cio.load_collect(path).pvp["TDTropoSRP"], small.pvp["TDTropoSRP"])

    sarpy = pytest.importorskip("sarpy")  # noqa: F841
    from sarpy.io.phase_history.converter import open_phase_history
    r = open_phase_history(path)
    assert r.cphd_meta.is_valid(recursive=True)
    assert np.array_equal(r.read_chip((0, small.num_vectors), (0, small.num_samples)), sig)
    assert np.allclose(r.read_pvp_variable("SCSS", 0), small.pvp["SCSS"])

    fastsar = pytest.importorskip("fastsar")
    col, meta = fastsar.io.read_cphd(path, meta=True, troposphere=False)
    assert col["S"].shape == sig.shape
    assert np.isclose(col["df"], small.pvp["SCSS"][0]) and np.isclose(col["fmin"], small.pvp["SC0"][0])
    assert np.allclose(col["S"], sig, atol=1e-5)          # SGN = -1: no conjugation


def test_point_focus(tmp_path, full):
    """Tiny end-to-end check: one point 20 m east of the SRP focuses within 0.5 m of truth with FastSAR."""
    fastsar = pytest.importorskip("fastsar")
    from fastsar import products
    col = cio.decimate(full, pulse_step=64, sample_step=32)
    x = cio.enu_to_ecef(np.array([20.0, -10.0, 0.0]), col.srp)
    f = col.freqs()
    sig = np.exp(col.sgn * 2j * np.pi * f * cio.delta_toa(col, x[None])).astype(np.complex64)
    path = str(tmp_path / "p.cphd")
    cio.write_cphd(path, col, sig)
    out = fastsar.form_cphd(path, backend="auto", spacing=(0.25, 0.25), extent=(80.0, 80.0))
    A = np.abs(out["image"])
    i, j = np.unravel_index(np.argmax(A), A.shape)
    lat, lon, h = (float(np.ravel(v)[0]) for v in products.geolocate(out, i, j))
    err = np.linalg.norm(cio.llh_to_ecef(lat, lon, h) - x)
    assert err < 0.5
    assert A.max() > 30 * np.median(A)
