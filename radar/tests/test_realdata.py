import os

import numpy as np
import pytest

from rfecho import cphd_io as cio, realdata, synth

HEAD = os.environ.get("RFECHO_CPHD_HEAD", "/home/user/umbra/cphd_head.bin")


@pytest.mark.skipif(not os.path.exists(HEAD), reason="needs the Umbra CPHD header")
def test_filter_decimate_matches_direct_synthesis(tmp_path):
    full = cio.load_collect(HEAD)
    # stand-in "original": 2048 native pulses, every 4th sample
    orig = cio.decimate(full, pulse_step=1, sample_step=4, pulse_slice=slice(30000, 32048))
    srp = orig.srp
    lat, lon, h = cio.ecef_to_llh(srp)
    center = cio.enu_to_ecef(np.array([120.0, -60.0, 0.0]), srp)
    offs = np.array([[0, 0, 0], [30, 10, 0], [-25, 20, 5], [10, -35, 0]], float)
    pts = cio.enu_to_ecef(offs, center)
    amps = np.array([1, 0.7, 0.5j, -0.8], complex)
    sig, _ = synth.synth_fx(orig, pts, amps, progress=False)
    src = tmp_path / "orig.cphd"
    cio.write_cphd(src, orig, sig, tropo="zero")

    dec = realdata.filter_decimate(src, tmp_path / "dec.cphd", center_ecef=center, pulse_step=4, sample_step=4,
                                   block=512, progress=False)
    got = np.fromfile(tmp_path / "dec.cphd", dtype=">c8")[-dec.num_vectors * dec.num_samples:].reshape(
        dec.num_vectors, dec.num_samples)
    ref, _ = synth.synth_fx(dec, pts, amps, progress=False)
    # compare the central pulses (filter edge effects at the aperture ends)
    sl = slice(dec.num_vectors // 8, -dec.num_vectors // 8)
    err = np.linalg.norm(got[sl] - ref[sl]) / np.linalg.norm(ref[sl])
    print("relative error", err)
    assert err < 0.05, err
