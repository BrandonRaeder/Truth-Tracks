"""Prepare real CPHD for comparison: re-centre the phase history on a chosen scene point, then low-pass filter and
decimate in fast time (TOA window) and slow time (Doppler window) so a sub-scene can be focused cheaply.

Unlike plain striding (cphd_io.decimate on the metadata only), the filtering removes noise and clutter outside the
kept window instead of aliasing it in, so the decimated real data is directly comparable to an echo synthesised on
the decimated grid with scatterers only inside that window.
"""
from __future__ import annotations

import copy
import time
import xml.etree.ElementTree as ET

import numpy as np

from . import cphd_io as cio


def recentred(collect: cio.Collect, center_ecef) -> cio.Collect:
    """Copy of the collect metadata with SRPPos/SRP/IARP moved to center_ecef (signal untouched)."""
    col = copy.deepcopy(collect)
    c = np.asarray(center_ecef, np.float64)
    col.pvp["SRPPos"] = np.tile(c, (col.num_vectors, 1))
    col.srp = c
    root = ET.fromstring(col.xml)
    ET.register_namespace("", cio._ns(root))
    lat, lon, hae = cio.ecef_to_llh(c)
    for path in ("ReferenceGeometry/SRP/ECF", "SceneCoordinates/IARP/ECF"):
        e = cio._find(root, path)
        if e is not None:
            for k, v in zip("XYZ", c):
                cio._set(root, f"{path}/{k}", float(v))
    if cio._find(root, "SceneCoordinates/IARP/LLH") is not None:
        cio._set(root, "SceneCoordinates/IARP/LLH/Lat", float(lat))
        cio._set(root, "SceneCoordinates/IARP/LLH/Lon", float(lon))
        cio._set(root, "SceneCoordinates/IARP/LLH/HAE", float(hae))
    col.xml = ET.tostring(root, encoding="unicode")
    return col


def _lowpass(x, keep, axis, sgn_like):
    """Keep the `keep` lowest-|frequency| bins of x along axis and resample to `keep` points.

    Bins are those of the transform that maps TOA/Doppler to samples; sgn_like picks which direction so that bin m
    is TOA m/(N*SCSS) (any consistent choice gives the same decimated samples)."""
    n = x.shape[axis]
    fwd, inv = (np.fft.ifft, np.fft.fft) if sgn_like < 0 else (np.fft.fft, np.fft.ifft)
    X = fwd(x, axis=axis)
    h = keep // 2
    idx = np.r_[0:keep - h, n - h:n]
    Xk = np.take(X, idx, axis=axis)
    y = inv(Xk, axis=axis)
    if sgn_like > 0:          # fft then ifft(keep) scales a tone by n/keep
        y *= keep / n
    return y


def filter_decimate(cphd_path, out_path, center_ecef=None, pulse_step=4, sample_step=8, pulse_slice=None,
                    block=1024, tmp_path=None, progress=True, collect=None, signal=None, signal_row0=0):
    """Re-centre on center_ecef (default: the file SRP), filter-decimate, write CPHD (tropo kept). Returns Collect.

    Instead of a complete file, pass collect (metadata, e.g. from a truncated header file) and signal: an array of
    rows signal_row0, signal_row0+1, ... of the signal block (e.g. a ranged download of a pulse window)."""
    t0 = time.perf_counter()
    col = collect if collect is not None else cio.load_collect(cphd_path)
    sgn = col.sgn
    hdr = col.header
    if signal is None:
        sig = np.memmap(cphd_path, dtype=">c8", mode="r", offset=int(hdr["SIGNAL_BLOCK_BYTE_OFFSET"]),
                        shape=(col.num_vectors, col.num_samples))
    else:
        sig = signal
    sl = pulse_slice if pulse_slice is not None else slice(0, col.num_vectors)
    pidx = np.arange(col.num_vectors)[sl]
    npo = len(pidx) // pulse_step
    pidx = pidx[:npo * pulse_step]
    nso = col.num_samples // sample_step
    ns_used = nso * sample_step
    center = col.srp if center_ecef is None else np.asarray(center_ecef, np.float64)

    # stage 1: per pulse re-centre + fast-time low-pass
    if tmp_path:
        R = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.complex64, shape=(len(pidx), nso))
    else:
        R = np.empty((len(pidx), nso), np.complex64)
    n = np.arange(ns_used)
    for b0 in range(0, len(pidx), block):
        ids = pidx[b0:b0 + block]
        x = np.asarray(sig[ids[0] - signal_row0:ids[-1] + 1 - signal_row0, :ns_used], dtype=np.complex64)
        # dt_c: TOA of the new centre relative to the file SRP; multiply out so the centre has zero phase
        dtc = cio.delta_toa(col, center, ids)[:, 0]
        f = col.pvp["SC0"][ids, None] + n[None] * col.pvp["SCSS"][ids, None]
        x = x * np.exp(-sgn * 2j * np.pi * f * dtc[:, None]).astype(np.complex64)
        R[b0:b0 + len(ids)] = _lowpass(x, nso, 1, sgn).astype(np.complex64)
        if progress and (b0 // block) % 8 == 0:
            print(f"  range stage {b0}/{len(pidx)}  {time.perf_counter() - t0:.0f}s", flush=True)

    # stage 2: slow-time low-pass (Doppler about the new centre is ~0 after re-centring)
    out = np.empty((npo, nso), np.complex64)
    cb = 256
    for c0 in range(0, nso, cb):
        out[:, c0:c0 + cb] = _lowpass(np.asarray(R[:, c0:c0 + cb]), npo, 0, -1).astype(np.complex64)
    if progress:
        print(f"  azimuth stage done {time.perf_counter() - t0:.0f}s", flush=True)

    dec = cio.decimate(col, pulse_step=pulse_step, sample_step=sample_step,
                       pulse_slice=slice(int(pidx[0]), int(pidx[-1]) + 1), sample_slice=slice(0, ns_used))
    # the centre's TOA offset was removed from the data, so TOA windows are centred on it now
    dec = recentred(dec, center)
    half = 0.5 / dec.pvp["SCSS"] * 0.999
    for a, b in (("TOA1", "TOA2"), ("TOAE1", "TOAE2")):
        if a in dec.pvp:
            dec.pvp[a], dec.pvp[b] = -half, half
    dec.xml = cio._sync_xml(dec)
    assert dec.num_vectors == npo and dec.num_samples == nso, (dec.num_vectors, npo, dec.num_samples, nso)
    cio.write_cphd(out_path, dec, out, tropo="keep")
    if progress:
        print(f"  wrote {out_path} {out.shape} in {time.perf_counter() - t0:.0f}s", flush=True)
    return dec
