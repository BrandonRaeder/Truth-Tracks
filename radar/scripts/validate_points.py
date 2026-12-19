#!/usr/bin/env python
"""End-to-end FX-domain sign/geometry check: synthesise point targets into a decimated copy of the Umbra Port of LA
collect (brute-force direct sum with rfecho.cphd_io.delta_toa), write CPHD, focus with FastSAR, and check that each
target focuses to a sharp peak at its true lat/lon/height.

    python scripts/validate_points.py [--pulse-step 32] [--sample-step 16] [--spacing 0.12] [--extent 240]
                                      [--tropo zero|keep|mismatch] [--flip-sign]

--tropo zero     : geometric synthesis, TDTropoSRP written as 0 (default, the recommended path)
--tropo keep     : synthesis includes TDTropoSRP (delta_toa(..., tropo=True)), file keeps TDTropoSRP
--tropo mismatch : geometric synthesis but TDTropoSRP kept in the file (shows the ~1.6 m slant-range shift)
--flip-sign      : synthesise with -SGN (negative control: targets must defocus / mirror)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rfecho import cphd_io as cio  # noqa: E402

HEAD = "/home/user/umbra/cphd_head.bin"
OUT = "radar/out"

TARGETS = [  # name, ENU offset (m) about the SRP, amplitude
    ("SRP", (0.0, 0.0, 0.0), 1.0),
    ("E+50", (50.0, 0.0, 0.0), 1.0),
    ("N+80", (0.0, 80.0, 0.0), 1.0),
    ("U+30", (0.0, 0.0, 30.0), 1.0),
    ("W-60,S-40,U+10", (-60.0, -40.0, 10.0), 1.0),
]


def synth_direct(col, pts, amps, sgn, tropo=False, block=128):
    """signal[p,n] = sum_k a_k exp(sgn 1j 2 pi (SC0[p] + n SCSS[p]) delta_toa[p,k]) (brute force, complex128 phase)."""
    P, K = col.num_vectors, col.num_samples
    out = np.zeros((P, K), np.complex64)
    n = np.arange(K)
    for p0 in range(0, P, block):
        idx = np.arange(p0, min(P, p0 + block))
        dt = cio.delta_toa(col, pts, idx, tropo=tropo)                    # [b, k]
        f = col.pvp["SC0"][idx, None] + n[None] * col.pvp["SCSS"][idx, None]  # [b, n]
        acc = np.zeros((len(idx), K), np.complex128)
        for k in range(len(pts)):
            acc += amps[k] * np.exp(sgn * 2j * np.pi * f * dt[:, k:k + 1])
        out[idx] = acc
    return out


def width_3db(cut, sp, up=16):
    """-3 dB width (m) of a 1-D complex cut through a peak (FFT upsampled)."""
    n = len(cut)
    F = np.fft.fft(cut)
    # centre the (possibly offset) spectrum before zero-padding: roll its energy centroid to the middle
    pw = np.abs(F) ** 2
    ang = np.angle(np.sum(pw * np.exp(2j * np.pi * np.arange(n) / n)))
    F = np.roll(F, n // 2 - int(round(ang / (2 * np.pi) * n)) % n)
    pad = np.zeros(n * up, complex)
    pad[(n * up - n) // 2:(n * up - n) // 2 + n] = F
    a = np.abs(np.fft.ifft(np.fft.ifftshift(pad)))
    a = np.roll(a, len(a) // 2 - int(np.argmax(a)))
    a /= a.max()
    i = np.argmax(a)
    l = i
    while l > 0 and a[l] > 0.7071:
        l -= 1
    r = i
    while r < len(a) - 1 and a[r] > 0.7071:
        r += 1
    return (r - l) * sp / up


def subpix(img_abs, i, j):
    def par(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d == 0 else 0.5 * (a - c) / d
    return (i + par(img_abs[i - 1, j], img_abs[i, j], img_abs[i + 1, j]),
            j + par(img_abs[i, j - 1], img_abs[i, j], img_abs[i, j + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulse-step", type=int, default=32)
    ap.add_argument("--sample-step", type=int, default=16)
    ap.add_argument("--pulse-slice", type=str, default=None, help="e.g. 20000:44000")
    ap.add_argument("--spacing", type=float, default=0.12)
    ap.add_argument("--extent", type=float, default=240.0)
    ap.add_argument("--tropo", choices=["zero", "keep", "mismatch"], default="zero")
    ap.add_argument("--flip-sign", action="store_true")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import fastsar
    from fastsar import products

    t0 = time.time()
    full = cio.load_collect(HEAD)
    ps = slice(*map(int, a.pulse_slice.split(":"))) if a.pulse_slice else None
    col = cio.decimate(full, pulse_step=a.pulse_step, sample_step=a.sample_step, pulse_slice=ps)
    srp = col.srp
    pts = np.array([cio.enu_to_ecef(np.array(o), srp) for _, o, _ in TARGETS])
    amps = np.array([t[2] for t in TARGETS])
    sgn = -col.sgn if a.flip_sign else col.sgn
    t1 = time.time()
    sig = synth_direct(col, pts, amps, sgn, tropo=(a.tropo == "keep"))
    t2 = time.time()
    tag = a.tag or f"{a.tropo}{'_flip' if a.flip_sign else ''}"
    path = os.path.join(OUT, f"points_{tag}.cphd")
    cio.write_cphd(path, col, sig, tropo="zero" if a.tropo == "zero" else "keep")
    t3 = time.time()
    out = fastsar.form_cphd(path, backend=a.backend, spacing=(a.spacing, a.spacing), extent=(a.extent, a.extent))
    t4 = time.time()
    img = out["image"]
    A = np.abs(img)
    meta = out["meta"]
    nx, ny = img.shape
    # expected pixel of a point on the image plane: (p - origin) . e / sp (local frame)
    lam = cio.C / col.fxc
    print(f"collect: {col.num_vectors} pulses x {col.num_samples} samples, SGN={col.sgn} (synth sign {sgn}), "
          f"tropo={a.tropo}; image {nx}x{ny} @ {a.spacing} m; notes: {out['notes']}")
    print(f"times: load+decimate {t1 - t0:.1f}s, direct-sum synth {t2 - t1:.1f}s, write {t3 - t2:.1f}s, "
          f"FastSAR form_cphd {t4 - t3:.1f}s")
    ant = meta["tx"] * 0.5 + meta["rcv"] * 0.5
    u0, u1 = ant[0] / np.linalg.norm(ant[0]), ant[-1] / np.linalg.norm(ant[-1])
    span = np.arccos(np.clip(u0 @ u1, -1, 1))
    print(f"aperture span {np.degrees(span):.3f} deg -> azimuth res {lam / (2 * span):.3f} m (x1.2 Taylor), "
          f"ground range res {cio.C / (2 * col.fxbw) / np.cos(np.radians(col.graze_deg)):.3f} m (x1.2 Taylor)")
    print(f"{'target':16s} {'exp(i,j)':>16s} {'pix(i,j)':>16s} {'dlat_m':>8s} {'dlon_m':>8s} {'dh_m':>6s} {'err_m':>6s} "
          f"{'w_az':>5s} {'w_rg':>5s} {'pk_dB':>6s}")
    rows, ok = [], True
    peak_ref = None
    for (name, off, _), p in zip(TARGETS, pts):
        lat_t, lon_t, h_t = cio.ecef_to_llh(p)
        # expected pixel: FastSAR's range-Doppler projection of the true point onto the image plane (layover included)
        ei, ej = (float(v) for v in np.ravel(products.locate(out, lat_t, lon_t, h_t))[:2])
        i0, i1 = int(max(1, ei - 15)), int(min(nx - 1, ei + 15))
        j0, j1 = int(max(1, ej - 15)), int(min(ny - 1, ej + 15))
        if i1 <= i0 or j1 <= j0:
            print(f"{name:16s} outside image")
            ok = False
            continue
        sub = A[i0:i1, j0:j1]
        ii, jj = np.unravel_index(np.argmax(sub), sub.shape)
        ii, jj = ii + i0, jj + j0
        fi, fj = subpix(A, ii, jj)
        lat, lon, h = products.geolocate(out, fi, fj, height=float(h_t))
        lat, lon, h = float(np.ravel(lat)[0]), float(np.ravel(lon)[0]), float(np.ravel(h)[0])
        dn = (lat - lat_t) * np.pi / 180 * 6371000
        de = (lon - lon_t) * np.pi / 180 * 6371000 * np.cos(np.radians(lat_t))
        dh = h - h_t
        err = float(np.hypot(dn, de))
        w = 16
        waz = width_3db(img[ii - w:ii + w, jj], out["spx"])
        wrg = width_3db(img[ii, jj - w:jj + w], out["spy"])
        pk = 20 * np.log10(A[ii, jj])
        peak_ref = pk if peak_ref is None else peak_ref
        print(f"{name:16s} ({ei:7.1f},{ej:7.1f}) ({fi:7.1f},{fj:7.1f}) {dn:8.3f} {de:8.3f} {dh:6.2f} {err:6.3f} {waz:5.2f} {wrg:5.2f} "
              f"{pk - peak_ref:6.1f}")
        rows.append((name, fi, fj, err, waz, wrg))
        ok &= err < 1.0 and waz < 1.0 and wrg < 1.0
    print("RESULT:", "PASS" if ok else "FAIL",
          "(all targets within 1 m of truth with -3 dB widths < 1 m)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        db = 20 * np.log10(A / A.max() + 1e-12)
        fig, ax = plt.subplots(figsize=(7, 7))
        ext = [0, ny * out["spy"], nx * out["spx"], 0]
        ax.imshow(db, cmap="gray", vmin=-60, vmax=0, extent=ext)
        for name, fi, fj, *_ in rows:
            ax.annotate(name, (fj * out["spy"], fi * out["spx"]), color="tab:orange", fontsize=8,
                        xytext=(6, 6), textcoords="offset points")
        ax.set_xlabel("e2 across track / ground range (m)")
        ax.set_ylabel("e1 along track (m)")
        ax.set_title(f"FastSAR focus of synthetic points ({tag}), dB")
        png = os.path.join(OUT, f"points_{tag}.png")
        fig.savefig(png, dpi=110, bbox_inches="tight")
        print("saved", png)
    except ImportError:
        png = os.path.join(OUT, f"points_{tag}.npy")
        np.save(png, A.astype(np.float32))
        print("matplotlib missing; saved |image| to", png)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
