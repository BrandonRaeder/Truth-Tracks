"""Compare a real and a simulated image formed by FastSAR on the same grid: geocode both onto the scene's ENU
ground grid (north up), register by cross-correlation, compute brightness statistics, save a side-by-side PNG.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import ndimage


def form(path, extent, spacing, backend="auto"):
    import fastsar

    out = fastsar.form_cphd(path, backend=backend, spacing=(spacing, spacing), extent=(extent, extent))
    return out


def geocode(out, scene, spacing=0.5, height=None):
    """Sample |image|^2 on the scene ENU grid (north up) at `spacing` m. Grid points sit at ENU up = height
    (default 0, the scene origin) and are projected onto the image plane along its normal."""
    from fastsar import io as fio

    img = np.abs(np.asarray(out["image"])) ** 2
    meta = out["meta"]
    n = int(round(scene.shape[0] * scene.res / spacing))
    e = scene.x0 - scene.res / 2 + (np.arange(n) + 0.5) * spacing
    nn = scene.y0 + scene.res / 2 - (np.arange(n) + 0.5) * spacing
    E, N = np.meshgrid(e, nn)
    U = np.zeros_like(E) if height is None else np.full_like(E, height)
    ecef = scene.enu_to_ecef(np.stack([E.ravel(), N.ravel(), U.ravel()], 1))
    loc = fio.ecf_to_local(ecef, meta)
    # put the points on the image plane (drop the component along its normal)
    e1, e2 = np.asarray(out["e1"], float), np.asarray(out["e2"], float)
    d = loc - np.asarray(out["origin"], float)
    fi = d @ e1 / out["spx"]
    fj = d @ e2 / out["spy"]
    v = ndimage.map_coordinates(img, [fi, fj], order=1, mode="constant", cval=np.nan)
    return v.reshape(n, n)


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def register(a_db, b_db, valid, look=4, max_shift_px=80):
    """Integer shift (dy, dx) of b that best matches a (on look x look averaged images), and the peak correlation."""
    def ml(x):
        h, w = (x.shape[0] // look) * look, (x.shape[1] // look) * look
        return x[:h, :w].reshape(h // look, look, w // look, look).mean((1, 3))
    va = ml(valid.astype(float)) > 0.99
    A = np.where(va, ml(np.where(valid, a_db, 0)), 0)
    B = np.where(va, ml(np.where(valid, b_db, 0)), 0)
    A = np.where(va, A - A[va].mean(), 0)
    B = np.where(va, B - B[va].mean(), 0)
    F = np.fft.fft2(A) * np.conj(np.fft.fft2(B))
    c = np.real(np.fft.ifft2(F)) / (np.sqrt((A ** 2).sum() * (B ** 2).sum()) + 1e-30)
    m = max_shift_px // look
    c = np.fft.fftshift(c)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    win = c[cy - m:cy + m + 1, cx - m:cx + m + 1]
    k = np.unravel_index(np.argmax(win), win.shape)
    return (k[0] - m) * look, (k[1] - m) * look, float(win[k])


def stats(db, valid, water=None):
    v = db[valid]
    med = np.median(v)
    s = {"median_db": float(med), "p1": float(np.percentile(v, 1) - med), "p99": float(np.percentile(v, 99) - med),
         "range_p99_p1": float(np.percentile(v, 99) - np.percentile(v, 1)),
         "frac_above_15db": float(np.mean(v - med > 15))}
    if water is not None and (water & valid).sum() > 1000:
        s["water_median"] = float(np.median(db[water & valid]) - med)
        land = valid & ~water
        s["land_p95"] = float(np.percentile(db[land], 95) - med)
    else:
        s["land_p95"] = float(np.percentile(v, 95) - med)
    return s


def compare(real_out, sim_out, scene, out_dir, title="", spacing=0.5, look_db=2, real_geo=None):
    """Geocode, register, stats and side-by-side PNG. Returns the stats dict (also saved as compare.json).
    real_geo: an already geocoded real intensity image (see save_geo) instead of real_out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    R = geocode(real_out, scene, spacing) if real_geo is None else real_geo
    S = geocode(sim_out, scene, spacing)
    valid = np.isfinite(R) & np.isfinite(S) & (R > 0) & (S > 0)
    # speckle-reduced dB images for registration/correlation (2 x 2 m boxcar)
    k = max(1, int(round(look_db / spacing)))
    sm = lambda x: ndimage.uniform_filter(np.where(valid, x, 0), k)
    Rl, Sl = _db(sm(R)), _db(sm(S))
    dy, dx, peak = register(Rl, Sl, valid)
    S = ndimage.shift(np.where(valid, S, 0), (dy, dx), order=0)
    valid2 = valid & ndimage.shift(valid.astype(float), (dy, dx), order=0).astype(bool)
    Rl, Sl = _db(sm(R)), _db(sm(S))
    a, b = Rl[valid2], Sl[valid2]
    corr = float(np.corrcoef(a, b)[0, 1])
    water = None
    if scene.water is not None:
        zoom = scene.res / spacing
        water = ndimage.zoom(scene.water.astype(np.uint8), zoom, order=0).astype(bool)[:R.shape[0], :R.shape[1]]
    Rdb, Sdb = _db(R), _db(S)
    np.savez_compressed(os.path.join(out_dir, "geo.npz"), real=np.where(valid2, Rdb, np.nan).astype(np.float16),
                        sim=np.where(valid2, Sdb, np.nan).astype(np.float16), spacing=spacing)   # for peak / dark-area stats
    sr, ss = stats(Rdb, valid2, water), stats(Sdb, valid2, water)
    res = {"title": title, "shift_m": [float(-dx * spacing), float(dy * spacing)],  # east, north of sim vs real
           "xcorr_peak": peak, "corr_2m_db": corr, "real": sr, "sim": ss}
    with open(os.path.join(out_dir, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8.4))
    for a_, img, s_, name in ((ax[0], Rdb, sr, "real (Umbra, FastSAR)"), (ax[1], Sdb, ss, "simulated (rfecho, FastSAR)")):
        m = s_["median_db"]
        a_.imshow(np.where(valid2, img, np.nan), cmap="gray", vmin=m - 12, vmax=m + 28, interpolation="nearest")
        a_.set_title(name, fontsize=12)
        a_.set_xticks([]); a_.set_yticks([])
    ext = R.shape[0] * spacing
    fig.suptitle(f"{title}   {ext:.0f} m square, north up   corr {corr:.2f}   "
                 f"range p99-p1 {sr['range_p99_p1']:.1f} / {ss['range_p99_p1']:.1f} dB", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "side_by_side.png"), dpi=110)
    plt.close(fig)
    return res


def save_geo(path, I):
    """Geocoded intensity as float16 dB (NaN outside the image): small enough to move between machines."""
    np.save(path, np.where(np.isfinite(I) & (I > 0), 10 * np.log10(np.maximum(I, 1e-30)), np.nan).astype(np.float16))


def load_geo(path):
    d = np.load(path).astype(np.float32)
    return np.where(np.isfinite(d), 10 ** (d / 10), np.nan)
