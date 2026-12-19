"""tracker_v3 decoding utilities: raw mask decoder AND unified centre/offset/velocity decoder.

Notice how tracker_v1/tracker.py uses [e, n, ve, vn] and meas_R = diag(pos_sd^2, pos_sd^2, vel_var_e, vel_var_n).
Passing learned (ve, vn) with calibrated vel_var — or high vel_var=1000 when velocity isn't used — prevents the IMM
filter from dragging moving ships toward ve=vn=0!
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def decode_frame(
    mask_p: np.ndarray,
    heat_p: np.ndarray,
    ec,
    off_e: np.ndarray | None = None,
    off_n: np.ndarray | None = None,
    ve_map: np.ndarray | None = None,
    vn_map: np.ndarray | None = None,
    lve_map: np.ndarray | None = None,
    lvn_map: np.ndarray | None = None,
    mask_thr: float = 0.5,
    peak_thr: float = 0.0,
    rel_thr: float = 0.0,
    min_px: int = 8,
    close_px: int = 0,
    heat_min: float = 0.0,
    use_offset: bool = True,
    use_vel: bool = True,
    pos_sd: float = 8.0,
) -> list[dict]:
    """Decode one frame [H, W] float32 maps into detection dicts compatible with evalv3 & tracker_v1.tracker.
    If peak_thr > mask_thr and rel_thr > 0: hysteresis / peak-adaptive mask decoding — detects any component
    exceeding mask_thr whose peak >= peak_thr, then trims its footprint to mask_p >= max(rel_thr * peak, mask_thr)."""
    mb = mask_p >= mask_thr
    if not mb.any():
        return []
    reg = ndi.binary_closing(mb, _disk(close_px)) if close_px > 0 else mb
    if close_px > 0:
        reg |= mb
    lbl, nl = ndi.label(reg)
    if nl == 0:
        return []
    dets = []
    for b, sl in enumerate(ndi.find_objects(lbl), 1):
        reg_m = (lbl[sl] == b)
        m = reg_m & mb[sl]
        peak_m = float(mask_p[sl][m].max()) if m.any() else 0.0
        if peak_thr > 0.0 and peak_m < peak_thr:
            continue
        if rel_thr > 0.0:
            adapt = max(rel_thr * peak_m, mask_thr)
            m = reg_m & (mask_p[sl] >= adapt)
        npx = int(m.sum())
        if npx < min_px:
            continue
        h_max = float(heat_p[sl][reg_m].max())
        if h_max < heat_min:
            continue
        w = mask_p[sl][m].astype(np.float64)
        wsum = w.sum()
        rr, cc = np.nonzero(m)
        r_abs = rr + sl[0].start
        c_abs = cc + sl[1].start
        e_px = ec.x0 + c_abs * ec.pix
        n_px = ec.y0 - r_abs * ec.pix
        # Probability-weighted centroid of mask
        e_cen = float((e_px * w).sum() / wsum)
        n_cen = float((n_px * w).sum() / wsum)
        # Optionally refine centre using learned per-pixel offset vectors (each pixel votes for ship centre!)
        if use_offset and off_e is not None and off_n is not None:
            oe = off_e[sl][m].astype(np.float64) * 50.0
            on = off_n[sl][m].astype(np.float64) * 50.0
            # Blend probability-weighted votes with centroid (clipped to sane radius for robustness)
            vote_e = float(((e_px + oe) * w).sum() / wsum)
            vote_n = float(((n_px + on) * w).sum() / wsum)
            if np.hypot(vote_e - e_cen, vote_n - n_cen) <= 40.0:
                e_cen = 0.5 * e_cen + 0.5 * vote_e
                n_cen = 0.5 * n_cen + 0.5 * vote_n
        # Ground velocity & variance for IMM/RTS tracker
        if use_vel and ve_map is not None and vn_map is not None:
            ve = float((ve_map[sl][m].astype(np.float64) * 5.0 * w).sum() / wsum)
            vn = float((vn_map[sl][m].astype(np.float64) * 5.0 * w).sum() / wsum)
            if lve_map is not None and lvn_map is not None:
                vve = float(np.clip(np.exp(np.clip((lve_map[sl][m].astype(np.float64) * w).sum() / wsum, -4, 4)) * 25.0, 0.5, 64.0))
                vvn = float(np.clip(np.exp(np.clip((lvn_map[sl][m].astype(np.float64) * w).sum() / wsum, -4, 4)) * 25.0, 0.5, 64.0))
            else:
                vve, vvn = 4.0, 4.0
        else:
            # High variance so IMM ignores dummy zero velocity instead of dragging moving ships toward 0!
            ve, vn, vve, vvn = 0.0, 0.0, 1000.0, 1000.0

        score = float(w.mean())
        dets.append(dict(
            e=e_cen,
            n=n_cen,
            score=score,
            ve=ve,
            vn=vn,
            pos_sd=pos_sd,
            vel_var=(vve, vvn),
            mask=(sl[0].start, sl[1].start, m),
            npx=npx,
            heat=h_max,
        ))
    return dets
