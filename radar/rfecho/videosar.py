"""VideoSAR and moving-target backprojection (MBP) for FX-domain phase histories (CPHD convention).

Signal model (as written by synth.synth_fx): pulse p, sample n holds
    s_p[n] = sum_x a_x exp(j sgn 2 pi (SC0_p + n SCSS_p) dt_p(x)),  dt_p(x) = (|x - Tx_p| + |x - Rcv_p| - r0_p) / c
with r0_p the two-way range to the pulse's SRP. Backprojection evaluates
    I(x) = sum_p Q_p(dt_p(x)) exp(-j sgn 2 pi SC0_p dt_p(x)),  Q_p(tau) = sum_n w_n s_p[n] exp(-j sgn 2 pi n SCSS_p tau)
where Q_p comes from one zero-padded FFT per pulse (range compression, done once) and is linearly interpolated.

Speed:
* range compression once per pulse, never per frame;
* sub-aperture caching: pulses are cut into blocks of one frame step, every block is backprojected once onto the
  fixed grid and a frame is the (optionally tapered) sum of its CPI's blocks, so a whole video costs one
  full-aperture backprojection however much the frames overlap;
* a CUDA kernel (cupy RawKernel) that keeps everything in float32: two-way ranges come from
  (|x|^2 - 2 x.t) / (|x - t| + |t|) relative to the local origin (two fixed-point refinements), which keeps
  micrometre-level accuracy at 600 km without float64 arithmetic, and the carrier phase is reduced with an
  FMA-exact product. A numpy float64 path gives the reference answer on CPU.
* MBP: every pixel of a small chip follows a target's motion pulse by pulse (truth track: translation and
  rotation; or a constant velocity found by a sharpness search), with the same kernel.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

C0 = 299_792_458.0

_BP_SRC = r"""
extern "C" __global__ void bp(
    const float2* __restrict__ prof, const int L, const int np_,
    const float* __restrict__ pul,          // per pulse: tx(3) |tx| rx(3) |rx| off same uscale kc  (12 floats)
    const float* __restrict__ gx, const float* __restrict__ gy, const float* __restrict__ gz, const int npix,
    const float* __restrict__ xf,           // per pulse 12 floats (A row-major, b) or NULL
    const float sgn, float2* __restrict__ out)
{
    extern __shared__ float sp[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x0 = 0.f, y0 = 0.f, z0 = 0.f;
    if (i < npix) { x0 = gx[i]; y0 = gy[i]; z0 = gz[i]; }
    float accr = 0.f, acci = 0.f;
    const float TWO_PI_HI = 6.28318548202514648f;      // float(2 pi)
    const float TWO_PI_LO = -1.7484555314695172e-7f;    // 2 pi - TWO_PI_HI
    const int CH = 64;
    for (int p0 = 0; p0 < np_; p0 += CH) {
        int nch = min(CH, np_ - p0);
        __syncthreads();
        for (int k = threadIdx.x; k < nch * 12; k += blockDim.x) sp[k] = pul[p0 * 12 + k];
        if (xf) for (int k = threadIdx.x; k < nch * 12; k += blockDim.x) sp[CH * 12 + k] = xf[p0 * 12 + k];
        __syncthreads();
        if (i >= npix) continue;
        for (int q = 0; q < nch; ++q) {
            const float* P = sp + q * 12;
            float x = x0, y = y0, z = z0;
            if (xf) {
                const float* A = sp + CH * 12 + q * 12;
                x = A[0] * x0 + A[1] * y0 + A[2] * z0 + A[9];
                y = A[3] * x0 + A[4] * y0 + A[5] * z0 + A[10];
                z = A[6] * x0 + A[7] * y0 + A[8] * z0 + A[11];
            }
            float xx = x * x + y * y + z * z;
            float num = xx - 2.f * (x * P[0] + y * P[1] + z * P[2]);
            float d = num / (2.f * P[3]);
            d = num / (2.f * P[3] + d);
            d = num / (2.f * P[3] + d);
            float dr = d;
            if (P[9] > 0.5f) {
                dr = d + d;
            } else {
                float num2 = xx - 2.f * (x * P[4] + y * P[5] + z * P[6]);
                float e = num2 / (2.f * P[7]);
                e = num2 / (2.f * P[7] + e);
                e = num2 / (2.f * P[7] + e);
                dr = d + e;
            }
            dr += P[8];                                   // two-way range relative to the pulse SRP [m]
            float u = dr * P[10];                         // fractional profile index (may be negative)
            float uf = floorf(u);
            int k0 = (int)uf;
            float fr = u - uf;
            k0 %= L; if (k0 < 0) k0 += L;
            int k1 = k0 + 1; if (k1 == L) k1 = 0;
            float2 a = prof[(size_t)(p0 + q) * L + k0];
            float2 b = prof[(size_t)(p0 + q) * L + k1];
            float vr = a.x + fr * (b.x - a.x), vi = a.y + fr * (b.y - a.y);
            // phase = -sgn * kc * dr, kc = 2 pi SC0 / c; exact product via FMA, Cody-Waite reduction
            float ph = P[11] * dr;
            float pe = fmaf(P[11], dr, -ph);
            float nrev = rintf(ph * 0.15915494309189535f);
            float r = fmaf(-nrev, TWO_PI_HI, ph);
            r = fmaf(-nrev, TWO_PI_LO, r) + pe;
            float sn, cs;
            __sincosf(-sgn * r, &sn, &cs);
            accr += vr * cs - vi * sn;
            acci += vr * sn + vi * cs;
        }
    }
    if (i < npix) { out[i].x += accr; out[i].y += acci; }
}
"""

_BP_KERNEL = None


def _kernel():
    global _BP_KERNEL
    if _BP_KERNEL is None:
        import cupy as cp

        _BP_KERNEL = cp.RawKernel(_BP_SRC, "bp", options=("--use_fast_math",))
    return _BP_KERNEL


def _taylor(n, nbar=4, sll=-35.0):
    """Taylor window (amplitude), normalised to peak 1."""
    try:
        from scipy.signal.windows import taylor
        return taylor(n, nbar=nbar, sll=-sll if sll < 0 else sll, norm=True)
    except Exception:
        return np.hamming(n)


@dataclass
class Geometry:
    """Per-pulse geometry in the local frame (ECEF minus `origin`) used by range compression and backprojection."""
    origin: np.ndarray        # (3,) ECEF
    tx: np.ndarray            # (N,3)
    rx: np.ndarray            # (N,3)
    off: np.ndarray           # (N,) |tx| + |rx| - r0  [m]
    sc0: np.ndarray
    scss: np.ndarray
    t: np.ndarray             # (N,) seconds from the first pulse
    sgn: int
    mono: np.ndarray          # (N,) bool

    @classmethod
    def from_collect(cls, col, origin=None):
        pvp = col.pvp
        o = np.asarray(col.srp if origin is None else origin, np.float64)
        tx = np.asarray(pvp["TxPos"], np.float64) - o
        rx = np.asarray(pvp["RcvPos"], np.float64) - o
        srp = np.asarray(pvp["SRPPos"], np.float64) - o
        r0 = np.linalg.norm(srp - tx, axis=1) + np.linalg.norm(srp - rx, axis=1)
        off = np.linalg.norm(tx, axis=1) + np.linalg.norm(rx, axis=1) - r0
        t = np.asarray(pvp["TxTime"], np.float64)
        return cls(o, tx, rx, off, np.asarray(pvp["SC0"], np.float64), np.asarray(pvp["SCSS"], np.float64),
                   t - t[0], int(col.sgn), np.all(np.isclose(tx, rx, atol=1e-6), axis=1))

    def two_way_dr(self, pts, p):
        """Two-way range relative to pulse p's SRP [m] for local points (M,3), float64 (reference path)."""
        d = np.linalg.norm(pts - self.tx[p], axis=-1) - np.linalg.norm(self.tx[p])
        e = d if self.mono[p] else np.linalg.norm(pts - self.rx[p], axis=-1) - np.linalg.norm(self.rx[p])
        return d + e + self.off[p]


def range_compress(sig, geo: Geometry, p0, p1, upsample=8, window="taylor", xp=np):
    """Range profiles Q_p (p1-p0, L) complex64 for pulses p0:p1, L = upsample * Ns (next power of 2 if needed)."""
    s = xp.asarray(np.asarray(sig[p0:p1]), dtype=xp.complex64)
    ns = s.shape[1]
    L = int(upsample * ns)
    w = xp.asarray((_taylor(ns) if window == "taylor" else np.ones(ns)).astype(np.float32))
    s = s * w[None, :]
    if geo.sgn > 0:
        q = xp.fft.fft(s, n=L, axis=1)
    else:
        q = xp.fft.ifft(s, n=L, axis=1) * L
    return q.astype(xp.complex64), L


def _pulse_table(geo: Geometry, p0, p1, L):
    sl = slice(p0, p1)
    tx, rx = geo.tx[sl], geo.rx[sl]
    tab = np.empty((p1 - p0, 12), np.float32)
    tab[:, 0:3] = tx
    tab[:, 3] = np.linalg.norm(tx, axis=1)
    tab[:, 4:7] = rx
    tab[:, 7] = np.linalg.norm(rx, axis=1)
    tab[:, 8] = geo.off[sl]
    tab[:, 9] = geo.mono[sl]
    tab[:, 10] = L * geo.scss[sl] / C0                       # metres -> fractional profile index
    tab[:, 11] = 2 * np.pi * geo.sc0[sl] / C0                # carrier wavenumber [rad/m] (two-way range)
    return tab


def backproject(prof, L, geo: Geometry, p0, p1, grid, xform=None, out=None, xp=np):
    """Accumulate pulses p0:p1 (profiles `prof` for exactly those pulses) onto `grid` (npix,3) local coords.

    xform: optional (p1-p0, 12) per-pulse pixel transform [A (3x3 row-major), b]: x_p = A x + b (MBP).
    Returns complex64 (npix,) (added into `out` if given)."""
    npix = grid.shape[0]
    if xp is np:
        return _backproject_np(prof, L, geo, p0, p1, grid, xform, out)
    import cupy as cp

    tab = cp.asarray(_pulse_table(geo, p0, p1, L))
    g = cp.asarray(grid, dtype=cp.float32)
    gx, gy, gz = (cp.ascontiguousarray(g[:, i]) for i in range(3))
    if out is None:
        out = cp.zeros(npix, cp.complex64)
    xf = cp.asarray(np.asarray(xform, np.float32)) if xform is not None else None
    threads = 256
    blocks = (npix + threads - 1) // threads
    shmem = 64 * 12 * 4 * (2 if xf is not None else 1)
    _kernel()((blocks,), (threads,), (prof, np.int32(L), np.int32(p1 - p0), tab, gx, gy, gz, np.int32(npix),
                                      xf if xf is not None else cp.uint64(0), np.float32(geo.sgn), out),
              shared_mem=shmem)
    return out


def _backproject_np(prof, L, geo, p0, p1, grid, xform, out):
    grid = np.asarray(grid, np.float64)
    acc = np.zeros(grid.shape[0], np.complex128) if out is None else out.astype(np.complex128)
    for q, p in enumerate(range(p0, p1)):
        x = grid
        if xform is not None:
            A = np.asarray(xform[q][:9], np.float64).reshape(3, 3)
            x = grid @ A.T + np.asarray(xform[q][9:], np.float64)
        dr = geo.two_way_dr(x, p)
        u = dr * L * geo.scss[p] / C0
        k0 = np.floor(u)
        fr = u - k0
        k0 = k0.astype(np.int64) % L
        k1 = (k0 + 1) % L
        v = prof[q, k0] * (1 - fr) + prof[q, k1] * fr
        acc += v * np.exp(-1j * geo.sgn * 2 * np.pi * geo.sc0[p] / C0 * dr)
    return acc.astype(np.complex64)


# ------------------------------------------------------------------------------------------------ grids
def ground_grid(scene, origin_ecef, extent_m, spacing_m, height="dtm", center_en=(0.0, 0.0)):
    """North-up ENU grid over the scene (row 0 = north). Returns (grid (ny*nx,3) local, shape, x_axis, y_axis).

    height: "dtm", "dsm" (pixel heights from the pack, nearest cell) or a number (metres in the pack's frame)."""
    ex, ey = (extent_m, extent_m) if np.isscalar(extent_m) else extent_m
    nx, ny = int(round(ex / spacing_m)), int(round(ey / spacing_m))
    xs = center_en[0] + (np.arange(nx) - (nx - 1) / 2) * spacing_m
    ys = center_en[1] - (np.arange(ny) - (ny - 1) / 2) * spacing_m
    X, Y = np.meshgrid(xs, ys)
    if isinstance(height, str):
        src = scene.dtm if (height == "dtm" and scene.dtm is not None) else scene.dsm
        j = np.clip(np.round((X - scene.x0) / scene.res).astype(int), 0, src.shape[1] - 1)
        i = np.clip(np.round((scene.y0 - Y) / scene.res).astype(int), 0, src.shape[0] - 1)
        Z = src[i, j].astype(np.float64)
    else:
        Z = np.full_like(X, float(height))
    enu = np.stack([X, Y, Z], -1).reshape(-1, 3)
    loc = scene.origin_ecef + enu @ scene.enu_basis - np.asarray(origin_ecef, np.float64)
    return loc, (ny, nx), xs, ys


# ------------------------------------------------------------------------------------------------ video
@dataclass
class VideoPlan:
    block: int                # pulses per block (= frame step)
    n_blocks: int             # blocks per CPI
    starts: np.ndarray        # first block index of every frame
    t_center: np.ndarray      # frame centre times [s]


def plan_frames(geo: Geometry, cpi_s=1.5, step_s=0.1):
    prf = (len(geo.t) - 1) / (geo.t[-1] - geo.t[0])
    block = max(1, int(round(step_s * prf)))
    nb = max(1, int(round(cpi_s / step_s)))
    total = len(geo.t) // block
    starts = np.arange(0, total - nb + 1)
    tc = np.array([0.5 * (geo.t[s * block] + geo.t[(s + nb) * block - 1]) for s in starts])
    return VideoPlan(block, nb, starts, tc)


def videosar(sig, geo: Geometry, grid, plan: VideoPlan, upsample=8, taper=True, device="gpu", progress=True,
             on_frame=None, xform=None, label="frame"):
    """VideoSAR with sub-aperture caching. Calls on_frame(k, t_center, image (npix,) complex64 on host)
    for each frame (or returns the list of frames if on_frame is None).

    xform: optional per-pulse pixel transforms (N,12), e.g. track_xform with one fixed reference pulse for the whole
    collect. The grid is then fixed to the target, so every block is still formed once and shared by all the frames
    that contain it (moving-target VideoSAR at the cost of a single pass over the pulses)."""
    frames = []
    cb = (lambda name, k, t, img: on_frame(k, t, img)) if on_frame is not None else \
        (lambda name, k, t, img: frames.append(img))
    videosar_multi(sig, geo, plan, [(label, grid, xform)], cb, upsample=upsample, taper=taper, device=device,
                   progress=progress)
    return frames


def videosar_multi(sig, geo: Geometry, plan: VideoPlan, targets, on_frame, upsample=8, taper=True, device="gpu",
                   progress=True):
    """Several VideoSARs from one pass over the pulses: every block is range compressed once and backprojected onto
    each target's grid. targets: [(name, grid (npix,3) local, xform (N,12) or None[, aspect])], aspect = optional
    (density (N,), arc (N,)) from aspect_weights: pulses are weighted by how fast the target's aspect changes and the
    CPI taper follows the aspect path instead of time (a rotating target's PSF stays clean);
    on_frame(name, k, t_center, image (npix,) complex64 on host)."""
    xp = _xp(device)
    w = np.hamming(plan.n_blocks + 2)[1:-1] if taper and plan.n_blocks > 2 else np.ones(plan.n_blocks)
    w = w / w.mean()
    targets = [tuple(t) + (None,) * (4 - len(t)) for t in targets]
    grids = [xp.asarray(g, dtype=xp.float32) if xp is not np else g for _, g, _, _ in targets]
    cache = [dict() for _ in targets]
    t0 = time.perf_counter()
    for k, s in enumerate(plan.starts):
        for b in range(s, s + plan.n_blocks):
            if b in cache[0]:
                continue
            p0, p1 = b * plan.block, (b + 1) * plan.block
            prof, L = range_compress(sig, geo, p0, p1, upsample, xp=xp)
            for (name, _, xf, asp), g, c in zip(targets, grids, cache):
                pr = prof if asp is None else prof * xp.asarray(asp[0][p0:p1, None].astype(np.float32))
                c[b] = backproject(pr, L, geo, p0, p1, g, xp=xp, xform=None if xf is None else xf[p0:p1])
            del prof
        for (name, _, _, asp), c in zip(targets, cache):
            for b in [b for b in c if b < s]:
                del c[b]
            wk = w
            if asp is not None and taper and plan.n_blocks > 2:
                arc = asp[1]
                a0, a1 = arc[s * plan.block], arc[(s + plan.n_blocks) * plan.block - 1]
                x = np.array([arc[(s + i) * plan.block:(s + i + 1) * plan.block].mean() for i in range(plan.n_blocks)])
                x = (x - a0) / (a1 - a0) if a1 > a0 else (np.arange(plan.n_blocks) + 0.5) / plan.n_blocks
                wk = 0.54 - 0.46 * np.cos(2 * np.pi * x)
                wk = wk / wk.mean()
            img = sum(c[s + i] * float(wk[i]) for i in range(plan.n_blocks))
            on_frame(name, k, float(plan.t_center[k]), _host(img))
        if progress and (k % 10 == 0 or k == len(plan.starts) - 1):
            print(f"  frame {k + 1}/{len(plan.starts)} x {len(targets)} grids  {time.perf_counter() - t0:.1f}s",
                  flush=True)


def aspect_weights(scene, origin_ecef, geo: Geometry, P, R, t_idx_c, smooth=64):
    """(density (N,), arc (N,)) for a rotating target imaged on a body-locked chip (track_xform with reference
    pulse t_idx_c). The radar's look direction, expressed in the chip frame, traces a path whose speed changes when
    the target rolls, pitches or turns. Backprojection samples that path unevenly (a non-uniform aperture), which
    spreads energy along azimuth even with a perfect track. density re-weights each pulse by the local path speed
    (mean 1) and arc is the cumulative path length, used for the CPI taper."""
    B = np.asarray(scene.enu_basis, np.float64)
    o = np.asarray(scene.origin_ecef, np.float64) - np.asarray(origin_ecef, np.float64)
    los = geo.tx - (o + P @ B)
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    rel = np.matmul(R[t_idx_c], np.swapaxes(R, 1, 2))             # R_c R_p^T (matmul: ~50x faster than einsum here)
    u = np.matmul(rel, (los @ B.T)[:, :, None])[:, :2, 0]         # look direction in the chip plane
    ds = np.linalg.norm(np.diff(u, axis=0), axis=1)
    ds = np.r_[ds[:1], ds]
    if smooth > 1:                                                # pulse-to-pulse noise of float rounding
        ds = np.convolve(ds, np.ones(smooth) / smooth, mode="same")
    arc = np.cumsum(ds)
    return (ds / max(ds.mean(), 1e-30)).astype(np.float32), arc


# ------------------------------------------------------------------------------------------------ MBP
def chip_grid(center_enu, size_m, spacing_m, scene, origin_ecef, z=None):
    """North-up chip (ny*nx,3 local) centred on an ENU point: horizontal at that point's height, or on the surface
    z (n,n) ENU heights (e.g. a target's top surface from surface_heights)."""
    n = int(round(size_m / spacing_m))
    xs = (np.arange(n) - (n - 1) / 2) * spacing_m
    X, Y = np.meshgrid(xs, -xs)
    Z = np.full_like(X, center_enu[2]) if z is None else np.asarray(z, np.float64).reshape(X.shape)
    enu = np.stack([X + center_enu[0], Y + center_enu[1], Z], -1).reshape(-1, 3)
    return scene.origin_ecef + enu @ scene.enu_basis - np.asarray(origin_ecef, np.float64), (n, n)


def surface_heights(movers, actor, t, center_enu, size_m, spacing_m, grow=1):
    """Top-surface ENU heights (n,n) of one mover at time t on the chip_grid layout: the highest sample in each cell
    (rigid bodies only), cells without samples at the pivot height, gaps closed by a (2*grow+1)^2 max filter.
    Backprojecting onto this surface instead of a flat plane keeps superstructure focused while the target rolls,
    pitches or yaws."""
    n = int(round(size_m / spacing_m))
    R, T = movers.body_pose(t)
    zs = np.full((n, n), -np.inf)
    for bi, b in enumerate(movers.bodies):
        if b.actor != actor or b.kind == "rotor":
            continue
        p = movers.pts[movers.body == bi] @ R[bi].T + T[bi]
        j = np.round((p[:, 0] - center_enu[0]) / spacing_m + (n - 1) / 2).astype(int)
        i = np.round(-(p[:, 1] - center_enu[1]) / spacing_m + (n - 1) / 2).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        np.maximum.at(zs, (i[ok], j[ok]), p[ok, 2])
    if grow > 0:
        from scipy.ndimage import maximum_filter
        zs = maximum_filter(zs, size=2 * grow + 1)
    return np.where(np.isfinite(zs), np.maximum(zs, center_enu[2]), center_enu[2])


def track_xform(scene, origin_ecef, P, R, t_idx_c, rotate=True):
    """Per-pulse pixel transforms (N,12) that carry a chip defined at pulse t_idx_c along a target track.

    P (N,3) ENU pivot positions and R (N,3,3) body->ENU rotations at the pulse times. In local (ECEF - origin)
    coordinates: x_p = A_p x + b_p with A_p = B^T R_p R_c^T B, b_p = (o + B^T P_p) - A_p (o + B^T P_c), where B
    rows are the ENU unit vectors (scene.enu_basis) and o the scene origin in the local frame."""
    B = np.asarray(scene.enu_basis, np.float64)
    o = np.asarray(scene.origin_ecef, np.float64) - np.asarray(origin_ecef, np.float64)
    Rc = R[t_idx_c]
    if rotate:
        A = B.T @ R @ (Rc.T @ B)                             # B^T R_p Rc^T B (matmul: einsum took ~0.4 s per track)
    else:
        A = np.broadcast_to(np.eye(3), (len(P), 3, 3))
    pc = o + P[t_idx_c] @ B
    b = (o + P @ B) - A @ pc
    return np.concatenate([A.reshape(-1, 9), b], 1).astype(np.float32)


def cv_xform(scene, v_enu, t, t_c):
    """Constant-velocity transforms (N,12): x_p = x + v (t_p - t_c) (v in ENU m/s)."""
    B = np.asarray(scene.enu_basis, np.float64)
    v = np.asarray(v_enu, np.float64) @ B
    A = np.broadcast_to(np.eye(3).ravel(), (len(t), 9))
    b = (np.asarray(t) - t_c)[:, None] * v[None]
    return np.concatenate([A, b], 1).astype(np.float32)


def mbp(sig, geo: Geometry, grid, p0, p1, xform, upsample=8, device="gpu", taper=True, chunk=4096):
    """Moving-target backprojection of pulses p0:p1 onto a chip whose pixels follow `xform` (N_total,12)."""
    xp = _xp(device)
    g = xp.asarray(grid, dtype=xp.float32) if xp is not np else grid
    out = None
    n = p1 - p0
    w = np.hamming(n) if taper else np.ones(n)
    for a in range(p0, p1, chunk):
        b = min(p1, a + chunk)
        prof, L = range_compress(sig, geo, a, b, upsample, xp=xp)
        prof = prof * xp.asarray(w[a - p0:b - p0, None].astype(np.float32))
        out = backproject(prof, L, geo, a, b, g, xform=xform[a:b], out=out, xp=xp)
    return _host(out)


def sharpness(img):
    a = np.abs(np.asarray(img)).astype(np.float64) ** 2
    return float((a ** 2).sum() / max(a.sum() ** 2, 1e-30))


def search_velocity(sig, geo, grid, p0, p1, scene, v0=(0.0, 0.0), span=15.0, steps=(7, 7, 7), shrink=0.35,
                    device="gpu", pulse_stride=1, vz=0.0):
    """Constant (vE, vN) maximising image sharpness, coarse to fine. Returns (v_enu (3,), sharpness)."""
    t = geo.t
    tc = 0.5 * (t[p0] + t[p1 - 1])
    best = (np.array([v0[0], v0[1], vz]), -1.0)
    centre, s = np.array(v0, float), float(span)
    for n in steps:
        vals = np.linspace(-s, s, n)
        for dvx in vals:
            for dvy in vals:
                v = np.array([centre[0] + dvx, centre[1] + dvy, vz])
                xf = cv_xform(scene, v, t, tc)
                img = mbp(sig, geo, grid, p0, p1, xf, device=device) if pulse_stride == 1 else \
                    _mbp_strided(sig, geo, grid, p0, p1, xf, pulse_stride, device)
                sh = sharpness(img)
                if sh > best[1]:
                    best = (v, sh)
        centre, s = best[0][:2].copy(), s * shrink
    return best


def _mbp_strided(sig, geo, grid, p0, p1, xf, stride, device):
    xp = _xp(device)
    idx = np.arange(p0, p1, stride)
    g = xp.asarray(grid, dtype=xp.float32) if xp is not np else grid
    sub = _SubGeo(geo, idx)
    prof, L = range_compress(np.asarray(sig)[idx], sub, 0, len(idx), xp=xp)
    return _host(backproject(prof, L, sub, 0, len(idx), g, xform=xf[idx], xp=xp))


def _SubGeo(geo, idx):
    return Geometry(geo.origin, geo.tx[idx], geo.rx[idx], geo.off[idx], geo.sc0[idx], geo.scss[idx], geo.t[idx],
                    geo.sgn, geo.mono[idx])


# ------------------------------------------------------------------------------------------------ helpers
def _xp(device):
    if device == "gpu":
        import cupy as cp
        return cp
    return np


def _host(a):
    try:
        import cupy as cp
        if isinstance(a, cp.ndarray):
            return a.get()
    except ImportError:
        pass
    return np.asarray(a)


def to_db8(img, ref_db, dyn_db=40.0):
    """|img| -> uint8 over [ref_db - dyn_db, ref_db] dB."""
    d = 20 * np.log10(np.abs(img) + 1e-30)
    return np.clip((d - (ref_db - dyn_db)) / dyn_db * 255, 0, 255).astype(np.uint8)


def write_mp4(frames_u8, path, fps=10, crf=16):
    """Write a list of HxW (gray) or HxWx3 uint8 frames to H.264 MP4 with ffmpeg."""
    import subprocess

    f0 = frames_u8[0]
    h, w = f0.shape[:2]
    pix = "gray" if f0.ndim == 2 else "rgb24"
    pad_w, pad_h = w + (w % 2), h + (h % 2)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-vf", f"pad={pad_w}:{pad_h}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
           "-movflags", "+faststart", path]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_u8:
        pr.stdin.write(np.ascontiguousarray(f).tobytes())
    pr.stdin.close()
    if pr.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return path
