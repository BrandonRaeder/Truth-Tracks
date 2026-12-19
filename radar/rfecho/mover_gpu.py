"""Batched GPU synthesis of the moving bodies (and the shadows they cast) for synth_fx.

The per-pulse path in synth.py evaluates the movers with ~40 small cupy calls, several of which synchronise, and then
runs the NUFFT over every mover sample and every shadow candidate, although most of them have zero amplitude on any
given pulse (back-facing samples, actors outside the scene, candidates not in shadow). This module does the same
arithmetic for a batch of K pulses at a time:

* body poses for all K pulse times at once on the CPU (MoverSet.body_pose_many);
* one fused kernel for all K x P mover samples: position, incidence, amplitude, two-way delay and NUFFT inputs, plus
  the shadow raster (atomic max of the line-of-sight coordinate, one raster per pulse);
* one fused kernel for all K x Nc shadow candidates: raster lookup, shadow mask and NUFFT inputs;
* stream compaction: only non-zero contributions go to the NUFFT (zero strengths add exactly zero);
* one device-to-host copy per batch.

The arithmetic follows movers.MoverSet.scatterers, mover_shadow.ShadowedMovers.shadow_mask and synth._fx_kernel
term by term in float64 (amplitudes rounded to float32 exactly where the per-pulse path rounds them), so the result
matches the per-pulse path to NUFFT tolerance.
"""
from __future__ import annotations

import os
import time

import numpy as np

_SRC = r"""
#define TWO_PI 6.283185307179586
#define PI 3.141592653589793

__device__ __forceinline__ unsigned long long enc(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    return (b & 0x8000000000000000ULL) ? ~b : (b | 0x8000000000000000ULL);
}
__device__ __forceinline__ double dec(unsigned long long e) {
    unsigned long long b = (e & 0x8000000000000000ULL) ? (e & 0x7FFFFFFFFFFFFFFFULL) : ~e;
    return __longlong_as_double((long long)b);
}

// FX-domain NUFFT inputs of a point at (px,py,pz) with |p|^2 = pp and complex amplitude (ar, ai) (float32 like synth)
__device__ __forceinline__ void fx(double px, double py, double pz, double pp, float ar, float ai,
                                   const double* f, double half, float sgn, double* xo, double2* co) {
    // f: tx0 tx1 tx2 |tx|^2 rx0 rx1 rx2 |rx|^2 same r0 sc0 scss
    double rt = sqrt(pp - 2.0 * (px * f[0] + py * f[1] + pz * f[2]) + f[3]);
    double rr = (f[8] != 0.0) ? rt : sqrt(pp - 2.0 * (px * f[4] + py * f[5] + pz * f[6]) + f[7]);
    double dt = (rt + rr - f[9]) * (1.0 / 299792458.0);
    double car = f[10] * dt;
    car -= floor(car);
    double xx = TWO_PI * f[11] * dt;
    xx -= TWO_PI * floor((xx + PI) / TWO_PI);
    double ph = TWO_PI * car + half * xx;
    ph -= TWO_PI * floor(ph / TWO_PI + 0.5);
    float sn, cs;
    sincosf((float)ph, &sn, &cs);
    sn *= sgn;
    *xo = xx;
    *co = make_double2((double)(ar * cs - ai * sn), (double)(ar * sn + ai * cs));
}

extern "C" __global__ void movers_k(
    const double* __restrict__ pts, const double* __restrict__ nrm, const long long* __restrict__ body,
    const long long* __restrict__ sact, const long long* __restrict__ mat, const double* __restrict__ s0tab,
    int ntheta, double tab_step, const double* __restrict__ spec, const double* __restrict__ rcs_hard,
    const double2* __restrict__ phase, double area, double spec_coef, double spec_w, double hard_w,
    const double* __restrict__ Mb, const double* __restrict__ Tb, const unsigned char* __restrict__ on,
    const double* __restrict__ F, double half, float sgn,
    int do_shadow, const double* __restrict__ W, const double* __restrict__ lo, double cell, int na, int nb,
    unsigned long long* __restrict__ ras,
    long long P, int nB, int A, int K, long long ntot, double* __restrict__ xo, double2* __restrict__ co)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= P * (long long)K) return;
    int k = (int)(gid / P);
    long long i = gid - (long long)k * P;
    long long b = body[i];
    const double* M = Mb + ((long long)k * nB + b) * 9;
    const double* T = Tb + ((long long)k * nB + b) * 3;
    double q0 = pts[3 * i], q1 = pts[3 * i + 1], q2 = pts[3 * i + 2];
    double p0 = q0 * M[0] + q1 * M[3] + q2 * M[6] + T[0];
    double p1 = q0 * M[1] + q1 * M[4] + q2 * M[7] + T[1];
    double p2 = q0 * M[2] + q1 * M[5] + q2 * M[8] + T[2];
    double m0 = nrm[3 * i], m1 = nrm[3 * i + 1], m2 = nrm[3 * i + 2];
    double n0 = m0 * M[0] + m1 * M[3] + m2 * M[6];
    double n1 = m0 * M[1] + m1 * M[4] + m2 * M[7];
    double n2 = m0 * M[2] + m1 * M[5] + m2 * M[8];
    const double* f = F + (long long)k * 12;
    bool act = on[(long long)k * A + sact[i]] != 0;

    double l0 = f[0] - p0, l1 = f[1] - p1, l2 = f[2] - p2;
    double ln = sqrt(l0 * l0 + l1 * l1 + l2 * l2);
    l0 /= ln; l1 /= ln; l2 /= ln;
    double c = n0 * l0 + n1 * l1 + n2 * l2;
    c = fmin(fmax(c, -1.0), 1.0);
    float ar = 0.0f, ai = 0.0f;
    if (c > 0.0 && act) {
        double th = acos(fmin(fmax(c, 0.0), 1.0));
        long long idx = (long long)(th * (180.0 / PI / tab_step));
        if (idx > ntheta - 1) idx = ntheta - 1;
        double sig = s0tab[mat[i] * ntheta + idx] * area;
        double e1 = th / spec_w, e2 = th / hard_w;
        sig += spec[i] * spec_coef * exp(-(e1 * e1));
        sig += rcs_hard[i] * exp(-(e2 * e2));
        double s = sqrt(sig);
        double2 ph = phase[i];
        ar = (float)(s * ph.x);
        ai = (float)(s * ph.y);
    }
    long long o = (long long)k * ntot + i;
    if (ar != 0.0f || ai != 0.0f) {
        fx(p0, p1, p2, p0 * p0 + p1 * p1 + p2 * p2, ar, ai, f, half, sgn, xo + o, co + o);
    } else {
        xo[o] = 0.0; co[o] = make_double2(0.0, 0.0);
    }
    if (do_shadow && act) {
        const double* w = W + (long long)k * 9;      // columns ea, eb, u: w[r*3 + c]
        double ga = p0 * w[0] + p1 * w[3] + p2 * w[6];
        double gb = p0 * w[1] + p1 * w[4] + p2 * w[7];
        double gu = p0 * w[2] + p1 * w[5] + p2 * w[8];
        double fa = floor((ga - lo[2 * k]) / cell), fb = floor((gb - lo[2 * k + 1]) / cell);
        if (fa >= 0.0 && fa < (double)na && fb >= 0.0 && fb < (double)nb) {
            long long cidx = (long long)fa * nb + (long long)fb;
            atomicMax(ras + (long long)k * na * nb + cidx, enc(gu));
        }
    }
}

extern "C" __global__ void proj_k(const double* __restrict__ gp, const double* __restrict__ W, long long Nc, int K,
                                  double* __restrict__ G)
{   // G (K, 3, Nc): candidate positions projected on each pulse's (ea, eb, u)
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= Nc * (long long)K) return;
    int k = (int)(gid / Nc);
    long long j = gid - (long long)k * Nc;
    const double* w = W + (long long)k * 9;
    double x = gp[3 * j], y = gp[3 * j + 1], z = gp[3 * j + 2];
    double* g = G + (long long)k * 3 * Nc + j;
    g[0] = x * w[0] + y * w[3] + z * w[6];
    g[Nc] = x * w[1] + y * w[4] + z * w[7];
    g[2 * Nc] = x * w[2] + y * w[5] + z * w[8];
}

extern "C" __global__ void cands_k(
    const double* __restrict__ G, const double* __restrict__ gp, const double* __restrict__ gpp,
    const double2* __restrict__ amp, const double* __restrict__ lo, double cell, int na, int nb, int reach,
    double clear, const unsigned long long* __restrict__ ras, const double* __restrict__ F, double half, float sgn,
    long long Nc, int K, long long ntot, long long off, double* __restrict__ xo, double2* __restrict__ co)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= Nc * (long long)K) return;
    int k = (int)(gid / Nc);
    long long j = gid - (long long)k * Nc;
    const double* g = G + (long long)k * 3 * Nc + j;              // G (K, 3, Nc)
    long long ia0 = (long long)floor((g[0] - lo[2 * k]) / cell);
    long long ib0 = (long long)floor((g[Nc] - lo[2 * k + 1]) / cell);
    const unsigned long long* r = ras + (long long)k * na * nb;
    unsigned long long top = 0ULL;                                  // below enc(-inf)
    for (int da = -reach; da <= reach; ++da) {
        long long ia = ia0 + da; ia = ia < 0 ? 0 : (ia > na - 1 ? na - 1 : ia);
        for (int db = -reach; db <= reach; ++db) {
            long long ib = ib0 + db; ib = ib < 0 ? 0 : (ib > nb - 1 ? nb - 1 : ib);
            unsigned long long v = r[ia * nb + ib];
            top = v > top ? v : top;
        }
    }
    long long o = (long long)k * ntot + off + j;
    double t = dec(top);
    if (top != 0ULL && t > g[2 * Nc] + clear) {
        double2 a = amp[j];
        float ar = (float)(-a.x), ai = (float)(-a.y);
        fx(gp[3 * j], gp[3 * j + 1], gp[3 * j + 2], gpp[j], ar, ai, F + (long long)k * 12, half, sgn, xo + o, co + o);
    } else {
        xo[o] = 0.0; co[o] = make_double2(0.0, 0.0);
    }
}
"""

_MOD = None


def _module():
    global _MOD
    if _MOD is None:
        import cupy as cp

        _MOD = cp.RawModule(code=_SRC, options=("-std=c++14",))
    return _MOD


def supported(movers, precision):
    from .mover_shadow import ShadowedMovers
    from .movers import MoverSet

    if os.environ.get("RFECHO_MOVER_BATCH", "1") == "0" or precision != "double":
        return False
    # exact types only: a subclass may override scatterers/shadow_mask, which the kernels would silently ignore
    base = movers.movers if type(movers) is ShadowedMovers else movers
    return type(movers) in (ShadowedMovers, MoverSet) and type(base) is MoverSet


def synth_movers_batched(movers, band, pol, B, o, t_all, tx_all, rcv_all, srp_all, sc0, scss, sgn, ns, eps,
                         out, stats, progress=True, batch=None, debug=None):
    """Fill out (N, ns) complex64 with the echo of `movers` (MoverSet or ShadowedMovers) on every pulse.
    B: ENU basis (3,3); o: scene origin in the synth local frame; t_all: mover time per pulse; tx/rcv/srp_all (N,3)
    in the synth local frame; sc0/scss (N,)."""
    import cupy as cp
    import cufinufft

    from .mover_shadow import ShadowedMovers

    t_start = time.perf_counter()
    sh = movers if isinstance(movers, ShadowedMovers) else None
    M = sh.movers if sh is not None else movers
    n_pulses = len(t_all)
    P = len(M)
    Nc = len(sh.cand_amp) if sh is not None else 0
    ntot = P + Nc
    mod = _module()
    kmov = mod.get_function("movers_k")
    kcand = mod.get_function("cands_k")
    kproj = mod.get_function("proj_k")

    dev = M.device_arrays(cp, band, pol)
    pts = cp.ascontiguousarray(dev["pts"])
    nrm = cp.ascontiguousarray(dev["nrm"])
    body = cp.ascontiguousarray(dev["body"].astype(cp.int64))
    sact = cp.asarray(M._body_actor[M.body].astype(np.int64))
    mat = cp.asarray(M.mat.astype(np.int64))
    s0tab = cp.ascontiguousarray(dev["s0tab"].astype(cp.float64))
    spec = cp.ascontiguousarray(dev["spec"].astype(cp.float64))
    rcs = cp.ascontiguousarray(dev["rcs_hard"].astype(cp.float64))
    phase = cp.ascontiguousarray(dev["phase"].astype(cp.complex128))
    area = float(M.area)
    spec_coef = float(4 * np.pi * M.area ** 2 / dev["lam"] ** 2)
    n_act = M.pos.shape[0]
    nB = M.n_bodies
    o = np.asarray(o, np.float64)

    if Nc:
        gp_h = np.asarray(sh.cand_rel, np.float64) + o
        gp = cp.asarray(gp_h)
        gpp = (gp * gp).sum(axis=1)
        camp = cp.asarray(np.asarray(sh.cand_amp, np.complex128))
        na, nb = sh.shape
        cell, reach, clear = float(sh.cell), int(sh.reach), float(sh.clear)
    else:
        na = nb = 1
        cell, reach, clear = 1.0, 0, 0.0

    # batch size: bounded by GPU memory (x + c per point, the shadow rasters, G)
    per_pulse = ntot * 24 + (na * nb * 8 if Nc else 0) + Nc * 24 + 2 * ntot * 24   # + compaction buffers
    free, _ = cp.cuda.Device().mem_info
    kmax = int(batch or os.environ.get("RFECHO_MOVER_BATCH_K", 0) or max(1, min(64, int(0.5 * free / per_pulse))))
    K = max(1, min(kmax, n_pulses))
    X = cp.empty((K, ntot), cp.float64)
    Cb = cp.empty((K, ntot), cp.complex128)
    ras = cp.empty((K, na * nb), cp.uint64) if Nc else cp.empty((1, 1), cp.uint64)
    obuf = cp.empty((K, ns), cp.complex128)
    Gb = cp.empty((K, 3, Nc), cp.float64) if Nc else None
    from .synth import gpu_nufft_opts

    plan = cufinufft.Plan(1, (ns,), n_trans=1, eps=eps, isign=sgn, dtype="complex128", **gpu_nufft_opts())
    half = float(ns // 2)
    threads = 256
    enc_neg_inf = np.uint64(0x000FFFFFFFFFFFFF)
    t_geo = t_nu = 0.0
    n_nz = 0
    step = max(1, n_pulses // 20)
    if progress:
        print(f"  movers (batched): {P:,} samples + {Nc:,} shadow candidates, {K} pulses per batch", flush=True)

    prof = {} if os.environ.get("RFECHO_MOVER_PROF") else None
    tm = [0.0]

    def mark(name):
        if prof is not None:
            cp.cuda.Device().synchronize()
            now = time.perf_counter()
            prof[name] = prof.get(name, 0.0) + now - tm[0]
            tm[0] = now

    for p0 in range(0, n_pulses, K):
        tg = time.perf_counter()
        tm[0] = tg
        k = min(K, n_pulses - p0)
        sl = slice(p0, p0 + k)
        ts = t_all[sl]
        R, T = M.body_pose_many(ts)                                         # (k,B,3,3), (k,B,3)
        Mh = np.einsum("kbji,jl->kbil", R, B)                               # R^T @ B
        Th = T @ B + o
        onh = M.actor_active_many(ts).astype(np.uint8)                      # (k,A)
        tx, rc, srp = tx_all[sl], rcv_all[sl], srp_all[sl]
        same = np.all(tx == rc, axis=1).astype(np.float64)
        r0 = np.linalg.norm(srp - tx, axis=1) + np.linalg.norm(srp - rc, axis=1)
        Fh = np.concatenate([tx, np.einsum("ki,ki->k", tx, tx)[:, None], rc, np.einsum("ki,ki->k", rc, rc)[:, None],
                             same[:, None], r0[:, None], sc0[sl, None], scss[sl, None]], 1)
        mark("cpu_pose")
        Mg = cp.asarray(np.ascontiguousarray(Mh))
        Tg = cp.asarray(np.ascontiguousarray(Th))
        ong = cp.asarray(np.ascontiguousarray(onh))
        Fg = cp.asarray(np.ascontiguousarray(Fh))
        if Nc:
            Wh = np.stack([np.stack(sh._basis(tx[i] - o), 1) for i in range(k)])          # (k,3,3) columns ea,eb,u
            Wg = cp.asarray(Wh)
            n = Nc * k
            kproj(((n + threads - 1) // threads,), (threads,), (gp, Wg, np.int64(Nc), np.int32(k), Gb))
            G = Gb[:k]
            log = cp.ascontiguousarray(G[:, :2].min(axis=2) - 4 * cell)                   # (k,2)
            ras[:k].fill(enc_neg_inf)
            mark("G_lo_ras")
        else:
            Wg = cp.zeros((k, 9))
            log = cp.zeros((k, 2))
        n = P * k
        kmov(((n + threads - 1) // threads,), (threads,),
             (pts, nrm, body, sact, mat, s0tab, np.int32(dev["ntheta"]), np.float64(dev["step"]), spec, rcs, phase,
              np.float64(area), np.float64(spec_coef), np.float64(dev["spec_w"]), np.float64(dev["hard_w"]),
              Mg, Tg, ong, Fg, np.float64(half), np.float32(sgn),
              np.int32(1 if Nc else 0), Wg, log, np.float64(cell), np.int32(na), np.int32(nb), ras,
              np.int64(P), np.int32(nB), np.int32(n_act), np.int32(k), np.int64(ntot), X, Cb))
        mark("k_movers")
        if Nc:
            n = Nc * k
            kcand(((n + threads - 1) // threads,), (threads,),
                  (G, gp, gpp, camp, log, np.float64(cell), np.int32(na), np.int32(nb), np.int32(reach),
                   np.float64(clear), ras, Fg, np.float64(half), np.float32(sgn), np.int64(Nc), np.int32(k),
                   np.int64(ntot), np.int64(P), X, Cb))
        mark("k_cands")
        Cv = Cb[:k]
        if debug is not None and p0 == 0:
            debug.update(X=X[:k].get(), C=Cv.get(), P=P)
        nz = (Cv.real != 0) | (Cv.imag != 0)
        counts = nz.sum(axis=1).get()
        idx = cp.flatnonzero(nz)
        xs = X[:k].ravel()[idx]
        cs = Cv.ravel()[idx]
        mark("compact")
        cp.cuda.Device().synchronize()
        tn = time.perf_counter()
        t_geo += tn - tg
        s = 0
        for i in range(k):
            e = s + int(counts[i])
            if e > s:
                plan.setpts(xs[s:e])
                plan.execute(cs[s:e], out=obuf[i])
            else:
                obuf[i].fill(0)
            s = e
        mark("nufft")
        n_nz += s
        out[sl] = obuf[:k].get().astype(np.complex64)
        mark("d2h")
        t_nu += time.perf_counter() - tn
        if progress and (p0 // K) % max(1, step // K) == 0:
            print(f"  pulse {p0}/{n_pulses}  {time.perf_counter() - t_start:.1f}s elapsed", flush=True)
    stats.geometry_s += t_geo
    stats.nufft_s += t_nu
    if prof is not None:
        print("  mover_gpu profile [s]:", {k_: round(v, 2) for k_, v in prof.items()}, flush=True)
    stats.extra.update(mover_batch=K, mover_nonzero_per_pulse=n_nz / max(n_pulses, 1))
