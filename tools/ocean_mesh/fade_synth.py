"""MIT. Two-receiver per-pulse NUFFT synthesis with smooth motion and amplitude between 0.1 s snapshots.

Every scatterer carries two states, (p0, v0, a0) valid at t_ref0 and (p1, v1, a1) valid at t_ref1. For a pulse at time t inside
the fade window [tw0, tw1], w = (t - tw0) / (tw1 - tw0) and
    position  q = (1 - w) (p0 + v0 (t - t_ref0)) + w (p1 + v1 (t - t_ref1))
    amplitude a = (1 - w) a0 + w a1
so position and amplitude are continuous across snapshot boundaries (no 0.1 s steps or phase jumps). A scatterer that exists in
only one snapshot (ship ray-tracing sets differ per snapshot) is passed with a0 or a1 = 0 and fades in or out linearly.
Same FX-domain kernel convention as tools/ocean_sar_v2.py (_kernel) and easy_gen.Synth2: phase centre 1 = monostatic, phase
centre 2 = receive only, baseline ahead along the velocity."""
from __future__ import annotations

import time

import numpy as np

C = 299_792_458.0
_K = None


def kernel():
    global _K
    if _K is None:
        import cupy as cp
        _K = cp.ElementwiseKernel(
            'float64 p0x, float64 p0y, float64 p0z, float32 v0x, float32 v0y, float32 v0z, '
            'float64 p1x, float64 p1y, float64 p1z, float32 v1x, float32 v1y, float32 v1z, '
            'float32 a0r, float32 a0i, float32 a1r, float32 a1i, '
            'float64 dt0, float64 dt1, float64 w, float64 tx0, float64 tx1, float64 tx2, float64 rx0, float64 rx1, float64 rx2, '
            'float64 r0, float64 sc0, float64 scss, float64 half, float32 sgn',
            'float32 x, complex64 c',
            '''
            const double TWO_PI = 6.283185307179586;
            const double PI = 3.141592653589793;
            double qx = (1.0 - w) * (p0x + (double)v0x * dt0) + w * (p1x + (double)v1x * dt1);
            double qy = (1.0 - w) * (p0y + (double)v0y * dt0) + w * (p1y + (double)v1y * dt1);
            double qz = (1.0 - w) * (p0z + (double)v0z * dt0) + w * (p1z + (double)v1z * dt1);
            float ar = (float)(1.0 - w) * a0r + (float)w * a1r;
            float ai = (float)(1.0 - w) * a0i + (float)w * a1i;
            double ax = qx - tx0, ay = qy - tx1, az = qz - tx2;
            double bx = qx - rx0, by = qy - rx1, bz = qz - rx2;
            double rt = sqrt(ax * ax + ay * ay + az * az);
            double rr = sqrt(bx * bx + by * by + bz * bz);
            double d = (rt + rr - r0) * (1.0 / 299792458.0);
            double car = sc0 * d; car -= floor(car);
            double xx = TWO_PI * scss * d; xx -= TWO_PI * floor((xx + PI) / TWO_PI);
            double ph = TWO_PI * car + half * xx; ph -= TWO_PI * floor(ph / TWO_PI + 0.5);
            float sn, cs; sincosf((float)ph, &sn, &cs); sn *= sgn;
            x = (float)xx;
            c = complex<float>(ar * cs - ai * sn, ar * sn + ai * cs);
            ''', 'tt_fade_fx')
    return _K


class FadeSynth2:
    def __init__(self, col, rx2, origin, eps=1e-4):
        import cupy as cp
        import cufinufft
        self.cp = cp
        pvp = col.pvp
        self.o = np.asarray(origin, np.float64)
        self.tx = np.asarray(pvp['TxPos'], np.float64) - self.o
        self.rx = [np.asarray(pvp['RcvPos'], np.float64) - self.o, np.asarray(rx2, np.float64) - self.o]
        srp = np.asarray(pvp['SRPPos'], np.float64) - self.o
        self.r0 = [np.linalg.norm(srp - self.tx, axis=1) + np.linalg.norm(srp - r, axis=1) for r in self.rx]
        self.sc0 = np.asarray(pvp['SC0'], np.float64)
        self.scss = np.asarray(pvp['SCSS'], np.float64)
        t = np.asarray(pvp['TxTime'], np.float64)
        self.t = t - t[0] + 0.5 * self.r0[0] / C
        self.ns = int(col.num_samples)
        self.sgn = int(col.sgn)
        self.plan = cufinufft.Plan(1, (self.ns,), n_trans=1, eps=eps, isign=self.sgn, dtype='complex64')
        self.out = [np.zeros((col.num_vectors, self.ns), np.complex64) for _ in range(2)]
        self.contrib = 0
        self.seconds = 0.0

    def add(self, p0_, p1_, s0, s1, tw0, tw1):
        """pulses p0_:p1_. s0 / s1 = dict(p (M,3) local ECEF-offset float64, v (M,3), a (M,) complex, t_ref) for the two states."""
        cp = self.cp
        if p1_ <= p0_ or len(s0['a']) == 0:
            return
        t0 = time.perf_counter()
        f64 = lambda x: cp.ascontiguousarray(cp.asarray(x, cp.float64))  # noqa: E731
        f32 = lambda x: cp.ascontiguousarray(cp.asarray(x, cp.float32))  # noqa: E731
        P0 = [f64(s0['p'][:, i]) for i in range(3)]
        V0 = [f32(s0['v'][:, i]) for i in range(3)]
        P1 = [f64(s1['p'][:, i]) for i in range(3)]
        V1 = [f32(s1['v'][:, i]) for i in range(3)]
        a0 = cp.asarray(s0['a'], cp.complex64)
        a1 = cp.asarray(s1['a'], cp.complex64)
        A = [cp.ascontiguousarray(a0.real), cp.ascontiguousarray(a0.imag), cp.ascontiguousarray(a1.real), cp.ascontiguousarray(a1.imag)]
        n = len(a0)
        xb = cp.empty(n, cp.float32)
        cb = cp.empty(n, cp.complex64)
        k = kernel()
        half = float(self.ns // 2)
        span = max(tw1 - tw0, 1e-12)
        for ch in range(2):
            acc = cp.empty((p1_ - p0_, self.ns), cp.complex64)
            rx, r0 = self.rx[ch], self.r0[ch]
            for i, p in enumerate(range(p0_, p1_)):
                tp = float(self.t[p])
                w = min(max((tp - tw0) / span, 0.0), 1.0)
                t_, r_ = self.tx[p], rx[p]
                k(*P0, *V0, *P1, *V1, *A, tp - s0['t_ref'], tp - s1['t_ref'], w, float(t_[0]), float(t_[1]), float(t_[2]),
                  float(r_[0]), float(r_[1]), float(r_[2]), float(r0[p]), float(self.sc0[p]), float(self.scss[p]), half,
                  np.float32(self.sgn), xb, cb)
                self.plan.setpts(xb)
                acc[i] = self.plan.execute(cb)
            self.out[ch][p0_:p1_] += acc.get()
        self.contrib += 2 * n * (p1_ - p0_)
        self.seconds += time.perf_counter() - t0


_K32 = None


def kernel32():
    """single-precision version: the two-way range to each scatterer is expanded about the phase-centre distance (host double)
    with terms to third order in |q| / |T|, so only scene-sized numbers (< 2 km) are handled in float32 on the GPU:
        |T - q| - |T| = -u.q + (|q|^2 - (u.q)^2) / (2|T|) + (u.q)(|q|^2 - (u.q)^2) / (2|T|^2) + O(|q|^4 / |T|^3)
    (|q| ~ 1 km, |T| ~ 700 km: neglected term < 1e-5 m). Positions are offsets from the SRP, so r0 = |T| + |R| exactly."""
    global _K32
    if _K32 is None:
        import cupy as cp
        _K32 = cp.ElementwiseKernel(
            'float32 p0x, float32 p0y, float32 p0z, float32 v0x, float32 v0y, float32 v0z, '
            'float32 p1x, float32 p1y, float32 p1z, float32 v1x, float32 v1y, float32 v1z, '
            'float32 a0r, float32 a0i, float32 a1r, float32 a1i, '
            'float32 dt0, float32 dt1, float32 w, float32 utx, float32 uty, float32 utz, float32 urx, float32 ury, float32 urz, '
            'float32 itn, float32 irn, float32 cyc_per_m, float32 scss_per_m, float32 half, float32 sgn',
            'float32 x, complex64 c',
            '''
            const float TWO_PI = 6.283185307f;
            const float PI = 3.14159265f;
            float qx = (1.0f - w) * (p0x + v0x * dt0) + w * (p1x + v1x * dt1);
            float qy = (1.0f - w) * (p0y + v0y * dt0) + w * (p1y + v1y * dt1);
            float qz = (1.0f - w) * (p0z + v0z * dt0) + w * (p1z + v1z * dt1);
            float ar = (1.0f - w) * a0r + w * a1r;
            float ai = (1.0f - w) * a0i + w * a1i;
            float q2 = qx * qx + qy * qy + qz * qz;
            float st = utx * qx + uty * qy + utz * qz;
            float sr = urx * qx + ury * qy + urz * qz;
            float pt = q2 - st * st, pr = q2 - sr * sr;
            float drt = -st + 0.5f * pt * itn + 0.5f * st * pt * itn * itn;
            float drr = -sr + 0.5f * pr * irn + 0.5f * sr * pr * irn * irn;
            float dm = drt + drr;                         /* two-way range minus the SRP's, metres */
            float cyc = dm * cyc_per_m; cyc -= floorf(cyc);
            float xx = scss_per_m * dm; xx -= TWO_PI * floorf((xx + PI) / TWO_PI);
            float ph = TWO_PI * cyc + half * xx; ph -= TWO_PI * floorf(ph / TWO_PI + 0.5f);
            float sn, cs; sincosf(ph, &sn, &cs); sn *= sgn;
            x = xx;
            c = complex<float>(ar * cs - ai * sn, ar * sn + ai * cs);
            ''', 'tt_fade_fx32')
    return _K32


class FadeSynth2F(FadeSynth2):
    """FadeSynth2 with the single-precision kernel (same inputs; origin must be the SRP)."""

    def __init__(self, col, rx2, origin, eps=1e-4):
        super().__init__(col, rx2, origin, eps)
        srp = np.asarray(col.pvp['SRPPos'], np.float64) - self.o
        assert np.abs(srp).max() < 1e-3, 'FadeSynth2F needs positions relative to the SRP'
        self.ut = self.tx / np.linalg.norm(self.tx, axis=1)[:, None]
        self.ur = [r / np.linalg.norm(r, axis=1)[:, None] for r in self.rx]
        self.itn = 1.0 / np.linalg.norm(self.tx, axis=1)
        self.irn = [1.0 / np.linalg.norm(r, axis=1) for r in self.rx]

    def add(self, p0_, p1_, s0, s1, tw0, tw1):
        cp = self.cp
        if p1_ <= p0_ or len(s0['a']) == 0:
            return
        t0 = time.perf_counter()
        f32 = lambda x: cp.ascontiguousarray(cp.asarray(x, cp.float32))  # noqa: E731
        P0 = [f32(s0['p'][:, i]) for i in range(3)]
        V0 = [f32(s0['v'][:, i]) for i in range(3)]
        P1 = [f32(s1['p'][:, i]) for i in range(3)]
        V1 = [f32(s1['v'][:, i]) for i in range(3)]
        a0 = cp.asarray(s0['a'], cp.complex64)
        a1 = cp.asarray(s1['a'], cp.complex64)
        A = [cp.ascontiguousarray(a0.real), cp.ascontiguousarray(a0.imag), cp.ascontiguousarray(a1.real), cp.ascontiguousarray(a1.imag)]
        n = len(a0)
        xb = cp.empty(n, cp.float32)
        cb = cp.empty(n, cp.complex64)
        k = kernel32()
        half = np.float32(self.ns // 2)
        span = max(tw1 - tw0, 1e-12)
        F = np.float32
        for ch in range(2):
            acc = cp.empty((p1_ - p0_, self.ns), cp.complex64)
            ur, irn = self.ur[ch], self.irn[ch]
            for i, p in enumerate(range(p0_, p1_)):
                tp = float(self.t[p])
                w = min(max((tp - tw0) / span, 0.0), 1.0)
                ut = self.ut[p]
                k(*P0, *V0, *P1, *V1, *A, F(tp - s0['t_ref']), F(tp - s1['t_ref']), F(w), F(ut[0]), F(ut[1]), F(ut[2]),
                  F(ur[p][0]), F(ur[p][1]), F(ur[p][2]), F(self.itn[p]), F(irn[p]), F(self.sc0[p] / C), F(2 * np.pi * self.scss[p] / C), half,
                  F(self.sgn), xb, cb)
                self.plan.setpts(xb)
                acc[i] = self.plan.execute(cb)
            self.out[ch][p0_:p1_] += acc.get()
        self.contrib += 2 * n * (p1_ - p0_)
        self.seconds += time.perf_counter() - t0