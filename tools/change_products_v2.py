"""MIT. Ocean dataset v2 change-detection products (optical pan and SAR), numpy only.

For a stack x[t, row, col] (SAR: log magnitude dB; optical: linear DN) and each stride k (frames):
  prev_s<k>[t]  = x[t] - x[t-k]                      (NaN for t < k)
  next_s<k>[t]  = x[t] - x[t+k]                      (NaN for t >= T-k)
  sym_s<k>[t]   = sign * min(|prev|, |next|) where prev and next have the same sign, else 0
                  (three-frame differencing: a mover is changed against BOTH neighbours at its current position
                   only, so the trailing / leading ghost of a two-frame difference cancels)
  median[t]     = x[t] - median_t(x)                 (v1 product: ghosts where the background median holds the ship;
                   slow / stopped ships fold into the background)
SAR coherent change between complex frames a, b (box-filtered w x w estimator):
  coherence = |<a b*>| / sqrt(<|a|^2> <|b|^2>),  coherent_change = 1 - coherence
"""
from __future__ import annotations

import numpy as np

VERSION = 'truthtracks_change_v2'


def neighbour_change(x, strides=(1,), median=True):
    x = np.asarray(x, np.float32)
    T = x.shape[0]
    out = {}
    for k in strides:
        if k >= T:
            continue
        prev = np.full_like(x, np.nan)
        nxt = np.full_like(x, np.nan)
        prev[k:] = x[k:] - x[:-k]
        nxt[:-k] = x[:-k] - x[k:]
        same = np.sign(prev) == np.sign(nxt)
        sym = np.where(same, np.sign(prev) * np.minimum(np.abs(prev), np.abs(nxt)), 0.0).astype(np.float32)
        sym[np.isnan(prev) | np.isnan(nxt)] = np.nan
        out['prev_s%d' % k] = prev
        out['next_s%d' % k] = nxt
        out['sym_s%d' % k] = sym
    if median:
        out['median'] = x - np.median(x, axis=0)[None]
    return out


def _box(a, w):
    """Separable w x w box mean of a 2-D array (edge-normalised)."""
    k = np.ones(w, np.float32) / w
    def f1(v, ax):
        return np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), ax, v)
    if np.iscomplexobj(a):
        return f1(f1(a.real, 0), 1) + 1j * f1(f1(a.imag, 0), 1)
    return f1(f1(a, 0), 1)


def _box_fast(a, w):
    try:
        from scipy.ndimage import uniform_filter
    except Exception:  # noqa: BLE001
        return _box(a, w)
    if np.iscomplexobj(a):
        return uniform_filter(a.real, w, mode='nearest') + 1j * uniform_filter(a.imag, w, mode='nearest')
    return uniform_filter(a, w, mode='nearest')


def coherence(a, b, w=5):
    num = np.abs(_box_fast(a * np.conj(b), w))
    den = np.sqrt(_box_fast(np.abs(a) ** 2, w) * _box_fast(np.abs(b) ** 2, w)) + 1e-30
    return np.clip(num / den, 0, 1).astype(np.float32)


def coherence_stack(z, lags=(1, 2), w=5):
    """z[t, row, col] complex -> {'coh_l<k>': [T, ...] (NaN for t >= T-k): coherence of frames t and t+k}."""
    T = z.shape[0]
    out = {}
    for k in lags:
        c = np.full(z.shape, np.nan, np.float32)
        for t in range(T - k):
            c[t] = coherence(z[t], z[t + k], w)
        out['coh_l%d' % k] = c
    return out


def optical_change(clip_dir, t, strides=(1, 5), geometry='raw', median_every=10):
    """Exact optical change channels for frame t of a v2 clip from its lossless 16-bit pan frames
    (geometry 'raw' = satellite view, 'orthorect' = orthorectified 0.5 m grid). Not stored: at 16-bit, 2400-4096 px and
    100 frames each float16 channel would add 1.2-3.4 GB per clip. Returns {name: float32 [H, W]} in DN."""
    from pathlib import Path
    from PIL import Image
    files = sorted((Path(clip_dir) / 'optical' / geometry).glob('*.png'))
    T = len(files)
    rd = lambda k: np.asarray(Image.open(files[k])).astype(np.float32)
    x = rd(t)
    out = {}
    for k in strides:
        prev = x - rd(t - k) if t - k >= 0 else np.full_like(x, np.nan)
        nxt = x - rd(t + k) if t + k < T else np.full_like(x, np.nan)
        same = np.sign(prev) == np.sign(nxt)
        sym = np.where(same, np.sign(prev) * np.minimum(np.abs(prev), np.abs(nxt)), 0.0)
        sym[np.isnan(prev) | np.isnan(nxt)] = np.nan
        out.update({'prev_s%d' % k: prev, 'next_s%d' % k: nxt, 'sym_s%d' % k: sym})
    if median_every:
        out['median'] = x - np.median(np.stack([rd(k) for k in range(0, T, median_every)]), 0)
    return out


def save(path, channels, **meta_arrays):
    np.savez_compressed(path, **{k: v.astype(np.float16) for k, v in channels.items()}, **meta_arrays)
