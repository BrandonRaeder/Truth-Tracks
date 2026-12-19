"""MIT. Loader helpers for Truth Tracks ocean dataset v2 clips (docs/OCEAN_DATASET_V2.md).

    from ocean_v2_loader import Clip
    c = Clip(str(WORK_ROOT / 'Dataset/ocean_v2/train/clips/c000000'))
    pan = c.optical(12)                          # uint16 [H, W] satellite pan (12-bit DN + dark 64)
    ch = c.optical_change(12, 'sym', 5)          # float32 DN, symmetric prev/next change at stride 5 (0.5 s)
    sar = c.sar_change('sym', 2)                 # float32 [frames, rows, cols] dB, stride 2 (1 s)

Change channels use tools/change_products_v2.py for both modalities, so the definitions are identical:
  prev  x[t] - x[t-k]      next  x[t] - x[t+k]      sym  sign-agreeing min(|prev|, |next|) (else 0)
  median  x[t] - median_t(x)       (NaN where a neighbour frame does not exist)
Optical channels are computed on load from the lossless 16-bit frames (exact; not stored unless --materialize). Every
stored SAR array is an uncompressed, C-contiguous .npy that np.load(..., mmap_mode='r') maps without decoding:
sar/frames/<hypothesis>.npy and change_*.npy float16 [frame, row, col], static_complex.npy complex64, sar/image.npy
complex64, sar/rd.npy float16 [block, doppler, range].
"""
from __future__ import annotations
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)

import json
from pathlib import Path

import numpy as np

import change_products_v2 as CP

GEOMETRIES = ('raw', 'ortho', 'orthorect')


class Clip:
    def __init__(self, path):
        self.dir = Path(path)
        self._cache = {}

    def json(self, rel):
        return json.loads((self.dir / rel).read_text(encoding='utf-8'))

    def frames(self, geometry='raw'):
        if geometry not in GEOMETRIES:
            raise ValueError('geometry must be one of %s' % (GEOMETRIES,))
        return sorted((self.dir / 'optical' / geometry).glob('*.png'))

    def optical(self, t, geometry='raw'):
        from PIL import Image
        return np.asarray(Image.open(self.frames(geometry)[t]))

    def optical_stack(self, geometry='raw', step=1):
        return np.stack([self.optical(t, geometry) for t in range(0, len(self.frames(geometry)), step)])

    def cache_path(self, kind, stride, geometry='raw'):
        name = 'median' if kind == 'median' else '%s_s%d' % (kind, stride)
        return self.dir / 'optical/change' / ('%s_%s.npy' % (geometry, name))

    def optical_change(self, t, kind='sym', stride=1, geometry='raw'):
        """kind: prev | next | sym | median; stride in frames (1 = 0.1 s, 5 = 0.5 s). float32 DN.
        Reads the materialized float16 cache (optical/change/) when present, else computes exactly from the frames."""
        cp = self.cache_path(kind, stride, geometry)
        if cp.is_file():
            return np.load(cp, mmap_mode='r')[t].astype(np.float32)
        if kind == 'median':
            key = ('median', geometry)
            if key not in self._cache:   # full temporal median (every frame), cached per clip
                self._cache[key] = np.median(self.optical_stack(geometry).astype(np.float32), 0)
            return self.optical(t, geometry).astype(np.float32) - self._cache[key]
        c = CP.optical_change(self.dir, t, strides=(stride,), geometry=geometry, median_every=0)
        return c['%s_s%d' % (kind, stride)]

    def sar(self, name, mmap=True):
        """Any stored SAR frame product by file stem (static, mbp_01_v02.5_h000.0, change_sym_s2, static_complex ...),
        as stored (uint8 mBP channels of the balanced / compact presets: use sar_db)."""
        return np.load(self.dir / 'sar/frames' / (name + '.npy'), mmap_mode='r' if mmap else None)

    def sar_db(self, name, frames=slice(None)):
        """A hypothesis channel in dB (float32), decoding uint8 storage (dB = offset + q * step from frames.json)."""
        a = self.sar(name)[frames]
        if a.dtype == np.uint8:
            e = self.json('sar/frames/frames.json')['encoding']['mbp_uint8']
            return e['offset_db'] + a.astype(np.float32) * e['step_db']
        return np.asarray(a, np.float32)

    def sar_channels(self):
        return sorted(p.stem for p in (self.dir / 'sar/frames').glob('*.npy'))

    def sar_change(self, kind='sym', stride=2, mmap=True):
        """kind: prev | next | sym (stride 1 = 0.5 s, 2 = 1 s) | coh | coherent_change (lag 1 or 2) | median. float16 mmap."""
        key = 'median' if kind == 'median' else {'coh': 'coh_l%d', 'coherent_change': 'coherent_change_l%d'}.get(kind, kind + '_s%d') % stride
        p = self.dir / 'sar/frames' / ('change_%s.npy' % key)
        if key == 'median' and not p.is_file():
            p = self.dir / 'sar/frames/change_median.npy'
        if p.is_file():
            return np.load(p, mmap_mode='r' if mmap else None)
        if kind == 'coherent_change':   # stored as coherence only
            return 1.0 - self.sar('change_coh_l%d' % stride).astype(np.float32)
        # size presets store coherence only: log-magnitude change is exact from the stored zero-velocity stack
        st = self.sar('static').astype(np.float32)
        ch = CP.neighbour_change(st, strides=(stride,), median=(kind == 'median'))
        return ch[key]

    def sar_static(self, complex_=False, mmap=True):
        return self.sar('static_complex' if complex_ else 'static', mmap)

    def sar_image(self, mmap=True):
        """complex64 focused image, or float16 dB magnitude (image_db.npy) for clips outside the complex subset."""
        p = self.dir / 'sar/image.npy'
        return np.load(p if p.is_file() else self.dir / 'sar/image_db.npy', mmap_mode='r' if mmap else None)

    def orthorect(self, t):
        """Satellite pan frame t orthorectified onto the 0.5 m sea-surface grid (stored keyframe, else computed exactly as
        ocean_dataset_v2.ortho_products does, from optical/raw and the label-pass camera)."""
        p = self.dir / 'optical/orthorect' / ('%06d.png' % t)
        if p.is_file():
            from PIL import Image
            return np.asarray(Image.open(p))
        import csv
        from scipy.ndimage import map_coordinates
        m = self.json('optical/ortho_meta.json')['orthorect']
        n, g = m['px'], m['gsd_m']
        cc = (np.arange(n) - (n - 1) / 2) * g
        E, N = np.broadcast_to(m['center_e_m'] + cc[None, :], (n, n)), np.broadcast_to(m['center_n_m'] - cc[:, None], (n, n))
        rows = list(csv.DictReader(open(self.dir / 'ue_run/labels/label_samples.csv', newline='')))
        r = rows[min(t, len(rows) - 1)]
        M = np.array([[float(r['world_to_camera_%d%d' % (i, j)]) for j in range(4)] for i in range(3)])
        X = M[:, 0, None, None] * E + M[:, 1, None, None] * N + M[:, 3, None, None]
        u = float(r['fx']) * X[0] / X[2] + float(r['cx'])
        v = float(r['fy']) * X[1] / X[2] + float(r['cy'])
        out = map_coordinates(self.optical(t).astype(np.float32), [v, u], order=1, mode='constant', cval=0.0)
        return np.clip(np.round(out), 0, 65535).astype(np.uint16)

    def range_doppler(self, mmap=True):
        return np.load(self.dir / 'sar/rd.npy', mmap_mode='r' if mmap else None)


def benchmark_sar(clip_dir, repeats=3):
    """ms to read one clip's full SAR frame stack (every channel, into RAM) and one random frame of every channel."""
    import time
    c = Clip(clip_dir)
    names = c.sar_channels()
    nbytes = sum((c.dir / 'sar/frames' / (n + '.npy')).stat().st_size for n in names)
    t0 = time.perf_counter()
    for _ in range(repeats):
        full = [np.array(c.sar(n)) for n in names]
    t_full = (time.perf_counter() - t0) / repeats * 1e3
    rng = np.random.default_rng(0)
    T = c.sar('static').shape[0]
    t0 = time.perf_counter()
    for _ in range(repeats * 10):
        k = int(rng.integers(T))
        one = [np.array(c.sar(n)[k]) for n in names]
    t_one = (time.perf_counter() - t0) / (repeats * 10) * 1e3
    return dict(channels=len(names), stack_bytes=nbytes, shapes={n: list(c.sar(n).shape) for n in names[:1]},
                full_stack_ms=t_full, full_stack_gb_s=nbytes / 1e9 / (t_full / 1e3), one_frame_all_channels_ms=t_one,
                note='first repeat may come from disk, later ones from the OS file cache')


def materialize(clip_dir, kinds=('prev', 'next', 'sym', 'median'), strides=(1, 5), geometries=('raw',)):
    """Write optical change channels as float16 [frame, H, W] .npy (memory-mappable) under optical/change/.
    Cost: ~2 bytes x pixels x frames per channel (raw 2400-4096 px: 1.2-3.4 GB each)."""
    c = Clip(clip_dir)
    out = c.dir / 'optical/change'
    out.mkdir(exist_ok=True)
    written = {}
    for g in geometries:
        x = c.optical_stack(g).astype(np.float32)
        ch = CP.neighbour_change(x, strides=strides, median='median' in kinds)
        for name, arr in ch.items():
            kind = name.split('_s')[0]
            if kind not in kinds:
                continue
            p = out / ('%s_%s.npy' % (g, name))
            np.save(p, arr.astype(np.float16))
            written[p.name] = p.stat().st_size
    (out / 'index.json').write_text(json.dumps(dict(version=CP.VERSION, dtype='float16 [frame, row, col], DN', files=written), indent=1))
    return written


def verify(clip_dir, frames=(1, 50, 98), strides=(1, 5)):
    """Loader vs a reference computed with change_products_v2.neighbour_change on the full stack (the SAR path)."""
    c = Clip(clip_dir)
    x = c.optical_stack().astype(np.float32)
    ref = CP.neighbour_change(x, strides=strides, median=True)
    worst = 0.0
    for t in frames:
        for k in strides:
            for kind in ('prev', 'next', 'sym'):
                a, b = c.optical_change(t, kind, k), ref['%s_s%d' % (kind, k)][t]
                ok = np.isnan(a) == np.isnan(b)
                worst = max(worst, float(np.nanmax(np.abs(a - b))) if ok.all() and np.isfinite(a).any() else (0.0 if ok.all() else np.inf))
        worst = max(worst, float(np.abs(c.optical_change(t, 'median') - ref['median'][t]).max()))
    return dict(max_abs_diff_dn=worst, frames=list(frames), strides=list(strides), passed=worst == 0.0)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='ocean v2 loader: verify (default) or --materialize optical change channels')
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--materialize', action='store_true')
    ap.add_argument('--kinds', default='prev,next,sym,median')
    ap.add_argument('--strides', default='1,5')
    ap.add_argument('--geometries', default='raw')
    a = ap.parse_args()
    for cd in a.clips:
        if a.materialize:
            print(cd, json.dumps(materialize(cd, tuple(a.kinds.split(',')), tuple(int(x) for x in a.strides.split(',')),
                                             tuple(a.geometries.split(','))), indent=1))
        else:
            print(cd, json.dumps(verify(cd), indent=1))
