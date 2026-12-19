"""MIT. Fast OpenEXR reader for Truth Tracks' MRQ outputs (scanline; uncompressed / ZIPS / ZIP), numpy + zlib only.

Same results as tools/labels_v1.read_exr (bit-identical arrays; verify with `python exr_fast.py <exr> ...`), but:
  * the ZIP byte predictor runs as a uint8 cumulative sum (wraps mod 256) instead of int64 arithmetic;
  * each block is de-interleaved with one reshape instead of a per-row / per-channel loop;
  * blocks are inflated in a thread pool (zlib releases the GIL).
"""
from __future__ import annotations

import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_DT = {0: np.uint32, 1: np.float16, 2: np.float32}
_POOL = ThreadPoolExecutor(8)


def _header(data):
    assert data[:4] == b'\x76\x2f\x31\x01', 'not an EXR'
    pos = 8
    attrs = {}
    while True:
        end = data.index(b'\0', pos)
        name = data[pos:end].decode()
        pos = end + 1
        if not name:
            break
        end = data.index(b'\0', pos)
        kind = data[pos:end].decode()
        pos = end + 1
        size = struct.unpack_from('<i', data, pos)[0]
        pos += 4
        attrs[name] = (kind, data[pos:pos + size])
        pos += size
    channels = []
    raw = attrs['channels'][1]
    q = 0
    while raw[q] != 0:
        end = raw.index(b'\0', q)
        cname = raw[q:end].decode()
        q = end + 1
        ptype = struct.unpack_from('<i', raw, q)[0]
        q += 16
        channels.append((cname, ptype))
    return attrs, channels, pos


def _unpredict(block):
    b = np.frombuffer(zlib.decompress(block), np.uint8).copy()
    b[1:] -= 128                               # uint8: wraps exactly like (x - 128) mod 256
    u = np.cumsum(b, dtype=np.uint8)           # t[i] = t[i-1] + b[i] - 128 (mod 256)
    half = (len(u) + 1) // 2
    res = np.empty_like(u)
    res[0::2] = u[:half]
    res[1::2] = u[half:]
    return res


def read_exr(path, channels=None):
    data = Path(path).read_bytes()
    attrs, chans, pos = _header(data)
    x0, y0, x1, y1 = struct.unpack('<4i', attrs['dataWindow'][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    comp = attrs['compression'][1][0]
    lines = {0: 1, 2: 1, 3: 16}.get(comp)
    if lines is None:
        raise ValueError(f'unsupported EXR compression {comp} in {path}')
    nchunks = (h + lines - 1) // lines
    offsets = struct.unpack_from(f'<{nchunks}Q', data, pos)
    types = {t for _, t in chans}
    out = {c: np.empty((h, w), _DT[t]) for c, t in chans if channels is None or c in channels}

    def block_of(off):
        y, size = struct.unpack_from('<ii', data, off)
        n = min(lines, y1 + 1 - y)
        expect = sum(n * w * np.dtype(_DT[t]).itemsize for _, t in chans)
        blk = data[off + 8: off + 8 + size]
        buf = _unpredict(blk) if comp != 0 and size < expect else np.frombuffer(blk, np.uint8)
        return y, n, buf
    for y, n, buf in _POOL.map(block_of, offsets):
        r0 = y - y0
        if len(types) == 1:   # one sample type: rows are [channel][w] for each scanline
            arr = buf.view(_DT[chans[0][1]]).reshape(n, len(chans), w)
            for ci, (c, _) in enumerate(chans):
                if c in out:
                    out[c][r0:r0 + n] = arr[:, ci, :]
        else:
            p = 0
            for r in range(n):
                for c, t in chans:
                    sz = w * np.dtype(_DT[t]).itemsize
                    if c in out:
                        out[c][r0 + r] = buf[p:p + sz].view(_DT[t])
                    p += sz
    return out


if __name__ == '__main__':
    import sys
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from labels_v1 import read_exr as slow
    for p in sys.argv[1:]:
        t0 = time.perf_counter()
        a = slow(p)
        t1 = time.perf_counter()
        b = read_exr(p)
        t2 = time.perf_counter()
        same = set(a) == set(b) and all(a[k].dtype == b[k].dtype and np.array_equal(a[k].view(np.uint8), b[k].view(np.uint8)) for k in a)
        print('%s identical=%s old %.2f s new %.2f s' % (Path(p).name, same, t1 - t0, t2 - t1))
