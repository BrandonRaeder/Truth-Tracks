"""Umbra open data: ranged CPHD access (header/PVP only, or a window of pulses) and collect-driven processing
choices (pulse window for a target azimuth resolution, decimation steps for a scene size).

Works on any CF8 CPHD URL or local path; nothing here is specific to a site.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import time
import urllib.parse
import urllib.request

import numpy as np

from . import cphd_io as cio

BUCKET = "https://umbra-open-data-catalog.s3.amazonaws.com/"


def url_for(key_or_url):
    if key_or_url.startswith(("http://", "https://")):
        return key_or_url
    return BUCKET + urllib.parse.quote(key_or_url)


def _range(url, a, b, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) != b - a:
                raise IOError(f"short read {len(data)} of {b - a}")
            return data
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def fetch_header(src, out_path):
    """Write header+XML+support+PVP (everything before the signal block) of a CPHD to out_path; return Collect."""
    if os.path.exists(src):
        with open(src, "rb") as f:
            head = f.read(64 * 1024)
    else:
        head = _range(url_for(src), 0, 64 * 1024)
    hdr = cio._parse_header(__import__("io").BytesIO(head))
    end = int(hdr["SIGNAL_BLOCK_BYTE_OFFSET"])
    if not (os.path.exists(out_path) and os.path.getsize(out_path) == end):
        if os.path.exists(src):
            with open(src, "rb") as f:
                data = f.read(end)
        else:
            data = _range(url_for(src), 0, end)
        with open(out_path, "wb") as f:
            f.write(data)
    col = cio.load_collect(out_path)
    col.header = hdr
    return col


class RangedSignal:
    """Rows p0..p1-1 of a remote CF8 signal block, fetched on demand with read-ahead (no local copy). Supports
    sig[a:b] for increasing, contiguous row slices (what realdata.filter_decimate does)."""

    def __init__(self, src, col, p0, p1, chunk_rows=None, workers=8, ahead=6):
        self.url = url_for(src)
        self.ns = col.num_samples
        self.off = int(col.header["SIGNAL_BLOCK_BYTE_OFFSET"])
        self.p0, self.p1 = p0, p1
        self.shape = (p1 - p0, self.ns)
        self.rowb = self.ns * 8
        self.chunk = chunk_rows or max(1, (32 << 20) // self.rowb)
        self.ex = cf.ThreadPoolExecutor(workers)
        self.ahead = ahead
        self.fut = {}
        self.t0, self.got = time.perf_counter(), 0

    def _chunk(self, k):
        r0 = k * self.chunk
        r1 = min(self.shape[0], r0 + self.chunk)
        if r0 >= r1:
            return None
        if k not in self.fut:
            self.fut[k] = self.ex.submit(lambda: np.frombuffer(
                _range(self.url, self.off + (self.p0 + r0) * self.rowb, self.off + (self.p0 + r1) * self.rowb),
                ">c8").reshape(r1 - r0, self.ns))
        return self.fut[k]

    def __getitem__(self, key):
        rows, cols = (key if isinstance(key, tuple) else (key, slice(None)))
        a, b = rows.start or 0, min(rows.stop, self.shape[0])
        k0, k1 = a // self.chunk, (b - 1) // self.chunk
        for k in range(k0, k1 + 1 + self.ahead):
            self._chunk(k)
        parts = [self.fut[k].result() for k in range(k0, k1 + 1)]
        for k in [k for k in self.fut if k < k0]:
            del self.fut[k]
        blk = np.concatenate(parts) if len(parts) > 1 else parts[0]
        out = blk[a - k0 * self.chunk:b - k0 * self.chunk][:, cols]
        self.got += out.nbytes
        return out


def signal_window(src, col, p0, p1, out_npy=None, chunk_bytes=64 << 20, workers=8, progress=True):
    """Rows p0..p1-1 of the signal block (CF8) as complex64 [p1-p0, Ns]. A local file is memory-mapped; a URL is
    fetched with parallel range requests into out_npy (resumable: an existing complete out_npy is reused)."""
    ns = col.num_samples
    off = int(col.header["SIGNAL_BLOCK_BYTE_OFFSET"])
    if os.path.exists(src):
        mm = np.memmap(src, dtype=">c8", mode="r", offset=off, shape=(col.num_vectors, ns))
        return mm[p0:p1]
    url = url_for(src)
    rowb = ns * 8
    n = p1 - p0
    done_flag = out_npy + ".done"
    if os.path.exists(done_flag):
        return np.load(out_npy, mmap_mode="r")
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.complex64, shape=(n, ns))
    rows_per = max(1, chunk_bytes // rowb)
    blocks = [(r, min(n, r + rows_per)) for r in range(0, n, rows_per)]
    t0 = time.perf_counter()

    def one(blk):
        r0, r1 = blk
        raw = _range(url, off + (p0 + r0) * rowb, off + (p0 + r1) * rowb)
        arr[r0:r1] = np.frombuffer(raw, ">c8").reshape(r1 - r0, ns)
        return (r1 - r0) * rowb

    got = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, nb in enumerate(ex.map(one, blocks)):
            got += nb
            if progress and (i % 20 == 0 or i == len(blocks) - 1):
                dt = time.perf_counter() - t0
                print(f"  signal {got / 1e9:.1f}/{n * rowb / 1e9:.1f} GB  {got / 1e6 / max(dt, 1e-3):.0f} MB/s", flush=True)
    arr.flush()
    open(done_flag, "w").close()
    return np.load(out_npy, mmap_mode="r")


def aperture_window(col, center_ecef, az_res=None):
    """Pulse slice (p0, p1) centred on the aperture spanning the angle for az_res [m] (None: all pulses)."""
    if az_res is None:
        return 0, col.num_vectors
    arp = 0.5 * (col.pvp["TxPos"] + col.pvp["RcvPos"]) - np.asarray(center_ecef)
    u = arp / np.linalg.norm(arp, axis=1, keepdims=True)
    ang = np.r_[0, np.cumsum(np.arccos(np.clip(np.sum(u[1:] * u[:-1], 1), -1, 1)))]
    need = (cio.C / col.fxc) / (2 * az_res)
    if need >= ang[-1]:
        return 0, col.num_vectors
    mid = ang[-1] / 2
    p0 = int(np.searchsorted(ang, mid - need / 2))
    p1 = int(np.searchsorted(ang, mid + need / 2))
    return p0, max(p1, p0 + 2)


def auto_steps(col, center_ecef, corners_ecef, p0=0, p1=None, margin=1.25):
    """(pulse_step, sample_step) that keep every point of corners_ecef (scene box corners incl. top/bottom heights)
    inside the decimated TOA window and Doppler band, with a safety margin."""
    p1 = col.num_vectors if p1 is None else p1
    idx = np.arange(p0, p1)
    c = np.asarray(center_ecef, float)
    pts = np.asarray(corners_ecef, float)
    tx, rx = col.pvp["TxPos"][idx], col.pvp["RcvPos"][idx]
    r = lambda x: (np.linalg.norm(tx[:, None] - x[None], axis=2) + np.linalg.norm(rx[:, None] - x[None], axis=2))
    dtoa = (r(pts) - r(c[None]))  / cio.C                              # [P, K]
    tmax = np.abs(dtoa).max()
    scss = float(np.median(col.pvp["SCSS"][idx]))
    ss = max(1, int(np.floor(1.0 / (scss * 2 * tmax * margin))))
    ddop = np.abs(np.diff(dtoa, axis=0)).max() * col.fxc            # cycles per pulse at fc
    ps = max(1, int(np.floor(1.0 / (2 * ddop * margin))))
    return ps, ss
