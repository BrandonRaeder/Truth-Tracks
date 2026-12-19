"""MIT. Persistent, parallel byte-range cache for remote rasters (performance only: GDAL decodes the same bytes).

Remote GeoTIFF / COG reads went through GDAL /vsicurl/ (in-memory cache, one process) or tools/bounded_cog.py (64 KiB
serial range requests through the 2 GiB LRU download cache). Builds therefore re-downloaded the same source tiles
(neighbouring locations share them) and spent most of their network time on request latency. This module serves those
reads from fixed-size blocks stored under $TT_WORK_ROOT/cache/ranges (TT_RANGE_CACHE), fetched with parallel range
requests and sequential read-ahead. A remote file is identified by its URL without query string (signed / SAS URLs
change per request) plus its size and validator (ETag, else Last-Modified); a changed remote file gets a new identity.

    rasterio.open(url, opener=range_cache_v1.opener)        # perf_patches_v1 routes plain https reads here
    RemoteSource.get(url).read_range(start, end)            # bounded_cog blocks
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import collections
import hashlib
import io
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT_DIR = Path(os.environ.get('TT_RANGE_CACHE', str(WORK_ROOT / 'cache/ranges')))
BLOCK = 1 << 20
READ_AHEAD = int(os.environ.get('TT_RANGE_READ_AHEAD', '24'))   # blocks scheduled beyond a sequential read
CONNECTIONS = int(os.environ.get('TT_RANGE_CONNECTIONS', '12'))
MEM_BLOCKS = int(os.environ.get('TT_RANGE_MEM_BLOCKS', '1024'))  # per remote file, 1 MiB each
UA = 'TruthTracks/0.1 bounded geospatial acquisition'
_pool = ThreadPoolExecutor(CONNECTIONS)
_sources, _lock = {}, threading.Lock()


def _identity_url(url):
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, '', ''))


def _request(url, headers=None, method='GET', timeout=60):
    req = urllib.request.Request(url, method=method, headers={'User-Agent': UA, 'Accept-Encoding': 'identity', **(headers or {})})
    for attempt in range(5):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
            time.sleep(min(30, 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
            time.sleep(min(30, 2 ** attempt))


class RemoteSource:
    """One remote file: size / validator from a HEAD request, blocks on disk, concurrent block fetches."""

    @classmethod
    def get(cls, url):
        key = _identity_url(url)
        with _lock:
            src = _sources.get(key)
            if src is None:
                src = _sources[key] = cls(url)
            else:
                src.url = url  # newest signed URL
            return src

    def __init__(self, url):
        self.url = url
        with _request(url, method='HEAD', timeout=30) as r:
            self.size = int(r.headers['Content-Length'])
            self.validator = r.headers.get('ETag') or r.headers.get('Last-Modified') or ''
        ident = hashlib.sha256(('%s\n%d\n%s' % (_identity_url(url), self.size, self.validator)).encode()).hexdigest()
        self.dir = ROOT_DIR / ident[:2] / ident
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = self.dir / 'source.json'
        if not meta.exists():
            meta.write_text(json.dumps({'url': _identity_url(url), 'size': self.size, 'validator': self.validator}), encoding='utf-8')
        self.inflight, self.mem, self.cv = {}, collections.OrderedDict(), threading.Condition()
        self.downloaded = 0

    def _path(self, b):
        return self.dir / ('%08d.bin' % b)

    def _fetch(self, b):
        start = b * BLOCK; end = min(self.size, start + BLOCK) - 1
        with _request(self.url, headers={'Range': 'bytes=%d-%d' % (start, end)}) as r:
            if r.status != 206:
                raise ValueError('Range request not honoured for %s' % _identity_url(self.url))
            data = r.read()
        if len(data) != end - start + 1:
            raise ValueError('Truncated range from %s' % _identity_url(self.url))
        tmp = self._path(b).with_suffix('.%d.tmp' % threading.get_ident()); tmp.write_bytes(data); os.replace(tmp, self._path(b))
        self.downloaded += len(data)
        return data

    def _schedule(self, b):
        with self.cv:
            if b in self.mem or b in self.inflight or b * BLOCK >= self.size:
                return
            if self._path(b).exists():
                return
            try:
                fut = _pool.submit(self._fetch, b)
            except RuntimeError:  # interpreter shutdown: no more read-ahead (block() fetches what is actually read)
                return
            self.inflight[b] = fut

            def done(f, b=b):
                with self.cv:
                    self.inflight.pop(b, None)
                    if not f.cancelled() and not f.exception():
                        self._keep(b, f.result())
                    self.cv.notify_all()
            fut.add_done_callback(done)

    def _keep(self, b, data):
        """In-memory LRU of block bytes (fetched or read from disk): a GDAL window issues many small reads per block, and
        re-reading the 1 MiB block file for each of them cost gigabytes of disk reads per raster."""
        self.mem[b] = data; self.mem.move_to_end(b)
        while len(self.mem) > MEM_BLOCKS:
            self.mem.popitem(last=False)

    def block(self, b):
        with self.cv:
            data = self.mem.get(b)
            if data is not None:
                self.mem.move_to_end(b)
                return data
            fut = self.inflight.get(b)
        if fut is not None:
            from concurrent.futures import thread as _thread, TimeoutError as _Timeout, CancelledError as _Cancelled
            while True:  # a read-ahead queued when the pool shut down (interpreter exit) never runs: fetch it here
                try:
                    return fut.result(timeout=1)
                except _Timeout:
                    if _thread._shutdown and not fut.running() and fut.cancel():
                        break
                except _Cancelled:
                    break
        p = self._path(b)
        if p.exists():
            data = p.read_bytes()
            if len(data) == min(BLOCK, self.size - b * BLOCK):
                with self.cv:
                    self._keep(b, data)
                return data
        data = self._fetch(b)
        with self.cv:
            self._keep(b, data)
        return data

    def prefetch(self, start, end):
        for b in range(start // BLOCK, (max(start, end - 1)) // BLOCK + 1):
            self._schedule(b)

    def read_range(self, start, end):
        """bytes [start, end] inclusive."""
        sparse = getattr(self, 'sparse', None)
        if sparse is not None and sparse.covers(start, end + 1):
            return sparse.read(start, end + 1)
        return self.read_blocks(start, end)

    def read_blocks(self, start, end):
        """bytes [start, end] inclusive from the 1 MiB blocks (no sparse view)."""
        out = bytearray(); b0, b1 = start // BLOCK, end // BLOCK
        for b in range(b0, b1 + 1):
            self._schedule(b)
        for b in range(b0, b1 + 1):
            data = self.block(b); lo = start - b * BLOCK if b == b0 else 0; hi = end - b * BLOCK + 1 if b == b1 else len(data)
            out += data[lo:hi]
        return bytes(out)


class RemoteFile(io.RawIOBase):
    def __init__(self, src):
        super().__init__(); self.src = src; self.pos = 0; self.last_block = -2; self.streak = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.src.size + offset
        return self.pos

    def read(self, size=-1):
        if self.pos >= self.src.size:
            return b''
        end = self.src.size if size is None or size < 0 else min(self.src.size, self.pos + size)
        if end <= self.pos:
            return b''
        b = self.pos // BLOCK
        sparse = getattr(self.src, 'sparse', None)
        if sparse is not None and sparse.covers(self.pos, end):
            data = sparse.read(self.pos, end); self.pos = end
            return data
        # Read-ahead only for a stream: it starts when a read moves on into the next block and doubles with each further
        # step (2, 4, ... READ_AHEAD blocks). Repeated reads inside one block (a COG header, then one small window's
        # tiles) used to queue READ_AHEAD MiB per opened asset - mostly never read. The bytes returned are the same.
        last = (end - 1) // BLOCK
        if b == self.last_block + 1 or (b == self.last_block and last > b):
            self.streak += 1
            self.src.prefetch((last + 1) * BLOCK, (last + 1 + min(READ_AHEAD, 1 << self.streak)) * BLOCK)
        elif b != self.last_block:
            self.streak = 0
        self.last_block = last
        data = self.src.read_range(self.pos, end - 1); self.pos = end
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)


SPARSE_CONNECTIONS = int(os.environ.get('TT_SPARSE_CONNECTIONS', '32'))
SPARSE_GROUP = 32  # rows per sparse fetch task (one keep-alive connection, one cache file)
_sparse_pool = ThreadPoolExecutor(SPARSE_CONNECTIONS)
_conns = threading.local()


def _keepalive_range(url, start, end):
    """bytes [start, end) over this thread's persistent HTTPS connection to the URL's host (S3 keeps it alive)."""
    import http.client
    p = urllib.parse.urlsplit(url)
    for attempt in range(5):
        conn = getattr(_conns, p.netloc, None)
        if conn is None:
            conn = http.client.HTTPSConnection(p.netloc, timeout=60); setattr(_conns, p.netloc, conn)
        try:
            conn.request('GET', p.path + ('?' + p.query if p.query else ''), headers={'User-Agent': UA, 'Accept-Encoding': 'identity',
                                                                                    'Range': 'bytes=%d-%d' % (start, end - 1)})
            r = conn.getresponse(); data = r.read()
            if r.status != 206 or len(data) != end - start:
                raise ValueError('Range request not honoured (%s, %d of %d bytes)' % (r.status, len(data), end - start))
            return data
        except (OSError, http.client.HTTPException, ValueError):
            conn.close(); setattr(_conns, p.netloc, None)
            if attempt == 4:
                raise
            time.sleep(min(30, 2 ** attempt))


def _tiff_layout(src):
    """Strip layout of an uncompressed, chunky, 8-bit striped (Big)TIFF - first IFD only - or None for anything else."""
    import struct
    head = src.read_range(0, 15)
    bo = {b'II': '<', b'MM': '>'}.get(head[:2])
    if bo is None:
        return None
    magic = struct.unpack(bo + 'H', head[2:4])[0]
    big = magic == 43
    if magic not in (42, 43):
        return None
    ifd = struct.unpack(bo + 'Q', head[8:16])[0] if big else struct.unpack(bo + 'I', head[4:8])[0]
    n_fmt, ent, n_size = (bo + 'Q', 20, 8) if big else (bo + 'H', 12, 2)
    count = struct.unpack(n_fmt, src.read_range(ifd, ifd + n_size - 1))[0]
    raw = src.read_range(ifd + n_size, ifd + n_size + count * ent - 1)
    sizes = {1: 1, 3: 2, 4: 4, 16: 8}
    codes = {1: 'B', 3: 'H', 4: 'I', 16: 'Q'}
    tags = {}
    for i in range(count):
        e = raw[i * ent:(i + 1) * ent]
        tag, typ = struct.unpack(bo + 'HH', e[:4])
        n = struct.unpack(bo + ('Q' if big else 'I'), e[4:12] if big else e[4:8])[0]
        if typ not in sizes:
            continue
        nbytes = n * sizes[typ]; field = e[12:20] if big else e[8:12]
        data = field[:nbytes] if nbytes <= len(field) else src.read_range(struct.unpack(bo + ('Q' if big else 'I'), field)[0],
                                                                          struct.unpack(bo + ('Q' if big else 'I'), field)[0] + nbytes - 1)
        tags[tag] = list(struct.unpack(bo + codes[typ] * n, data))
    get = lambda t, d=None: tags.get(t, [d])
    width, height = get(256)[0], get(257)[0]
    spp, comp, planar = get(277, 1)[0], get(259, 1)[0], get(284, 1)[0]
    if comp != 1 or planar != 1 or set(get(258, 8)) != {8} or 322 in tags or 273 not in tags or not width or not height:
        return None
    rps = get(278, height)[0]
    offsets, counts = tags[273], tags.get(279)
    row_bytes = width * spp
    if counts is None or len(offsets) != -(-height // rps) or any(c < min(rps, height - i * rps) * row_bytes for i, c in enumerate(counts)):
        return None
    return dict(width=width, height=height, spp=spp, rows_per_strip=rps, offsets=offsets, row_bytes=row_bytes)


class SparseStrips:
    """Only the needed columns of the needed rows of an uncompressed striped TIFF (DRAPP: one-row strips spanning a whole
    805 m tile, so a window over part of a tile still read every byte of its rows). Reads of the pixel data return the
    real bytes inside the interest and zeros outside it; the caller guarantees GDAL never samples outside (the interest
    is the warp's source window plus a wide margin). Header / directory bytes and blocks already on disk are real."""

    def __init__(self, src, layout, cols, rows):
        self.src, self.lay = src, layout
        spp, rb = layout['spp'], layout['row_bytes']
        self.c0, self.c1 = max(0, cols[0]) * spp, min(layout['width'], cols[1]) * spp
        self.r0, self.r1 = max(0, rows[0]), min(layout['height'], rows[1])
        rps, offs = layout['rows_per_strip'], layout['offsets']
        self.row_off = lambda r: offs[r // rps] + (r % rps) * rb
        self.lo = min(offs); self.hi = max(offs) + rps * rb
        self.groups = {}
        for g in range(self.r0 // SPARSE_GROUP, (self.r1 - 1) // SPARSE_GROUP + 1):
            try:
                self.groups[g] = _sparse_pool.submit(self._group, g)
            except RuntimeError:  # interpreter shutdown: fetch in this thread instead
                from concurrent.futures import Future
                f = self.groups[g] = Future(); f.set_result(self._group(g))

    def _path(self, g):
        rows = (max(self.r0, g * SPARSE_GROUP), min(self.r1, (g + 1) * SPARSE_GROUP))
        return self.src.dir / ('sparse_c%d-%d_r%d-%d.bin' % (self.c0, self.c1, rows[0], rows[1]))

    def _group(self, g):
        rows = range(max(self.r0, g * SPARSE_GROUP), min(self.r1, (g + 1) * SPARSE_GROUP)); n = self.c1 - self.c0
        p = self._path(g)
        if p.exists() and p.stat().st_size == n * len(rows):
            data = p.read_bytes()
        else:
            parts = []
            for r in rows:
                a = self.row_off(r) + self.c0; b = self.row_off(r) + self.c1
                full = [self.src._path(k) for k in range(a // BLOCK, (b - 1) // BLOCK + 1)]
                if all(f.exists() for f in full):  # an earlier full read has these bytes
                    parts.append(self.src.read_blocks(a, b - 1))
                else:
                    parts.append(_keepalive_range(self.src.url, a, b)); self.src.downloaded += b - a
            data = b''.join(parts)
            tmp = p.with_suffix('.%d.tmp' % threading.get_ident()); tmp.write_bytes(data); os.replace(tmp, p)
        return {r: data[i * n:(i + 1) * n] for i, r in enumerate(rows)}

    def _rows(self, g):
        from concurrent.futures import thread as _thread, TimeoutError as _Timeout, CancelledError as _Cancelled
        fut = self.groups[g]
        while True:  # queued when the pool shut down (interpreter exit): never runs, so fetch it in this thread
            try:
                return fut.result(timeout=1)
            except _Timeout:
                if _thread._shutdown and not fut.running() and fut.cancel():
                    break
            except _Cancelled:
                break
        from concurrent.futures import Future
        f = self.groups[g] = Future(); f.set_result(self._group(g))
        return f.result()

    def covers(self, start, end):
        return start >= self.lo and end <= self.hi

    def read(self, start, end):
        """bytes [start, end) inside the pixel data."""
        import bisect
        out = bytearray(end - start)
        offs, rps, rb = self.lay['offsets'], self.lay['rows_per_strip'], self.lay['row_bytes']
        order = getattr(self, '_order', None)
        if order is None:
            order = self._order = sorted(range(len(offs)), key=lambda i: offs[i]); self._sorted = [offs[i] for i in order]
        k = max(0, bisect.bisect_right(self._sorted, start) - 1)
        while k < len(order) and self._sorted[k] < end:
            s = order[k]
            for r in range(s * rps, min(self.lay['height'], (s + 1) * rps)):
                if not self.r0 <= r < self.r1:
                    continue
                a = self.row_off(r) + self.c0; b = self.row_off(r) + self.c1
                lo, hi = max(a, start), min(b, end)
                if lo < hi:
                    row = self._rows(r // SPARSE_GROUP)[r]
                    out[lo - start:hi - start] = row[lo - a:hi - a]
            k += 1
        return bytes(out)


def sparse_interest(url, cols, rows):
    """Context: while active, pixel reads of this uncompressed striped TIFF fetch only columns [cols) of rows [rows)
    (source pixel coordinates; the caller's reads must not sample outside). No-op for other layouts."""
    import contextlib

    @contextlib.contextmanager
    def ctx():
        src = RemoteSource.get(url)
        layout = _tiff_layout(src)
        if layout is None or os.environ.get('TT_SPARSE_OFF') == '1':
            yield None; return
        sparse = SparseStrips(src, layout, cols, rows)
        with src.cv:
            src.sparse = sparse
        try:
            yield sparse
        finally:
            with src.cv:
                src.sparse = None
    return ctx()


def opener(path, mode='rb'):
    if mode not in ('r', 'rb') or not str(path).startswith('https://'):
        raise FileNotFoundError(path)
    return RemoteFile(RemoteSource.get(path))


def eligible(url):
    return isinstance(url, str) and url.startswith('https://') and os.environ.get('TT_RANGE_CACHE_OFF') != '1'
