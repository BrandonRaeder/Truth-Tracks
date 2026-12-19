"""MIT. Performance patches applied by tools/perf_shim_v1.py. Every patch computes exactly what it replaces (same
formulas, same float64 arithmetic, same reduction order) - checked by tools/perf_equivalence_v1.py on real scenes.

patch_libraries(): library modules imported by many tools.
patch_tool(name, ns): functions defined in the tool being run (its module namespace before its main block runs).
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import os
from pathlib import Path

import numpy as np

from par_v1 import pmap

_done = []


def patch_libraries():
    if _done:
        return
    _done.append(True)
    _patch_inland_water_triangle_heights()
    _patch_rasterio_remote_reads()
    _patch_bounded_cog()
    _patch_gaussian_filter()
    _patch_map_coordinates()
    _patch_uniform_filter()
    _patch_binary_morphology()
    _patch_json_decoder()
    _patch_overpass_race()
    _patch_cache_overpass_race()
    _patch_sas_sign_retry()
    _patch_replace_retry()
    _cancel_read_ahead_at_exit()


def _cancel_read_ahead_at_exit():
    """At interpreter exit the thread pools' workers drain every queued item before stopping: a finished step waited for
    all its never-used read-ahead (Sentinel prefetch_asset warps, range-cache blocks) and ran GDAL reads during shutdown.
    Queued (not running) read-ahead is cancelled first; running items finish, and a read that still needs a block
    fetches it in its own thread (tools/range_cache_v1.py). Only read-ahead pools: results the tool used are complete."""
    import threading
    import concurrent.futures.thread  # noqa: F401  (its own exit hook registered first, so this one runs before it)

    def cancel():
        import sys
        for mod, names in (('global_rasters', ('_PREFETCH_POOL',)), ('range_cache_v1', ('_pool', '_sparse_pool'))):
            m = sys.modules.get(mod)
            for n in names:
                pool = getattr(m, n, None) if m is not None else None
                if pool is not None:
                    try:
                        pool.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
    try:
        threading._register_atexit(cancel)
    except Exception:
        pass


def _patch_replace_retry():
    """os.replace / Path.replace onto a file another process has open for a moment (virus scanner or indexer reading a
    freshly written 50 MB scene) fails on Windows with PermissionError (WinError 5 / 32). A failed atomic publish made a
    location build retry with a smaller distant ring. Retry for up to ~8 s; the same replace, so the same result."""
    if os.name != 'nt' or getattr(os.replace, '_tt_retry', False):
        return
    import time as _time
    original = os.replace

    def replace(src, dst, *a, **k):
        for attempt in range(16):
            try:
                return original(src, dst, *a, **k)
            except PermissionError:
                if attempt == 15:
                    raise
                _time.sleep(.5)
    replace._tt_retry = True
    os.replace = replace
    path_replace = Path.replace

    def p_replace(self, target):
        replace(self, target)
        return type(self)(target)
    if getattr(path_replace, '_tt_retry', False) is False:
        p_replace._tt_retry = True
        Path.replace = p_replace


OVERPASS_SLOT_HOSTS = ('https://overpass-api.de/',)
OVERPASS_SLOTS = 2   # overpass-api.de serves ~2 concurrent queries per IP; more are refused with 429 / queued into timeouts
SLOT_DIR = Path(os.environ.get('TT_OVERPASS_SLOT_DIR', str(WORK_ROOT / 'cache/overpass_slots')))


class _SlotResponse:
    """An urlopen response that frees its Overpass slot when closed (callers use `with urlopen(...) as r`)."""

    def __init__(self, response, release):
        self._r, self._release = response, release

    def __getattr__(self, name):
        return getattr(self._r, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __iter__(self):
        return iter(self._r)

    def close(self):
        try:
            self._r.close()
        finally:
            self._release()

    def __del__(self):
        try:
            self._release()
        except Exception:
            pass


def _overpass_slot_open(original, url, *a, **k):
    """urlopen to overpass-api.de holding one of OVERPASS_SLOTS machine-wide slots (OS file locks, freed if a process
    dies) for the request and its response, so the build's parallel steps / warm-ups queue for the server's per-IP slots
    instead of being refused (429) and retrying. Same request, same response."""
    import msvcrt
    import time as _time
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(OVERPASS_SLOTS):
            fh = open(SLOT_DIR / ('slot%d.lock' % i), 'a+b')
            try:
                fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                fh.close(); continue
            done = []

            def release(fh=fh, done=done):
                if not done:
                    done.append(1)
                    try:
                        fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    finally:
                        fh.close()
            try:
                return _SlotResponse(original(url, *a, **k), release)
            except BaseException:
                release(); raise
        _time.sleep(.25)


OVERPASS_ALL_HOSTS = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')
LOCAL_OSM = 'http://127.0.0.1:8742'
LOCAL_INDEX = Path(str(WORK_ROOT / 'cache/osm_local'))


class _LocalResponse:
    """What urlopen returns for an Overpass query answered by tools/osm_local_server_v1.py."""

    def __init__(self, url, payload, headers):
        import io
        self._b = io.BytesIO(payload); self.url = url; self.status = 200; self.headers = headers

    def read(self, n=-1):
        return self._b.read() if n is None or n < 0 else self._b.read(n)

    def getcode(self):
        return 200

    def geturl(self):
        return self.url

    def info(self):
        return self.headers

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self._b)


_LOCAL_STATE = {'down_until': 0.0}


def _local_overpass(url, target):
    """The query answered from a locally indexed Geofabrik extract (same data model and output as Overpass) when an
    index exists and the local evaluator covers it; None -> ask Overpass as before. TT_LOCAL_OSM=0 disables."""
    import time as _time
    import urllib.parse
    import urllib.request as ur
    if os.environ.get('TT_LOCAL_OSM', '1') == '0' or not any(LOCAL_INDEX.glob('*/meta.json')) or _time.time() < _LOCAL_STATE['down_until']:
        return None
    data = getattr(url, 'data', None)
    if data:
        q = urllib.parse.parse_qs(data.decode('utf-8') if isinstance(data, bytes) else data).get('data', [''])[0]
    else:
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(target).query).get('data', [''])[0]
    if not q:
        return None
    opener = ur.build_opener(ur.ProxyHandler({}))  # localhost: never through a proxy, and not through this wrapper

    def ask():
        req = ur.Request(LOCAL_OSM + '/interpreter', data=q.encode('utf-8'), method='POST')
        try:
            with opener.open(req, timeout=600) as r:
                return _LocalResponse(target, r.read(), dict(r.headers.items(), **{'Content-Type': 'application/osm3s+json' if q.lstrip().startswith('[out:json') else 'application/osm3s+xml'}))
        except ur.HTTPError as error:
            if error.code == 404:
                return False
            raise
    try:
        return ask() or None
    except (ur.URLError, ConnectionError, TimeoutError, OSError):
        pass
    # not running: start it (one starter machine-wide) and wait while it loads the index
    try:
        import subprocess
        import sys as _sys
        import msvcrt
        LOCAL_INDEX.mkdir(parents=True, exist_ok=True)
        fh = open(LOCAL_INDEX / 'server.lock', 'a+b')
        try:
            fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1); starter = True
        except OSError:
            starter = False
        if starter:
            flags = getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            log = open(LOCAL_INDEX / 'server.log', 'ab')
            subprocess.Popen([_sys.executable, str(Path(__file__).resolve().parent / 'osm_local_server_v1.py')], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
        deadline = _time.time() + 240
        while _time.time() < deadline:
            _time.sleep(1)
            try:
                with opener.open(LOCAL_OSM + '/status', timeout=5) as r:
                    r.read()
                break
            except Exception:
                continue
        if starter:
            fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()
        return ask() or None
    except Exception:
        _LOCAL_STATE['down_until'] = _time.time() + 300  # do not keep trying for every query
        return None


_SAS = {}
SAS_DIR = Path(os.environ.get('TT_SAS_DIR', str(WORK_ROOT / 'cache/pc_sas')))


def _sign_with_token(original, target):
    """Planetary Computer /sas/v1/sign?href=<blob> (one slow call per NAIP item, ~5 s each for a 20-item horizon) answered
    from the container's SAS token (/sas/v1/token/<account>/<container>, the service's documented token endpoint), kept
    in memory and on disk until shortly before it expires: the same blob, the same signed access. None -> the normal call."""
    import io
    import json as _json
    import time as _time
    import urllib.parse
    if os.environ.get('TT_SAS_TOKEN') == '0':
        return None
    try:
        href = urllib.parse.parse_qs(urllib.parse.urlsplit(target).query)['href'][0]
        p = urllib.parse.urlsplit(href)
        account = p.netloc.split('.')[0]; container = p.path.lstrip('/').split('/')[0]
        if not p.netloc.endswith('.blob.core.windows.net') or not container:
            return None
        key = account + '_' + container
        tok = _SAS.get(key)
        f = SAS_DIR / (key + '.json')
        if (tok is None or tok['until'] < _time.time()) and f.is_file():
            tok = _json.loads(f.read_text(encoding='utf-8'))
        if tok is None or tok['until'] < _time.time():
            import datetime as _dt
            with original('https://planetarycomputer.microsoft.com/api/sas/v1/token/%s/%s' % (account, container), timeout=30) as r:
                d = _json.load(r)
            expiry = _dt.datetime.fromisoformat(d['msft:expiry'].replace('Z', '+00:00')).timestamp()
            tok = {'token': d['token'], 'expiry': d['msft:expiry'], 'until': expiry - 600}
            SAS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix('.%d.tmp' % os.getpid()); tmp.write_text(_json.dumps(tok), encoding='utf-8'); os.replace(tmp, f)
        _SAS[key] = tok
        body = _json.dumps({'msft:expiry': tok['expiry'], 'href': urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, tok['token'], ''))}).encode()
        return _LocalResponse(target, body, {'Content-Type': 'application/json'})
    except Exception:
        return None


def _patch_sas_sign_retry():
    """Planetary Computer SAS signing (naip_context and friends call urllib.request.urlopen on .../api/sas/v1/sign once):
    a transient 429 / 5xx / connection error there made the whole NAIP context window fall back to a coarser mosaic.
    Retry that one endpoint (same request, same signed result) with backoff before giving up as before."""
    import urllib.request
    import urllib.error
    if getattr(urllib.request.urlopen, '_tt_sign_retry', False):
        return
    import time as _time
    original = urllib.request.urlopen

    def urlopen(url, *a, **k):
        target = url.full_url if hasattr(url, 'full_url') else str(url)
        if target.startswith(OVERPASS_ALL_HOSTS):
            local = _local_overpass(url, target)
            if local is not None:
                return local
        if target.startswith(OVERPASS_SLOT_HOSTS):
            return _overpass_slot_open(original, url, *a, **k)
        if not target.startswith('https://planetarycomputer.microsoft.com/api/sas/'):
            # any plain GET / HEAD: a gateway error (502 / 503 / 504) or a reset connection is retried in place (the same
            # request and response) instead of failing the step - a USGS 502 restarted a whole location build
            data = url.data if hasattr(url, 'data') else (a[0] if a else k.get('data'))
            if data is not None:
                return original(url, *a, **k)
            for attempt in range(4):
                try:
                    return original(url, *a, **k)
                except urllib.error.HTTPError as error:
                    if error.code not in (502, 503, 504) or attempt == 3:
                        raise
                except ConnectionResetError:
                    if attempt == 3:
                        raise
                _time.sleep(2 * 2 ** attempt)
        if target.startswith('https://planetarycomputer.microsoft.com/api/sas/v1/sign?'):
            signed = _sign_with_token(original, target)
            if signed is not None:
                return signed
        for attempt in range(6):
            try:
                return original(url, *a, **k)
            except urllib.error.HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 5:
                    raise
            _time.sleep(min(20, 1.5 * 2 ** attempt))
    urlopen._tt_sign_retry = True
    urllib.request.urlopen = urlopen


OVERPASS_MIRRORS = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')


def _patch_cache_overpass_race():
    """DownloadCache.fetch of an Overpass interpreter URL (massing parts, coast lines, ...): cached responses as before;
    otherwise the same query goes to every known mirror at once and the first complete response is stored under the
    requested URL (metadata 'served_by' records the mirror). One mirror at capacity no longer stalls the step."""
    import download_cache as dc
    if getattr(dc.DownloadCache.fetch, '_tt_race', False):
        return
    import threading
    import time as _time
    original = dc.DownloadCache.fetch

    def fetch(self, url, max_bytes=32 * 1024**2):
        base = url.split('?', 1)[0]
        if base not in OVERPASS_MIRRORS or '?' not in url:
            return original(self, url, max_bytes)
        cached = self.get(url)
        if cached:
            return cached
        query = url.split('?', 1)[1]
        out, cv = {}, threading.Condition()

        def run(mirror):
            try:
                payload, meta = dc.fetch_bytes(mirror + '?' + query, min(max_bytes, self.budget))
                if b'"remark"' in payload[-4000:] and b'runtime error' in payload[-4000:]:
                    raise ValueError('Overpass runtime error')
                with cv:
                    out.setdefault('ok', (payload, dict(meta, served_by=mirror)))
            except Exception as error:
                with cv:
                    out.setdefault('errors', []).append(error)
            finally:
                with cv:
                    out['done'] = out.get('done', 0) + 1; cv.notify_all()
        for m in OVERPASS_MIRRORS:
            threading.Thread(target=run, args=(m,), daemon=True).start()
        with cv:
            while 'ok' not in out and out.get('done', 0) < len(OVERPASS_MIRRORS):
                cv.wait(1)
        if 'ok' not in out:
            raise out['errors'][0]
        payload, meta = out['ok']
        return self.put(url, payload, dict(meta, fetched_unix_s=_time.time()))
    fetch._tt_race = True
    dc.DownloadCache.fetch = fetch


def _patch_paving_race():
    """urban_paving.acquire_paving asked one Overpass mirror (4 retries of 60 s). Ask the known mirrors at once (a cached
    response in mirror order first, as a serial retry would find it) and keep the first complete answer."""
    import urban_paving as up
    if getattr(up.acquire_paving, '_tt_race', False):
        return
    import threading
    from download_cache import DownloadCache
    original = up.acquire_paving
    mirrors = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')

    def acquire_paving(scene, extent_m, output_dir, cache, endpoint=mirrors[0]):
        if endpoint not in mirrors:
            return original(scene, extent_m, output_dir, cache, endpoint)
        order = [endpoint] + [m for m in mirrors if m != endpoint]

        class Probe(Exception):
            pass

        class Peek:  # reveal the request URL of each mirror (the original builds it) without fetching
            def fetch(self, url, max_bytes=0):
                raise Probe(url)
        urls = {}
        for m in order:
            try:
                original(scene, extent_m, output_dir, Peek(), m)
            except Probe as p:
                urls[m] = p.args[0]
        for m in order:
            if m in urls and cache.get(urls[m]):
                return original(scene, extent_m, output_dir, cache, m)
        result, cv = {}, threading.Condition()

        def run(m):
            c = DownloadCache(cache.root, cache.budget)
            try:
                c.fetch(urls[m], max_bytes=32 * 1024**2); result.setdefault('ok', m)
            except Exception as error:
                result.setdefault('errors', []).append(error)
            finally:
                c.close()
                with cv:
                    result['done'] = result.get('done', 0) + 1; cv.notify_all()
        for m in order:
            if m in urls:
                threading.Thread(target=run, args=(m,), daemon=True).start()
        with cv:
            while 'ok' not in result and result.get('done', 0) < len(urls):
                cv.wait(1)
        return original(scene, extent_m, output_dir, cache, result.get('ok', endpoint))
    acquire_paving._tt_race = True
    REPLACED[original] = acquire_paving
    up.acquire_paving = acquire_paving


def patch_late():
    """Patches for heavier modules, applied only when the tool imported them (perf_shim calls this after the tool's
    module body ran, before its main block)."""
    import sys
    if 'surface_classes' in sys.modules:
        _patch_segment_filter()
    if 'urban_paving' in sys.modules:
        _patch_paving_race()
    if 'industrial_v1' in sys.modules:
        _industrial(sys.modules['industrial_v1'].__dict__)
    if 'prepare_context_features' in sys.modules:
        _patch_context_structures(sys.modules['prepare_context_features'])
    if 'naip_context' in sys.modules:
        _patch_naip_banded(sys.modules['naip_context'])
    if 'imagery_providers' in sys.modules:
        _patch_cog_window_banded(sys.modules['imagery_providers'])
    if 'crown_gamut_v1' in sys.modules:
        _patch_crown_feasibility(sys.modules['crown_gamut_v1'])
    if 'lane_traffic_v1' in sys.modules:
        _patch_asphalt_sampler(sys.modules['lane_traffic_v1'])
    if 'traffic_access_v2' in sys.modules:
        _patch_footprint_ok(sys.modules['traffic_access_v2'])
    if 'imagery_deghost_v1' in sys.modules:
        _shared_gpu_free(sys.modules['imagery_deghost_v1'].__dict__)
    if 'regional_imagery' in sys.modules:
        _patch_regional_index(sys.modules['regional_imagery'])
    if 'context_vegetation' in sys.modules:
        _patch_vegetation_cells(sys.modules['context_vegetation'].__dict__)


COG_READ = ("            rgb = src.read([1, 2, 3], window=win)\n"
            "            valid = (src.read(alpha_band, window=win) > 0) if alpha_band else (src.read_masks(1, window=win) > 0)\n")


def _patch_cog_window_banded(ip):
    """imagery_providers._cog_window reads one (possibly ~10k x 10k px) COG window in a single call: GDAL then fetches the
    COG's internal tiles one after another (latency-bound on a provider such as PDOK). The same window is read as row
    bands in threads, each through its own dataset at the same overview level; plain windowed reads of a band are the
    window's own pixels, so rgb / valid are identical."""
    import inspect
    import re
    ns = ip.__dict__
    if ns.get('_tt_banded_cog') or '_cog_window' not in ns:
        return
    try:
        src = inspect.getsource(ns['_cog_window'])
    except (OSError, TypeError):
        return
    if src.count(COG_READ) != 1:
        return

    def banded(url, kw, win, alpha_band):
        import rasterio
        from rasterio.windows import Window
        rows = int(win.height); step = 512
        if rows <= 2 * step:
            with rasterio.Env(**ns['COG_ENV']), rasterio.open(url, **kw) as s:
                return s.read([1, 2, 3], window=win), (s.read(alpha_band, window=win) > 0) if alpha_band else (s.read_masks(1, window=win) > 0)
        starts = list(range(0, rows, step)); n = min(12, len(starts)); per = -(-len(starts) // n)
        groups = [starts[i:i + per] for i in range(0, len(starts), per)]

        def group(g):
            out = []
            with rasterio.Env(**ns['COG_ENV']), rasterio.open(url, **kw) as s:
                for r in g:
                    w = Window(win.col_off, win.row_off + r, win.width, min(rows - r, step))
                    out.append((s.read([1, 2, 3], window=w), (s.read(alpha_band, window=w) > 0) if alpha_band else (s.read_masks(1, window=w) > 0)))
            return out
        parts = [x for p in pmap(group, groups) for x in p]
        return np.concatenate([a for a, _ in parts], axis=1), np.concatenate([b for _, b in parts], axis=0)
    ns['_tt_banded_cog'] = banded
    rewrite_functions(ns, ['_cog_window'], [(re.escape(COG_READ), lambda _: "            rgb, valid = _tt_banded_cog(url, kw, win, alpha_band)\n")])


def _patch_crown_feasibility(cg):
    """crown_gamut_v1.feasibility(paths) - a GRID_N x GRID_N scan of forbidden_share over the species' foliage texels,
    recomputed by every canopy build - is a pure function of the texture files and crown_gamut_v1's own code: kept on
    disk under the sha256 of both (any change -> new key -> recomputed exactly as before)."""
    import functools
    import hashlib
    import pickle
    if getattr(cg.feasibility, '_tt_disk', False):
        return
    inner = getattr(cg.feasibility, '__wrapped__', cg.feasibility)
    folder = Path(os.environ.get('TT_CROWN_CACHE', str(WORK_ROOT / 'cache/crown_gamut')))
    code = hashlib.sha256(Path(cg.__file__).read_bytes()).hexdigest()

    @functools.lru_cache(maxsize=None)
    def feasibility(paths):
        try:
            h = hashlib.sha256(code.encode())
            for p in paths:
                h.update(str(p).encode()); h.update(hashlib.sha256(Path(p).read_bytes()).digest())
            f = folder / (h.hexdigest() + '.pkl')
            if f.is_file():
                return pickle.loads(f.read_bytes())
        except (OSError, TypeError):
            return inner(paths)
        value = inner(paths)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix('.%d.tmp' % os.getpid()); tmp.write_bytes(pickle.dumps(value)); os.replace(tmp, f)
        except OSError:
            pass
        return value
    feasibility._tt_disk = True
    cg.feasibility = feasibility


NAIP_BLOCK = ("                    with WarpedVRT(source,crs='EPSG:4326',transform=from_bounds(*bbox,size,size),width=size,height=size,"
              "resampling=Resampling.bilinear,add_alpha=True) as view:\n"
              "                        crop=view.read([1,2,3],masked=True)\n"
              "                        valid=(view.read(view.count)>0)&~np.any(np.ma.getmaskarray(crop),axis=0)\n")


def _patch_naip_banded(m):
    """naip_context.download warps each NAIP item's window in one read: thousands of small COG range reads one after
    another (latency-bound). Read the same warped window as 256-row bands in threads instead, each through its own
    dataset + WarpedVRT with the same arguments; the bands of a warped view are its full read's pixels (checked for the
    DRAPP mosaic), so crop / valid are identical."""
    ns = m.__dict__
    if ns.get('_tt_naip_read'):
        return
    import inspect
    try:
        src = inspect.getsource(ns['download'])
    except (OSError, TypeError):
        return
    if src.count(NAIP_BLOCK) != 1:
        return

    def read(signed, level, bbox, size):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import from_bounds
        from rasterio.vrt import WarpedVRT
        from rasterio.windows import Window
        rows = list(range(0, size, 256)); n = min(12, len(rows)); per = -(-len(rows) // n)
        groups = [rows[i:i + per] for i in range(0, len(rows), per)]

        def group(g):
            out = []
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='2', GDAL_HTTP_TIMEOUT='60', CPL_VSIL_CURL_CACHE_SIZE=32 * 1024**2), \
                    (rasterio.open(signed, overview_level=level) if level is not None else rasterio.open(signed)) as source, \
                    WarpedVRT(source, crs='EPSG:4326', transform=from_bounds(*bbox, size, size), width=size, height=size,
                              resampling=Resampling.bilinear, add_alpha=True) as view:
                for r in g:
                    w = Window(0, r, size, min(size, r + 256) - r)
                    crop = view.read([1, 2, 3], window=w, masked=True)
                    out.append((crop, (view.read(view.count, window=w) > 0) & ~np.any(np.ma.getmaskarray(crop), axis=0)))
            return out
        parts = [x for p in pmap(group, groups) for x in p]
        return np.ma.concatenate([c for c, _ in parts], axis=1), np.concatenate([v for _, v in parts], axis=0)

    # Item look-ahead: the loop reads its candidate items one after another (sign, open, choose the overview, warp). When
    # it reads the first one, the later candidates overlapping the window are read concurrently with the same signing,
    # the same overview choice (its own code below) and the same banded read; the loop - which alone decides coverage,
    # skipping and compositing - takes a precomputed (crop, valid) when it reaches that item. Unused reads are dropped.
    import math
    import threading
    from concurrent.futures import ThreadPoolExecutor
    state = {'lock': threading.Lock(), 'jobs': {}, 'started': set()}
    original_discover = ns['discover']

    def discover(bbox, cache):
        candidates, info = original_discover(bbox, cache)
        state['candidates'] = (tuple(bbox), candidates)
        return candidates, info

    def overview_level(source, bbox, size):
        metres = min((bbox[2] - bbox[0]) * 111320 * math.cos(math.radians((bbox[1] + bbox[3]) / 2)), (bbox[3] - bbox[1]) * 110574) / size
        factors = source.overviews(1); eligible = [(index, factor) for index, factor in enumerate(factors) if factor * max(source.res) <= metres]
        return eligible[-1][0] if eligible else None

    def ahead(item, bbox, size):
        import json as _json
        import urllib.parse
        import urllib.request
        import rasterio
        url = item['assets']['image']['href']
        sign = 'https://planetarycomputer.microsoft.com/api/sas/v1/sign?' + urllib.parse.urlencode({'href': url})
        with urllib.request.urlopen(sign, timeout=30) as response:
            signed = _json.load(response)['href']
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'), rasterio.open(signed) as source:
            level = overview_level(source, bbox, size)
        return signed, level, read(signed, level, bbox, size)

    def read_ahead(signed, level, bbox, size):
        if os.environ.get('TT_NAIP_AHEAD') == '0':
            return read(signed, level, bbox, size)
        key = (tuple(bbox), size)
        cands = state.get('candidates')
        with state['lock']:
            if cands and cands[0] == tuple(bbox) and key not in state['started']:
                state['started'].add(key)
                pool = ThreadPoolExecutor(4)
                here = [i for i, it in enumerate(cands[1]) if it['assets']['image']['href'].split('?')[0] == signed.split('?')[0]]
                for it in cands[1][(here[0] + 1 if here else 0):]:
                    b = it.get('bbox')
                    if b and b[0] < bbox[2] and bbox[0] < b[2] and b[1] < bbox[3] and bbox[1] < b[3]:
                        state['jobs'][(key, it['assets']['image']['href'].split('?')[0])] = pool.submit(ahead, it, bbox, size)
                pool.shutdown(wait=False)
            job = state['jobs'].pop((key, signed.split('?')[0]), None)
        if job is not None:
            try:
                s2, l2, value = job.result()
                if s2 == signed and l2 == level:
                    return value
            except Exception:
                pass
        return read(signed, level, bbox, size)
    ns['discover'] = discover
    ns['_tt_naip_read'] = read_ahead
    import re
    rewrite_functions(ns, ['download'], [(re.escape(NAIP_BLOCK), lambda _: "                    if True:  # (the warped view's block, read in bands)\n"
                                                             "                        crop,valid=_tt_naip_read(signed,(eligible[-1][0] if eligible else None),bbox,size)\n")])


_CS = {}  # context-structure worker state


GV_LOOP = "    for gx in range(math.floor((center[0]-radius)/spacing),math.ceil((center[0]+radius)/spacing)):\n"
GV_RESULT = "    result={'profile':"
GV_STATE = ('trees', 'climate_counts', 'profile_counts', 'evidence_counts', 'canopy_counts', 'forest_counts', 'wetland_counts',
            'placement_counts', 'polar_omitted', 'open_forms')
_GV = {}


def _gv_sources(fn):
    """generate_vegetation.generate split at its candidate-cell loop: (worker source over a gx column range, main source
    that gathers the columns), or None when the text is not the reviewed one."""
    import inspect
    src = inspect.getsource(fn)
    head_sig = 'def generate(scene,classes,seed=42,spacing=8):\n'
    if not src.startswith(head_sig) or src.count(GV_LOOP) != 1 or src.count(GV_RESULT) != 1:
        return None
    head, rest = src.split(GV_LOOP)
    loop, tail = rest.split(GV_RESULT)
    part = (head.replace(head_sig, 'def _tt_gen_part(scene,classes,seed,spacing,gx0,gx1):\n') + '    for gx in range(gx0,gx1):\n' + loop
            + '    return ' + ','.join(GV_STATE) + '\n')
    main = (head + '    ' + ','.join(GV_STATE) + '=_tt_gen_cells(scene,classes,seed,spacing,math.floor((center[0]-radius)/spacing),'
            'math.ceil((center[0]+radius)/spacing),math.floor((center[1]-radius)/spacing),math.ceil((center[1]+radius)/spacing))\n'
            + GV_RESULT + tail)
    return part, main


def _gv_worker_init(tools, part_src, scene, classes, seed, spacing):
    import sys as _sys
    _sys.path.insert(0, tools)
    patch_libraries()
    import generate_vegetation as gv
    ns = dict(gv.__dict__)
    exec(compile(part_src, gv.__file__, 'exec'), ns)
    _GV.update(part=ns['_tt_gen_part'], args=(scene, classes, seed, spacing))


def _gv_worker_run(gx0, gx1):
    return _GV['part'](*_GV['args'], gx0, gx1)


def _patch_asphalt_sampler(lt):
    """lane_traffic_v1.AsphaltSampler.at (vehicle support height; ~millions of calls for placement checks and the
    simulation) indexed small numpy arrays per candidate triangle (self.v[self.f[i]]). The same arithmetic on each
    triangle's nine coordinates as Python floats (IEEE doubles, same operations in the same order, same triangle
    order): identical heights, several times faster. The result is a float instead of a numpy float64 (same value)."""
    import math
    S = getattr(lt, 'AsphaltSampler', None)
    if S is None or getattr(S.at, '_tt_fast', False):
        return

    def at(self, x, y, zref):
        T = self.__dict__.get('_tt_tri')
        if T is None:
            T = self._tt_tri = [tuple(map(float, r)) for r in self.v[self.f].reshape(-1, 9)]
        best = None
        for i in self.grid.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))), ()):
            a0, a1, a2, b0, b1, b2, c0, c1, c2 = T[i]
            det = (b0 - a0) * (c1 - a1) - (b1 - a1) * (c0 - a0)
            if abs(det) < 1e-12:
                continue
            u = ((x - a0) * (c1 - a1) - (y - a1) * (c0 - a0)) / det
            w = ((b0 - a0) * (y - a1) - (b1 - a1) * (x - a0)) / det
            if u < -1e-8 or w < -1e-8 or u + w > 1 + 1e-8:
                continue
            z = a2 + u * (b2 - a2) + w * (c2 - a2)
            if best is None or abs(z - zref) < abs(best - zref):
                best = z
        return best
    at._tt_fast = True
    S.at = at


def _patch_footprint_ok(ta):
    """traffic_access_v2.footprint_ok walks a path in 0.25 - 1 m steps with six scalar np.interp calls and small numpy
    vector arithmetic per step. The interpolations are done for all steps at once (np.interp element by element: the
    same values) and the corner points with the same double operations in the same order; the corner-height loop, its
    running zref and the early exits are unchanged."""
    import math
    import sys as _sys
    if getattr(ta.footprint_ok, '_tt_fast', False):
        return
    resample = ta._resample

    def footprint_ok(sampler, path, L, W, zref=0., step=1.0):
        P = resample(path, .5)
        S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        hx, hy = L * .32, W * .35
        s = np.arange(0, S[-1] + 1e-9, step)
        if not len(s):
            return True
        X = np.interp(s, S, P[:, 0]); Y = np.interp(s, S, P[:, 1])
        s2 = np.minimum(s + .5, S[-1]); s1 = np.maximum(s - .5, 0)
        X2 = np.interp(s2, S, P[:, 0]); Y2 = np.interp(s2, S, P[:, 1]); X1 = np.interp(s1, S, P[:, 0]); Y1 = np.interp(s1, S, P[:, 1])
        corners = ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy))
        at = sampler.at
        for k in range(len(s)):
            x = X[k]; y = Y[k]
            h = math.atan2(Y2[k] - Y1[k], X2[k] - X1[k]); f0 = math.cos(h); f1 = math.sin(h); n0 = -f1; n1 = f0
            hs = []
            for ox, oy in corners:
                z = at(x + f0 * ox + n0 * oy, y + f1 * ox + n1 * oy, zref)
                if z is None:
                    return False
                hs.append(z)
            zref = sum(hs) / 4
            if abs(hs[0] - hs[1] + hs[2] - hs[3]) / 2 >= .18:
                return False
        return True
    footprint_ok._tt_fast = True
    REPLACED[ta.footprint_ok] = footprint_ok
    ta.footprint_ok = footprint_ok
    for name in ('parking_v2',):
        m = _sys.modules.get(name)
        if m is not None and getattr(m, 'footprint_ok', None) is not None:
            m.footprint_ok = footprint_ok


def _patch_vegetation_cells(ns):
    """generate_vegetation.generate visits every candidate cell of a UTM lattice in one Python loop (sha256-seeded RNG,
    scalar pyproj transform, land-cover / climate / canopy / forest / wetland lookups per cell): ~270k cells for a 2 km
    context, minutes on one core. A cell's decisions depend only on that cell (its own RNG; read-only samplers), so
    column ranges run in worker processes, each with the same prelude and the loop body unchanged; trees are joined in
    column order and the counters merged in that order (first-seen key order preserved), so the result is the one the
    serial loop builds. An error is raised from the first range that had one (the serial loop's first error)."""
    fn = ns.get('generate')
    if fn is None or getattr(fn, '_tt_cells', False) or os.environ.get('TT_VEG_CELLS', '1') == '0':
        return
    srcs = _gv_sources(fn)
    if srcs is None:
        return
    part_src, main_src = srcs
    g = fn.__globals__
    local = {}
    exec(compile(part_src, fn.__code__.co_filename, 'exec'), g, local)
    serial_part = local['_tt_gen_part']

    def cells(scene, classes, seed, spacing, gx0, gx1, gy0, gy1):
        n = (gx1 - gx0) * (gy1 - gy0)
        workers = min(int(os.environ.get('TT_VEG_WORKERS', '12')), max(1, (gx1 - gx0) // 8))
        if n < 60000 or workers < 2:
            return serial_part(scene, classes, seed, spacing, gx0, gx1)
        from collections import Counter
        from concurrent.futures import ProcessPoolExecutor
        classes.load()
        step = max(1, -(-(gx1 - gx0) // (workers * 4)))
        ranges = [(a, min(gx1, a + step)) for a in range(gx0, gx1, step)]
        with ProcessPoolExecutor(workers, initializer=_gv_worker_init,
                                 initargs=(str(Path(__file__).resolve().parent), part_src, scene, classes, seed, spacing)) as pool:
            futs = [pool.submit(_gv_worker_run, a, b) for a, b in ranges]
            parts = [f.result() for f in futs]
        trees = []; counters = [Counter() for _ in range(7)]; polar = opens = 0
        for part in parts:
            trees += part[0]
            for total, c in zip(counters, part[1:8]):
                for k, v in c.items():
                    total[k] += v
            polar += part[8]; opens += part[9]
        return (trees, *counters, polar, opens)
    g['_tt_gen_cells'] = cells
    local = {}
    exec(compile(main_src, fn.__code__.co_filename, 'exec'), g, local)
    new = local['generate']
    new._tt_cells = True
    ns['generate'] = new


def _cs_worker_init(tools, scene_path, diversity, seed):
    import sys as _sys
    _sys.path.insert(0, tools)
    patch_libraries()
    import json as _json
    from context_features import SurfaceSampler, structure
    if os.environ.get('TT_FOUNDATION_FIT_ACTIVE') == '1':
        # tools/prepare_context_features_v2.py fits surrounding buildings by their corners on the fine collar; the workers
        # must build with the same sampler as the wrapper (the plain one multiplied wall vertices and shrank the ring)
        from prepare_context_features_v2 import FoundationSampler as SurfaceSampler
    scene = _json.loads(Path(scene_path).read_bytes())
    prior = None
    if diversity:
        from building_height_priors import Prior
        prior = Prior(scene, seed)
    _CS.update(sampler=SurfaceSampler(scene), prior=prior, structure=structure)


def _cs_worker_run(jobs):
    import pickle
    import shapely
    out = []
    for record, wkb in jobs:
        try:
            out.append((True, _CS['structure'](record, shapely.from_wkb(wkb), _CS['sampler'], building_prior=_CS['prior'])))
        except Exception as error:  # re-raised in the parent at the same call
            try:
                pickle.dumps(error)
            except Exception:
                error = RuntimeError('context structure worker: unpicklable %s: %s' % (type(error).__name__, error))
            out.append((False, error))
    return out


def _owl_ahead(scene_file):
    """The feature collar image now exists and is the one de-ghosting will read: start its OWLv2 pass (~2 min of GPU)
    detached, under a lock the de-ghosting step waits on (tools/deghost_prefetch_v1.py --only features_collar)."""
    try:
        import shutil
        import subprocess
        import sys as _sys
        import tempfile
        fd, copy = tempfile.mkstemp(prefix='tt_owl_ahead_', suffix='.json'); os.close(fd)
        shutil.copyfile(scene_file, copy)  # a private copy: the step replaces its own file right after this
        flags = getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        subprocess.Popen([_sys.executable, str(Path(__file__).resolve().parent / 'deghost_prefetch_v1.py'), copy, '--only', 'features_collar', '--delete-scene'],
                         cwd=str(Path(__file__).resolve().parents[1]), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=flags)
    except Exception:
        pass


def _patch_context_structures(pcf):
    """prepare_context_features.prepare builds every surrounding building with context_features.structure, one after
    another, and builds them all again when the 2 M vertex budget steps the radius down. structure() is a pure function
    of (record, footprint part, the scene's surface sampler, the seeded height prior): as soon as buildings() returns the
    records, worker processes (each with its own sampler / prior from the same scene file) compute it for every candidate
    part, and the loop takes each result (a fresh copy; a raised error re-raised) in its own order - same structures,
    same omissions. Results are kept for the retry at the smaller radius. TT_CONTEXT_WORKERS=0: original."""
    if getattr(pcf.prepare, '_tt_parallel', False):
        return
    import copy
    workers = int(os.environ.get('TT_CONTEXT_WORKERS', min(12, os.cpu_count() or 1)))
    if workers < 2:
        return
    original_prepare, original_buildings, original_structure = pcf.prepare, pcf.buildings, pcf.structure
    state = {'pool': None, 'futures': {}, 'args': None}

    def candidates(records):
        import shapely
        from shapely.geometry import Polygon
        for record in records:
            for polygon in shapely.get_parts(record['geometry']):
                if isinstance(polygon, Polygon) and polygon.area >= 2 and len(polygon.exterior.coords) <= 1500:
                    yield record, polygon

    def buildings(raw, lat, lon):
        records, omitted = original_buildings(raw, lat, lon)
        if state['args'] is not None:
            from concurrent.futures import ProcessPoolExecutor
            if state['pool'] is None:
                state['pool'] = ProcessPoolExecutor(workers, initializer=_cs_worker_init,
                                                    initargs=(str(Path(__file__).resolve().parent), *state['args']))
            todo = [(r, p) for r, p in candidates(records) if (r['id'], p.wkb) not in state['futures']]
            size = max(1, -(-len(todo) // (workers * 6)))
            for i in range(0, len(todo), size):
                chunk = todo[i:i + size]
                fut = state['pool'].submit(_cs_worker_run, [({k: v for k, v in r.items() if k != 'geometry'}, p.wkb) for r, p in chunk])
                for j, (r, p) in enumerate(chunk):
                    state['futures'][(r['id'], p.wkb)] = (fut, j)
        return records, omitted

    def structure(record, polygon, sampler, building_prior=None):
        hit = state['futures'].get((record['id'], polygon.wkb))
        if hit is None or state['args'] is None:
            return original_structure(record, polygon, sampler, building_prior=building_prior)
        ok, value = hit[0].result()[hit[1]]
        if not ok:
            raise value
        return copy.deepcopy(value)

    def prepare(scene_path, output, radius=2000, spacing=12, cache_gib=2, fetch_only=False, building_diversity=False, building_seed=42):
        args = (str(Path(scene_path).resolve()), bool(building_diversity), building_seed)
        if args != state.get('last'):  # results belong to one scene / prior
            if state['pool'] is not None:
                state['pool'].shutdown(wait=False, cancel_futures=True)
            state.update(pool=None, futures={}, last=args)
        state['args'] = args
        try:
            result = original_prepare(scene_path, output, radius, spacing, cache_gib, fetch_only, building_diversity, building_seed)
        finally:
            state['args'] = None
        # also from the speculative run: its collar image is the real step's whenever the provider answered the same way
        # (else the content-keyed OWL result is just unused); the lock / cache keep the two from duplicating the work
        if not fetch_only and os.environ.get('TT_OWL_AHEAD', '1') != '0':
            _owl_ahead(output)
        return result
    pcf.buildings, pcf.structure = buildings, structure
    # SurfaceSampler (render_terrain + context land mesh STRtree; only set in __init__) was built twice per prepare: for
    # the structures and again in context_vegetation.prepare_trees. Same scene objects -> the same sampler.
    import context_features as cf
    import context_vegetation as cv
    Sampler, memo = cf.SurfaceSampler, {}
    inputs = ('terrain', 'surroundings', 'coast', 'inland_water', 'terrain_grading', 'terrain_bathymetry', 'inland_bathymetry')

    def surface_sampler(scene):
        key = (id(scene),) + tuple(id(scene.get(k)) for k in inputs)
        hit = memo.get(key)
        if hit is None or hit[0] is not scene:
            memo.clear(); hit = memo[key] = (scene, Sampler(scene))
        return hit[1]
    pcf.SurfaceSampler = cv.SurfaceSampler = surface_sampler
    prepare._tt_parallel = True
    pcf.prepare = prepare
    import atexit

    def close():
        if state['pool'] is not None:
            state['pool'].shutdown(wait=False, cancel_futures=True)
    atexit.register(close)


def _patch_segment_filter():
    """surface_classes.segment_filter (recursive edge-aware smoothing): the same float32 recurrences, element by element
    in the same order, compiled with numba and run in parallel over the independent rows / columns, in place instead of
    through transposed copies (no fastmath, so no fused multiply-adds: bit-identical; checked against the original)."""
    try:
        import surface_classes as sc
        from perf_kernels_v1 import segment_hpass as hpass, segment_vpass as vpass
    except ImportError:
        return
    if getattr(sc.segment_filter, '_tt_numba', False):
        return
    import math

    def segment_filter(x, seg, sigma_px, iterations=3):
        x = np.array(x, dtype=np.float32, copy=True)
        if x.ndim == 2:
            x = x[..., None]
        if sigma_px <= 0:
            return x
        x = np.ascontiguousarray(x)
        bh = (seg[:, 1:] == seg[:, :-1]); bv = (seg[1:, :] == seg[:-1, :])
        n = iterations
        for i in range(n):
            s = sigma_px * math.sqrt(3) * 2 ** (n - i - 1) / math.sqrt(4 ** n - 1)
            a = math.exp(-math.sqrt(2) / max(s, 1e-3))
            hpass(x, np.ascontiguousarray((a * bh).astype(np.float32)))
            vpass(x, np.ascontiguousarray((a * bv).astype(np.float32)))
        return x
    segment_filter._tt_numba = True
    REPLACED[sc.segment_filter] = segment_filter
    sc.segment_filter = segment_filter


def _patch_overpass_race():
    """tools/osm_tiled_overpass_v1.overpass_elements tried the Overpass mirrors one after the other (200 s socket
    timeout each; a loaded mirror stalled builds for minutes). Now: a cached response is used in mirror order as before;
    otherwise both mirrors are asked at once and the first complete response wins (both serve the same OSM data)."""
    try:
        import osm_tiled_overpass_v1 as ot
    except ImportError:
        return
    if getattr(ot.overpass_elements, '_tt_race', False):
        return
    import json as _json
    import threading
    import time as _time
    import urllib.parse
    from download_cache import DownloadCache

    def overpass_elements(bbox, cache, log, depth, state):
        errors = []
        if _time.time() > state['deadline']:
            return None, ['Overpass time budget exhausted']
        urls = [e + '?' + urllib.parse.urlencode({'data': ot.query(bbox)}) for e in ot.ENDPOINTS]

        def accept(endpoint, path, meta):
            raw = _json.loads(path.read_bytes())
            if raw.get('remark') or not isinstance(raw.get('elements'), list):
                raise ValueError('Incomplete Overpass response: ' + str(raw.get('remark'))[:160])
            log.append({'bbox': bbox, 'depth': depth, 'endpoint': endpoint, 'sha256': meta['sha256'], 'bytes': meta['bytes'],
                        'elements': len(raw['elements'])})
            return raw['elements'], errors
        for endpoint, url in zip(ot.ENDPOINTS, urls):  # already cached: same choice as the serial loop
            hit = cache.get(url)
            if hit:
                try:
                    return accept(endpoint, *hit)
                except Exception as error:
                    errors.append(endpoint + ': ' + (type(error).__name__ + ': ' + str(error))[:200])
        done, cv, results = [], threading.Condition(), {}

        def fetch(endpoint, url):
            c = DownloadCache(cache.root, cache.budget)  # sqlite handles are per thread
            try:
                path, meta = ot.http_get(c, url, 48 * 1024**2, dict(state, last=0.0))
                raw = _json.loads(path.read_bytes())
                ok = not raw.get('remark') and isinstance(raw.get('elements'), list)
                results[endpoint] = None if ok else 'Incomplete Overpass response: ' + str(raw.get('remark'))[:160]
            except Exception as error:
                results[endpoint] = type(error).__name__ + ': ' + str(error)[:200]
            finally:
                c.close()
                with cv:
                    done.append(endpoint); cv.notify_all()
        for endpoint, url in zip(ot.ENDPOINTS, urls):
            threading.Thread(target=fetch, args=(endpoint, url), daemon=True).start()
        with cv:
            while True:
                good = [e for e in done if results.get(e) is None]
                if good or len(done) == len(urls) or _time.time() > state['deadline']:
                    break
                cv.wait(1)
        for e in good if good else []:
            hit = cache.get(urls[ot.ENDPOINTS.index(e)])
            if hit:
                return accept(e, *hit)
        errors += [e + ': ' + str(results.get(e)) for e in ot.ENDPOINTS if results.get(e)]
        if len(done) == len(urls) and all(any(m in str(results.get(e)) for m in ('HTTP Error 5', 'HTTP Error 429', 'HTTP Error 406', 'imed out', 'Timeout'))
                                          for e in ot.ENDPOINTS):
            # every mirror is overloaded / refusing: the serial code would retry until its 900 s budget ran out and then
            # read the official OSM map API; go there now (same OSM data, the existing fallback path)
            state['deadline'] = 0
            errors.append('all Overpass mirrors overloaded; OSM map API fallback')
        return None, errors
    overpass_elements._tt_race = True
    ot.overpass_elements = overpass_elements


def _patch_json_decoder():
    """json.loads / json.load without options decode through orjson (3-4x faster on scene files; checked to give
    equal objects, including float signs), falling back to the standard decoder for anything orjson rejects (NaN /
    Infinity tokens, out-of-range numbers, lone surrogates). Encoding is untouched (byte-identical files)."""
    import json
    try:
        import orjson
    except ImportError:
        return
    if getattr(json._default_decoder, '_tt_fast', False):
        return

    class FastDecoder(json.JSONDecoder):
        _tt_fast = True

        def decode(self, s, _w=None):
            try:
                return orjson.loads(s)
            except (orjson.JSONDecodeError, TypeError):
                return super().decode(s)
    json._default_decoder = FastDecoder()

def _patch_gaussian_filter():
    """scipy.ndimage.gaussian_filter on large arrays: the same sequence of separable 1-D passes (gaussian_filter1d per
    axis, in place after the first), each pass split into independent line blocks along another axis and run in
    threads. Every output line is computed by the same correlate1d call on the same data -> identical result."""
    from scipy import ndimage
    from scipy.ndimage import _ni_support
    if getattr(ndimage.gaussian_filter, '_tt_parallel', False):
        return
    original, g1d = ndimage.gaussian_filter, ndimage.gaussian_filter1d

    def gaussian_filter(input, sigma, order=0, output=None, mode='reflect', cval=0.0, truncate=4.0, *, radius=None, axes=None):
        a = np.asarray(input)
        if output is not None or a.ndim < 2 or a.size < (1 << 20) or a.dtype.kind not in 'fiu':
            return original(input, sigma, order, output, mode, cval, truncate, radius=radius, axes=axes)
        out = _ni_support._get_output(None, a)
        ax = _ni_support._check_axes(axes, a.ndim); n = len(ax)
        orders = _ni_support._normalize_sequence(order, n); sigmas = _ni_support._normalize_sequence(sigma, n)
        modes = _ni_support._normalize_sequence(mode, n); radiuses = _ni_support._normalize_sequence(radius, n)
        passes = [(ax[i], sigmas[i], orders[i], modes[i], radiuses[i]) for i in range(n) if sigmas[i] > 1e-15]
        if not passes:
            out[...] = a
            return out
        src = a
        for axis, s, o, m, r in passes:
            split = 0 if axis != 0 else 1
            size = src.shape[split]; k = max(1, min(64, size // 8)); step = -(-size // k)

            def run(start, src=src, axis=axis, s=s, o=o, m=m, r=r, split=split, step=step):
                idx = [slice(None)] * src.ndim; idx[split] = slice(start, min(size, start + step)); idx = tuple(idx)
                g1d(src[idx], s, axis, o, out[idx], m, cval, truncate, radius=r)
            pmap(run, range(0, size, step))
            src = out
        return out
    gaussian_filter._tt_parallel = True
    ndimage.gaussian_filter = gaussian_filter


def _patch_uniform_filter():
    """scipy.ndimage.uniform_filter on large arrays: scipy's own sequence of uniform_filter1d passes (axes with size > 1,
    in place after the first), each split into independent line blocks along another axis and run in threads -> each
    output line comes from the same uniform_filter1d call on the same data, so the result is identical."""
    from scipy import ndimage
    from scipy.ndimage import _ni_support
    if getattr(ndimage.uniform_filter, '_tt_parallel', False):
        return
    original, u1d = ndimage.uniform_filter, ndimage.uniform_filter1d

    def uniform_filter(input, size=3, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
        a = np.asarray(input)
        if output is not None or a.ndim < 2 or a.size < (1 << 20) or a.dtype.kind not in 'fiu' or axes is not None:
            return original(input, size, output, mode, cval, origin, axes=axes)
        out = _ni_support._get_output(None, a)
        n = a.ndim
        sizes = _ni_support._normalize_sequence(size, n); origins = _ni_support._normalize_sequence(origin, n)
        modes = _ni_support._normalize_sequence(mode, n)
        passes = [(i, sizes[i], origins[i], modes[i]) for i in range(n) if sizes[i] > 1]
        if not passes:
            out[...] = a
            return out
        src = a
        for axis, s, o, m in passes:
            split = 0 if axis != 0 else 1
            length = src.shape[split]; k = max(1, min(64, length // 8)); step = -(-length // k)

            def run(start, src=src, axis=axis, s=s, o=o, m=m, split=split, step=step, length=length):
                idx = [slice(None)] * src.ndim; idx[split] = slice(start, min(length, start + step)); idx = tuple(idx)
                u1d(src[idx], int(s), axis, out[idx], m, cval, o)
            pmap(run, range(0, length, step))
            src = out
        return out
    uniform_filter._tt_parallel = True
    ndimage.uniform_filter = uniform_filter


def _patch_binary_morphology():
    """scipy.ndimage.binary_dilation / binary_erosion of large masks with a fixed iteration count: an output row depends
    only on input rows within iterations x (structure half-height) of it, so the mask is cut into row bands, each band
    processed with that halo by the same call in a thread (the C loop releases the GIL) and its halo dropped. Rows next
    to an artificial band edge are inside the dropped halo, so every kept row equals the whole-array result."""
    from scipy import ndimage
    if getattr(ndimage.binary_dilation, '_tt_parallel', False):
        return

    def make(original):
        def op(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0, brute_force=False, *, axes=None):
            a = np.asarray(input)
            simple = (mask is None and output is None and axes is None and np.all(np.asarray(origin) == 0) and isinstance(iterations, (int, np.integer))
                      and iterations >= 1 and a.ndim >= 2 and a.size >= (1 << 22))
            st = ndimage.generate_binary_structure(a.ndim, 1) if structure is None else np.asarray(structure)
            if not simple or st.ndim != a.ndim or any(s % 2 == 0 for s in st.shape):
                return original(input, structure, iterations, mask, output, border_value, origin, brute_force, axes=axes)
            halo = int(iterations) * (st.shape[0] // 2)
            rows = a.shape[0]; k = max(1, min(16, rows // max(64, 4 * halo))); step = -(-rows // k)
            if k < 2:
                return original(input, structure, iterations, mask, output, border_value, origin, brute_force, axes=axes)

            def band(start):
                lo, hi = max(0, start - halo), min(rows, start + step + halo)
                r = original(a[lo:hi], st, iterations, None, None, border_value, 0, brute_force)
                return r[start - lo:start - lo + min(step, rows - start)]
            return np.concatenate(pmap(band, range(0, rows, step)), axis=0)
        op._tt_parallel = True
        return op
    ndimage.binary_dilation = make(ndimage.binary_dilation)
    ndimage.binary_erosion = make(ndimage.binary_erosion)


def _patch_map_coordinates():
    """scipy.ndimage.map_coordinates of many points with order <= 1 (no spline prefilter): every output value depends
    only on its own coordinate, so the coordinate array is split into blocks along its first output axis, each mapped
    by the same call in a thread (the C loop releases the GIL) -> identical values, several times faster."""
    from scipy import ndimage
    if getattr(ndimage.map_coordinates, '_tt_parallel', False):
        return
    original = ndimage.map_coordinates

    def map_coordinates(input, coordinates, output=None, order=3, mode='constant', cval=0.0, prefilter=True):
        c = np.asarray(coordinates)
        if output is not None or order > 1 or c.ndim < 3 or c[0].size < (1 << 20):
            return original(input, coordinates, output, order, mode, cval, prefilter)
        a = np.asarray(input)
        n = c.shape[1]; k = max(1, min(32, n // 64)); step = -(-n // k)
        parts = pmap(lambda s: original(a, c[:, s:s + step], None, order, mode, cval, prefilter), range(0, n, step))
        return np.concatenate(parts, axis=0)
    map_coordinates._tt_parallel = True
    ndimage.map_coordinates = map_coordinates


def _patch_bounded_cog():
    """tools/bounded_cog.BoundedCOG.block: same budget accounting, same bytes, but served by the persistent range cache
    (1 MiB blocks, parallel; sequential reads keep the next blocks in flight) instead of one 64 KiB request at a time."""
    import bounded_cog
    import range_cache_v1 as rc
    if getattr(bounded_cog.BoundedCOG.block, '_tt_range_cache', False) or not rc.eligible('https://x'):
        return
    original = bounded_cog.BoundedCOG.block

    def block(self, start):
        if start in self.served_blocks:
            return self.served_blocks[start]
        try:
            src = rc.RemoteSource.get(self.url)
        except Exception:
            return original(self, start)
        if src.size != self.size or (src.validator and self.etag and src.validator != self.etag):
            return original(self, start)
        end = min(self.size, start + self.block_size) - 1; count = end - start + 1
        if self.requested_bytes + count > self.max_bytes:
            raise ValueError('Raster range budget exceeded')
        self.requested_bytes += count
        cached = all(src._path(b).exists() for b in range(start // rc.BLOCK, end // rc.BLOCK + 1))
        if getattr(self, '_tt_next', None) == start:  # sequential: read ahead
            src.prefetch(end + 1, end + 1 + 4 * rc.BLOCK)
        self._tt_next = end + 1
        payload = src.read_range(start, end)
        if len(payload) != count:
            raise ValueError('Invalid cached raster block')
        if not cached:
            self.transferred += count
        self.served_blocks[start] = payload
        return payload
    block._tt_range_cache = True
    bounded_cog.BoundedCOG.block = block


def _patch_rasterio_remote_reads():
    """Plain https raster opens (GDAL /vsicurl/) read through tools/range_cache_v1.py: persistent blocks + parallel
    read-ahead. Same bytes, so GDAL decodes the same pixels. Opens with their own opener (budgeted readers) keep it."""
    import rasterio
    import range_cache_v1
    if getattr(rasterio.open, '_tt_range_cache', False):
        return
    original = rasterio.open

    def open_(fp, mode='r', *a, **k):
        if mode == 'r' and k.get('opener') is None and range_cache_v1.eligible(fp):
            k['opener'] = range_cache_v1.opener
        return original(fp, mode, *a, **k)
    open_._tt_range_cache = True
    rasterio.open = open_


def _patch_inland_water_triangle_heights():
    # tools/terrain_cache_shim_v1.py, folded in: memoise the reshaped terrain height array per heights list.
    try:
        import prepare_inland_water_v2 as iw2
    except ImportError:
        return
    cache = {}

    def triangle_heights(t, xy):
        key = id(t['heights_m'])
        hit = cache.get(key)
        if hit is None or hit[0] is not t['heights_m']:
            hit = (t['heights_m'], np.asarray(t['heights_m'], float).reshape(t['height'], t['width'])); cache.clear(); cache[key] = hit
        z = hit[1]
        x = np.clip((xy[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']) * (t['width'] - 1), 0, t['width'] - 1)
        y = np.clip((t['north_m'] - xy[:, 1]) / (t['north_m'] - t['south_m']) * (t['height'] - 1), 0, t['height'] - 1)
        ix = np.minimum(x.astype(int), t['width'] - 2); iy = np.minimum(y.astype(int), t['height'] - 2); u = x - ix; v = y - iy
        a, b, c, d = z[iy, ix], z[iy, ix + 1], z[iy + 1, ix], z[iy + 1, ix + 1]
        first = u + v <= 1
        return np.where(first, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d))
    iw2.triangle_heights = triangle_heights


# ------------------------------------------------------------------------------------------------ tool patches
def _forest_grass(ns):
    """prepare_forest_grass.support_grid: both row loops are independent chunks -> threads; the reductions (row blocks
    written in place, max error, sum of tested) do not depend on order."""
    shapely, contained_triangles = ns['shapely'], ns['contained_triangles']

    def support_grid(sampler, radius):
        if not isinstance(radius, int) or not 1 <= radius <= 1024:
            raise ValueError('Grass support radius must be an integer in 1..1024 m')
        w = 2 * radius + 1; heights = np.empty((w, w), dtype='<f4')
        x = np.arange(-radius, radius + 1, dtype=float)

        def height_rows(start):
            y = radius - np.arange(start, min(w, start + 32), dtype=float); xx, yy = np.meshgrid(x, y)
            heights[start:start + len(y)] = (sampler.sample(np.column_stack((xx.ravel(), yy.ravel()))).reshape(len(y), w) * 100).astype('<f4')
        pmap(height_rows, range(0, w, 32))
        valid = np.zeros((w - 1, w - 1), dtype=bool)

        def cell_rows(start):
            rows = np.arange(start, min(w - 1, start + 16)); xx, yy = np.meshgrid(np.arange(w - 1), rows)
            xx = xx.ravel(); yy = yy.ravel(); e = xx - radius; n = radius - yy
            a = np.column_stack((e, n, heights[yy, xx] * .01)); b = np.column_stack((e + 1, n, heights[yy, xx + 1] * .01))
            c = np.column_stack((e, n - 1, heights[yy + 1, xx] * .01)); d = np.column_stack((e + 1, n - 1, heights[yy + 1, xx + 1] * .01))
            triangles = np.concatenate((np.stack((a, b, c), axis=1), np.stack((b, d, c), axis=1)))
            centres = triangles[:, :, :2].mean(axis=1)
            p, t = sampler.tree.query(shapely.points(centres), predicate='covered_by')
            certified = np.zeros(len(triangles), dtype=bool); err = 0.; tested = 0
            if len(p):
                p, first = np.unique(p, return_index=True); source = sampler.triangles[t[first]]
                good, error = contained_triangles(source, triangles[p]); certified[p] = good
                if good.any():
                    err = float(error[good].max())
                tested = len(p)
            valid[rows] = np.logical_and(*np.split(certified, 2)).reshape(len(rows), w - 1)
            return err, tested
        parts = pmap(cell_rows, range(0, w - 1, 16))
        max_error = 0.; tested = 0
        for err, n in parts:
            max_error = max(max_error, err); tested += n
        heights = np.nan_to_num(heights, nan=0., posinf=0., neginf=0.)
        if np.max(abs(heights)) > 1500000:
            raise ValueError('Grass height grid outside local coordinate bounds')
        return heights, valid, {'certified_cells': int(valid.sum()), 'cells': valid.size, 'source_triangle_queries': tested, 'maximum_certified_vertex_error_m': max_error}
    ns['support_grid'] = support_grid


def _max_misses(n, threshold):
    m = 0
    while m < n and not ((n - (m + 1)) / n < threshold):
        m += 1
    return m


def _prefilter_kernel():
    try:
        from perf_kernels_v1 import exemplar_prefilter
        return exemplar_prefilter
    except ImportError:
        return None


def rewrite_functions(ns, names, substitutions):
    """Re-define module functions from their own source with exact textual substitutions (for hash-locked tools whose
    hot loops call a slower-but-equivalent expression); the file itself is untouched."""
    import inspect
    import re
    for name in names:
        f = ns.get(name)
        if f is None:
            continue
        src = inspect.getsource(f)
        new = src
        for pattern, repl in substitutions:
            new = re.sub(pattern, repl, new)
        if new != src:
            exec(compile(new, '<perf:' + name + '>', 'exec'), ns)


def _srgb_lut(ns):
    """srgb_to_linear(x.astype(np.float32) / 255.) on uint8 data == a 256-entry table of the same function (elementwise,
    same float32 inputs): rewrite those call sites to the table, falling back to the expression for other dtypes."""
    lut = ns['srgb_to_linear'](np.arange(256, dtype=np.uint8).astype(np.float32) / 255.)
    original = ns['srgb_to_linear']

    def srgb_u8(a):
        a = np.asarray(a)
        return lut[a] if a.dtype == np.uint8 else original(a.astype(np.float32) / 255.)
    ns['_tt_srgb_u8'] = srgb_u8
    names = [n for n, v in list(ns.items()) if callable(v) and getattr(v, '__module__', None) == ns.get('__name__') and hasattr(v, '__code__')]
    rewrite_functions(ns, names, [(r'srgb_to_linear\(([\w\.\[\]:, \+\-]+?)\.astype\(np\.float32\) / 255\.\)', lambda m: '_tt_srgb_u8(' + m.group(1) + ')')])


def make_fill_region(g):
    """imagery_deghost_v1.fill_region with the exemplar search pre-filtered: the cheap rejections of score() (source
    outside the image, < min_src clean hole sources, < 95 % clean ring) are evaluated for all candidate offsets at once
    with exact integer counts (a bool mean is count / n), and score() runs only for the survivors, in the original scan
    order with the original comparison - so the chosen offset, and the fill, are the same."""
    np_, ndimage, math_, harmonic_correction = g['np'], g['ndimage'], g['math'], g['harmonic_correction']

    def fill_region(img, hole, known, same_ctx, gsd, rng_m, report_list, min_src=.995, rmin_m=20., guide=None, blur=None):
        H, W = hole.shape
        known = known & same_ctx
        ring_w = max(3, int(round(1.2 / gsd)))
        ring = ndimage.binary_dilation(hole, iterations=ring_w) & ~hole & known
        ys, xs = np_.nonzero(hole)
        ry, rx = np_.nonzero(ring)
        if len(ry) < 8:
            return False
        size = max(int(np_.ptp(ys)), int(np_.ptp(xs))) + 1
        R = int(min(max(2.5 * size, rmin_m / gsd), rng_m / gsd))
        step = max(1, size // 6, R // 40)
        ok_src = known & same_ctx
        best = None
        allp_y = np_.concatenate([ys, ry]); allp_x = np_.concatenate([xs, rx])
        nh = len(ys); nr = len(ry)
        ringvals = img[ry, rx]
        ring_mean = float(ringvals.mean())
        ref_mean = float(guide[ys, xs].mean()) if guide is not None else ring_mean
        ymin, ymax, xmin, xmax = int(allp_y.min()), int(allp_y.max()), int(allp_x.min()), int(allp_x.max())

        def score(dy, dx):
            sy, sx = allp_y + dy, allp_x + dx
            if sy.min() < 0 or sx.min() < 0 or sy.max() >= H or sx.max() >= W:
                return None
            if ok_src[sy[:nh], sx[:nh]].mean() < min_src:
                return None
            rk = ok_src[sy[nh:], sx[nh:]]
            if rk.mean() < .95:
                return None
            d = img[sy[nh:], sx[nh:]][rk] - ringvals[rk]
            sm = float(img[sy[:nh:7], sx[:nh:7]].mean())
            if abs(sm - ref_mean) > .2 * ref_mean + .005:
                return None
            sc = float((d * d).mean())
            if guide is not None:
                gg = blur[sy[:nh:5], sx[:nh:5]] - guide[ys[::5], xs[::5]]
                sc += 2. * float((gg * gg).mean())
            return sc * (1 + .15 * math_.hypot(dy, dx) / max(R, 1))

        def candidates(offsets):
            """offsets (K x 2, scan order) -> those passing the bounds / clean-source / clean-ring tests."""
            if not len(offsets):
                return offsets
            dy, dx = offsets[:, 0], offsets[:, 1]
            inb = (ymin + dy >= 0) & (xmin + dx >= 0) & (ymax + dy < H) & (xmax + dx < W)
            offsets = offsets[inb]
            kernel = _prefilter_kernel()
            if kernel is not None and len(offsets):
                # exact integer miss counts with early exit (numba): a candidate passes iff misses <= the largest m
                # with (n - m) / n >= threshold in float64, i.e. iff ok.mean() >= threshold as score() tests it
                okf = np_.ascontiguousarray(ok_src).ravel()
                lin_off = (offsets[:, 0] * W + offsets[:, 1]).astype(np_.int64)
                keep = kernel(okf, (ys * W + xs).astype(np_.int64), (ry * W + rx).astype(np_.int64), lin_off,
                              _max_misses(nh, min_src), _max_misses(nr, .95))
                return offsets[keep]
            keep = np_.zeros(len(offsets), bool)
            chunk = max(1, 4000000 // max(1, nh + nr))
            for s in range(0, len(offsets), chunk):
                o = offsets[s:s + chunk]
                hole_ok = ok_src[ys[None, :] + o[:, :1], xs[None, :] + o[:, 1:]].sum(1)
                ring_ok = ok_src[ry[None, :] + o[:, :1], rx[None, :] + o[:, 1:]].sum(1)
                keep[s:s + chunk] = ~(hole_ok / nh < min_src) & ~(ring_ok / nr < .95)
            return offsets[keep]

        grid = [(dy, dx) for dy in range(-R, R + 1, step) for dx in range(-R, R + 1, step)
                if not (abs(dy) < size * .5 and abs(dx) < size * .5)]
        for dy, dx in candidates(np_.array(grid, dtype=np_.int64).reshape(-1, 2)).tolist():
            s = score(dy, dx)
            if s is not None and (best is None or s < best[0]):
                best = (s, dy, dx)
        if best is not None and step > 1:
            _, by, bx = best
            near = [(dy, dx) for dy in range(by - step + 1, by + step) for dx in range(bx - step + 1, bx + step)
                    if not (abs(dy) < size * .5 and abs(dx) < size * .5)]
            for dy, dx in candidates(np_.array(near, dtype=np_.int64).reshape(-1, 2)).tolist():
                s = score(dy, dx)
                if s is not None and s < best[0]:
                    best = (s, dy, dx)
        if best is None:
            return False
        _, dy, dx = best
        src = img[ys + dy, xs + dx].copy()
        bd = ndimage.binary_dilation(hole) & ~hole
        by_, bx_ = np_.nonzero(bd)
        sy, sx = np_.clip(by_ + dy, 0, H - 1), np_.clip(bx_ + dx, 0, W - 1)
        diff = np_.zeros_like(img)
        diff[by_, bx_] = img[by_, bx_] - img[sy, sx]
        corr = harmonic_correction(diff, hole, fixed=known)
        img[ys, xs] = src + corr[ys, xs]
        report_list.append(dict(offset_px=[int(dy), int(dx)], ring_rmse=round(math_.sqrt(best[0]), 4)))
        return True
    return fill_region


def make_line_filters(g):
    """imagery_deghost_v1.line_residuals / linear_structures: the 24 orientations are independent (scipy.ndimage
    rotations and 1-D filters release the GIL) -> threads; combined with max / min / or, which are order-free."""
    np_, ndimage = g['np'], g['ndimage']

    def line_residuals(f, length_px, n_angles=24):
        H, W = f.shape
        L = max(3, int(length_px))

        def one(k):
            ang = 180. * k / n_angles
            r = ndimage.rotate(f, ang, order=0, reshape=True, mode='nearest') if ang else f
            o = ndimage.maximum_filter1d(ndimage.minimum_filter1d(r, L, axis=1, mode='nearest'), L, axis=1, mode='nearest')
            c = ndimage.minimum_filter1d(ndimage.maximum_filter1d(r, L, axis=1, mode='nearest'), L, axis=1, mode='nearest')
            if ang:
                o = ndimage.rotate(o, -ang, order=0, reshape=True, mode='nearest'); c = ndimage.rotate(c, -ang, order=0, reshape=True, mode='nearest')
                y0 = (o.shape[0] - H) // 2; x0 = (o.shape[1] - W) // 2
                o = o[y0:y0 + H, x0:x0 + W]; c = c[y0:y0 + H, x0:x0 + W]
            return o, c
        op = np_.full(f.shape, -np_.inf, np_.float32); cl = np_.full(f.shape, np_.inf, np_.float32)
        for start in range(0, n_angles, 8):  # bounded memory: 8 orientations in flight
            for o, c in pmap(one, range(start, min(n_angles, start + 8))):
                np_.maximum(op, o, out=op); np_.minimum(cl, c, out=cl)
        return np_.maximum(f - op, 0), np_.maximum(cl - f, 0)

    def linear_structures(mask, length_px, n_angles=24):
        if length_px < 3 or not mask.any():
            return np_.zeros_like(mask)
        H, W = mask.shape
        out = np_.zeros_like(mask)
        m8 = mask.astype(np_.uint8)

        def one(k):
            ang = 180. * k / n_angles
            r = ndimage.rotate(m8, ang, order=0, reshape=True, mode='constant', cval=0) if ang else m8
            o = ndimage.maximum_filter1d(ndimage.minimum_filter1d(r, int(length_px), axis=1), int(length_px), axis=1)
            if not o.any():
                return None
            back = ndimage.rotate(o, -ang, order=0, reshape=True, mode='constant', cval=0) if ang else o
            y0 = (back.shape[0] - H) // 2; x0 = (back.shape[1] - W) // 2
            return back[y0:y0 + H, x0:x0 + W].astype(bool)
        for start in range(0, n_angles, 8):
            for b in pmap(one, range(start, min(n_angles, start + 8))):
                if b is not None:
                    out |= b
        return out & mask
    return line_residuals, linear_structures


def make_overpass_extract(g):
    """imagery_deghost_v1.overpass_extract with the mirrors raced (cached responses first, in mirror order, as before;
    else both mirrors at once, first complete extract wins; None when both fail, as before)."""
    original = g['overpass_extract']

    def overpass_extract(scene, radius=None, ring=False):
        import threading
        import time as _time
        import urllib.parse
        import urllib.request
        from download_cache import DownloadCache
        captured = {}

        class Probe(Exception):
            pass

        class Recorder:  # reuse the original's query construction exactly: its first cache lookup reveals the request
            def __init__(self, *a, **k):
                pass

            def get(self, url):
                captured['url'] = url
                raise Probe()
        import download_cache as dc
        saved = dc.DownloadCache; dc.DownloadCache = Recorder
        try:
            original(scene, radius, ring)
        except Probe:
            pass
        finally:
            dc.DownloadCache = saved
        if 'url' not in captured:
            return original(scene, radius, ring)
        query = captured['url'].split('?', 1)[1]
        urls = [ep + '?' + query for ep in g['OVERPASS']]
        cache = DownloadCache(g['ROOT'] / 'data/cache/http', 2 * 1024 ** 3)
        for url in urls:
            hit = cache.get(url)
            if hit:
                return Path(hit[0])
        won, cv = [], threading.Condition()

        def fetch(url):
            c = DownloadCache(g['ROOT'] / 'data/cache/http', 2 * 1024 ** 3)
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
                with urllib.request.urlopen(req, timeout=180) as r:
                    payload = r.read(64 * 1024 ** 2 + 1)
                if len(payload) > 64 * 1024 ** 2 or b'<osm' not in payload[:400] or b'runtime error' in payload[-2000:]:
                    raise ValueError('incomplete Overpass response')
                path, _ = c.put(url, payload, {'fetched_unix_s': _time.time(), 'purpose': 'imagery_deghost_v1 extract'})
                result = Path(path)
            except Exception as e:
                g['log']('overpass', url.split('?')[0], type(e).__name__, str(e)[:120]); result = None
            finally:
                c.close()
            with cv:
                won.append(result); cv.notify_all()
        for url in urls:
            threading.Thread(target=fetch, args=(url,), daemon=True).start()
        with cv:
            while not any(won) and len(won) < len(urls):
                cv.wait(1)
        return next((p for p in won if p), None)
    from pathlib import Path
    return overpass_extract


def _race_extract_urls(original, args, endpoints):
    """Run an Overpass extract function until its first cache lookup to learn its request URL (no fetch), and return
    that query for every endpoint (the functions build ep + '?' + query)."""
    import download_cache as dc
    captured = {}

    class Probe(Exception):
        pass

    class Recorder:
        def __init__(self, *a, **k):
            pass

        def get(self, url):
            captured['url'] = url
            raise Probe()
    saved = dc.DownloadCache; dc.DownloadCache = Recorder
    try:
        original(*args)
    except Probe:
        pass
    finally:
        dc.DownloadCache = saved
    if 'url' not in captured:
        return None
    query = captured['url'].split('?', 1)[1]
    return [ep + '?' + query for ep in endpoints]


def _race_fetch(urls, root, purpose):
    """cached response in endpoint order, else all endpoints at once; first complete OSM XML wins -> (path, url)."""
    import threading
    import time as _time
    import urllib.request
    from pathlib import Path
    from download_cache import DownloadCache
    cache = DownloadCache(root / 'data/cache/http', 2 * 1024 ** 3)
    try:
        for url in urls:
            hit = cache.get(url)
            if hit:
                return Path(hit[0]), url
    finally:
        cache.close()
    won, cv = [], threading.Condition()

    def fetch(url):
        c = DownloadCache(root / 'data/cache/http', 2 * 1024 ** 3); result = None
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
            with urllib.request.urlopen(req, timeout=180) as r:
                payload = r.read(64 * 1024 ** 2 + 1)
            if len(payload) > 64 * 1024 ** 2 or b'<osm' not in payload[:400] or b'runtime error' in payload[-2000:]:
                raise ValueError('incomplete Overpass response')
            path, _ = c.put(url, payload, {'fetched_unix_s': _time.time(), 'purpose': purpose})
            result = (Path(path), url)
        except Exception:
            result = None
        finally:
            c.close()
            with cv:
                won.append(result); cv.notify_all()
    for url in urls:
        threading.Thread(target=fetch, args=(url,), daemon=True).start()
    with cv:
        while not any(won) and len(won) < len(urls):
            cv.wait(1)
    return next((w for w in won if w), (None, None))


def _industrial(ns):
    """industrial_v1.overpass_extract (scene, log, radius, ring) -> (path, url): mirrors raced like the de-ghost extract."""
    original = ns['overpass_extract']
    if getattr(original, '_tt_race', False):
        return

    def overpass_extract(scene, log=None, radius=None, ring=False):
        urls = _race_extract_urls(original, (scene, None, radius, ring), ns['OVERPASS'])
        if urls is None:
            return original(scene, log, radius, ring)
        path, url = _race_fetch(urls, ns['ROOT'], 'industrial_v1 extract')
        if path is None and log is not None:
            log.append('all Overpass mirrors failed (raced)')
        return path, url
    overpass_extract._tt_race = True
    ns['overpass_extract'] = overpass_extract


SRGB_U8_CALL = (r'srgb_to_linear\(([\w\.\[\]:, \+\-]+?)\.astype\(np\.float32\) / 255\.\)', lambda m: '_tt_srgb_u8(' + m.group(1) + ')')


def _inpaint_parts(src):
    """imagery_deghost_v1.inpaint source -> (head, window, body, tail) function sources built from its own text (with the
    srgb table substitution of _srgb_lut): head = everything before `for j in order:` (returns its locals), window =
    the body up to the region window, body = one loop iteration for region j (a `continue` returns), tail = the report."""
    import re
    lines = re.sub(SRGB_U8_CALL[0], SRGB_U8_CALL[1], src).split('\n')
    a = lines.index('    for j in order:')
    b = next(i for i, l in enumerate(lines) if l.startswith("    report['inpaint'] = "))
    sig = lines[0]
    assert sig.startswith('def inpaint(native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report):'), sig
    head = '\n'.join(['def _tt_inpaint_head(native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report):'] + lines[1:a] + ['    return locals()'])
    body = [l[4:] for l in lines[a + 1:b]]
    w = next(i for i, l in enumerate(body) if l.strip().startswith('y0, y1, x0, x1 = '))
    params = 'j, out, obj_mask, ctx_native, anomaly, objects, gsd, label_of, region, dirty, sl, lot_ids, H, W, margin, halo, fills'
    window = '\n'.join(['def _tt_inpaint_window(%s):' % params] + [re.sub(r'\bcontinue\b', 'return None', l) for l in body[:w + 1]] +
                       ['    return y0, y1, x0, x1'])
    done = 'return (single, blockwise, membrane, guarded)'
    body = '\n'.join(['def _tt_inpaint_region(%s):' % params, '    single, blockwise, membrane, guarded = 0, 0, 0, 0'] +
                     [re.sub(r'\bcontinue\b', done, l) for l in body] + ['    ' + done])
    tail = '\n'.join(['def _tt_inpaint_tail(report, t0, nreg, single, blockwise, membrane, guarded, margin, halo, fills, out):'] + lines[b:])
    return head, window, body, tail


_IP = {}  # inpaint worker state: shared arrays + the compiled region function


def _inpaint_worker_init(tools, src, shm_specs, sl, lot_ids, consts):
    import sys as _sys
    from multiprocessing import shared_memory
    _sys.path.insert(0, tools)
    try:
        import numba
        numba.set_num_threads(2)
    except Exception:
        pass
    patch_libraries(); patch_deghost_module()
    import imagery_deghost_v1 as m
    _, _, body, _ = _inpaint_parts(src)
    exec(compile(body, '<perf:inpaint_region>', 'exec'), m.__dict__)
    arrays, handles = {}, []
    for name, (shm_name, shape, dtype) in shm_specs.items():
        h = shared_memory.SharedMemory(name=shm_name); handles.append(h)
        arrays[name] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=h.buf)
    _IP.update(fn=m.__dict__['_tt_inpaint_region'], arrays=arrays, handles=handles, sl=sl, lot_ids=lot_ids, consts=consts)


def _inpaint_worker_run(j):
    import time as _time
    a, c, fills = _IP['arrays'], _IP['consts'], []
    t0 = _time.time()
    counts = _IP['fn'](j, a['out'], a['obj_mask'], a['ctx_native'], a['anomaly'], None, c['gsd'], a['label_of'], a['region'], a['dirty'],
                       _IP['sl'], _IP['lot_ids'], c['H'], c['W'], c['margin'], c['halo'], fills)
    _IP.setdefault('times', {})[j] = (t0, _time.time())
    return j, counts, fills, (t0, _time.time())


def make_parallel_inpaint(ns, src):
    """imagery_deghost_v1.inpaint with its regions filled by worker processes. Each region's iteration (its own source
    text, unchanged) reads only inside its window and writes only inside its hole (its pixels + the residual halo): a
    region starts only after every earlier region (in the original order) whose hole meets its window or whose window
    meets its hole - so every region sees exactly the pixels / labels it saw serially, and the result is identical. Small jobs (< 24 regions) and
    TT_DEGHOST_INPAINT_WORKERS=0 use the serial original."""
    head, window, _, tail = _inpaint_parts(src)

    def inpaint(native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report):
        import multiprocessing as mp
        # the core image (main process) and the ring images (de-ghost's ring worker processes, concurrently) share the CPU
        default = min(12 if mp.parent_process() is None else 8, os.cpu_count() or 1)
        workers = int(os.environ.get('TT_DEGHOST_INPAINT_WORKERS', default))
        if workers < 2 or _IP:  # (an inpaint worker itself never fills in parallel)
            return ns['_tt_serial_inpaint'](native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report)
        for text in (head, window, tail):
            exec(compile(text, '<perf:inpaint_parts>', 'exec'), ns)
        st = ns['_tt_inpaint_head'](native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report)
        order = st['order']
        if len(order) < 24:
            return ns['_tt_serial_inpaint'](native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report)
        H, W, margin, halo, sl, lot_ids = st['H'], st['W'], st['margin'], st['halo'], st['sl'], st['lot_ids']
        win = {j: ns['_tt_inpaint_window'](j, None, obj_mask, ctx_native, anomaly, objects, gsd, label_of, st['region'], st['dirty'], sl,
                                           lot_ids, H, W, margin, halo, None) for j in order}
        live = [j for j in order if win[j] is not None]
        box = np.array([win[j] for j in live], np.int64).reshape(-1, 4)
        # what a region writes (out / label_of) lies in its hole: its own pixels (region slice) dilated by at most `halo`
        # (the residual halo; a lot fill writes a subset of its own pixels) - and only inside its window
        hole = np.array([[max(sl[j - 1][0].start - halo, win[j][0]), min(sl[j - 1][0].stop + halo, win[j][1]),
                          max(sl[j - 1][1].start - halo, win[j][2]), min(sl[j - 1][1].stop + halo, win[j][3])] for j in live], np.int64).reshape(-1, 4)

        def meets(a, b):  # rows of a vs one box b
            return (a[:, 0] < b[1]) & (b[0] < a[:, 1]) & (a[:, 2] < b[3]) & (b[2] < a[:, 3])
        deps = {}
        live_arr = np.asarray(live)
        for k, j in enumerate(live):  # earlier regions whose writes this one reads, or that read what this one writes
            hit = meets(hole[:k], box[k]) | meets(box[:k], hole[k])
            deps[j] = set(live_arr[:k][hit].tolist())
        from multiprocessing import shared_memory
        from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
        shared, specs = {}, {}
        handles = []
        try:
            for name, arr in (('out', st['out']), ('label_of', label_of), ('obj_mask', obj_mask), ('ctx_native', ctx_native),
                              ('anomaly', anomaly), ('region', st['region']), ('dirty', st['dirty'])):
                arr = np.ascontiguousarray(arr)
                h = shared_memory.SharedMemory(create=True, size=max(1, arr.nbytes)); handles.append(h)
                view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=h.buf); view[...] = arr
                shared[name] = view; specs[name] = (h.name, arr.shape, arr.dtype.str)
            consts = dict(gsd=gsd, H=H, W=W, margin=margin, halo=halo)
            counts = [0, 0, 0, 0]; fills = st['fills']; results = {}; times = {}
            waiting = {j: set(d) for j, d in deps.items()}; users = {}
            for j, d in deps.items():
                for k in d:
                    users.setdefault(k, []).append(j)
            with ProcessPoolExecutor(min(workers, len(live)), initializer=_inpaint_worker_init,
                                     initargs=(str(Path(__file__).resolve().parent), src, specs, sl, lot_ids, consts)) as pool:
                running = {pool.submit(_inpaint_worker_run, j) for j in live if not waiting[j]}
                submitted = {j for j in live if not waiting[j]}
                while running:
                    finished, running = wait(running, return_when=FIRST_COMPLETED)
                    for f in finished:
                        j, c, fl, tt = f.result(); results[j] = (c, fl); times[j] = tt
                        for u in users.get(j, []):
                            waiting[u].discard(j)
                            if not waiting[u] and u not in submitted:
                                submitted.add(u); running.add(pool.submit(_inpaint_worker_run, u))
            if os.environ.get('TT_INPAINT_PROFILE'):  # region durations and the dependency chain that bounds the wall time
                fin = {}
                for j in live:
                    fin[j] = (times[j][1] - times[j][0]) + max((fin[k] for k in deps[j]), default=0.0)
                end = max(fin, key=fin.get); chain = [end]
                while deps[chain[-1]]:
                    chain.append(max(deps[chain[-1]], key=lambda k: fin[k]))
                top = sorted(live, key=lambda j: times[j][0] - times[j][1])[:8]
                print('inpaint profile: chain %.1f s over %d regions; longest regions %s' % (fin[end], len(chain),
                      [(j, round(times[j][1] - times[j][0], 1), len(deps[j])) for j in top]), flush=True)
            if len(results) != len(live):
                raise RuntimeError('parallel inpaint: %d of %d regions ran' % (len(results), len(live)))
            for j in live:  # fills in the original order (the report uses their median)
                c, fl = results[j]
                counts = [x + y for x, y in zip(counts, c)]; fills.extend(fl)
            out = np.array(shared['out']); label_of[...] = shared['label_of']
        finally:
            shared.clear()
            for h in handles:
                h.close(); h.unlink()
        return ns['_tt_inpaint_tail'](report, st['t0'], st['nreg'], *counts, margin, halo, fills, out)
    inpaint._tt_parallel = True
    return inpaint


def make_owl_wait(ns):
    """imagery_deghost_v1.owl_detections, waiting while tools/deghost_prefetch_v1.py --only computes the same cache file
    (its owl_<key>.json.lock names a live process) instead of running the detector a second time; then as before."""
    original = ns['owl_detections']
    if getattr(original, '_tt_wait', False):
        return original

    def owl_detections(image_path, gsd, report):
        try:
            import time as _time
            import psutil
            key = ns['sha_bytes']((ns['sha_file'](image_path) + ns['sha_file'](ns['OWL_SCRIPT']) + '%.4f' % gsd).encode())[:24]
            out = ns['OUT_DIR'] / 'owl' / f'owl_{key}.json'
            lock = Path(str(out) + '.lock'); deadline = _time.time() + 600
            while not out.is_file() and lock.is_file() and _time.time() < deadline:
                try:
                    pid = int(lock.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if not pid or pid == os.getpid() or not psutil.pid_exists(pid):  # (the lock holder computing it itself)
                    break
                _time.sleep(1)
        except Exception:
            pass
        return original(image_path, gsd, report)
    owl_detections._tt_wait = True
    return owl_detections


def _install_parallel_inpaint(ns, src):
    ns['_tt_serial_inpaint'] = ns['inpaint']  # the srgb-table version
    ns['inpaint'] = make_parallel_inpaint(ns, src)


def _deghost(ns):
    import inspect
    src = inspect.getsource(ns['inpaint'])  # before _srgb_lut re-defines it from rewritten text
    _srgb_lut(ns)
    _install_parallel_inpaint(ns, src)
    ns['owl_detections'] = make_owl_wait(ns)
    ns['fill_region'] = make_fill_region(ns)
    _shared_gpu_free(ns)
    ns['line_residuals'], ns['linear_structures'] = make_line_filters(ns)
    ns['overpass_extract'] = make_overpass_extract(ns)


class RegionalIndexUnavailable(Exception):
    pass


REGIONAL_INDEX_BUDGET_S = float(os.environ.get('TT_REGIONAL_INDEX_BUDGET_S', '30'))
REGIONAL_AREA_CELL_DEG = 0.05
REGIONAL_AREA_TTL_S = 30 * 86400


def _patch_regional_index(ri):
    """regional_imagery.discover (the DRCOG DRAPP tile index, an ArcGIS server) waited up to 4 x 60 s on a slow server and
    stalled builds for minutes. The exact query (same URL, same response, same scene when it answers) gets
    REGIONAL_INDEX_BUDGET_S; it keeps running in the background and fills the cache either way. Past the budget: the
    tiles intersecting the bbox from a cached area query of its 0.05 deg cell (recorded as such in the catalog), else no
    regional upgrade for this build (NAIP kept, prepare returns selected=False). Every answered exact query also fetches
    its cell's area index in the background, so nearby moves have one."""
    if getattr(ri.discover, '_tt_budget', False):
        return
    import json as _json
    import math
    import threading
    import time as _time
    import urllib.parse
    original_discover, original_prepare = ri.discover, ri.prepare

    def cell_of(bbox):
        c = REGIONAL_AREA_CELL_DEG
        cx0, cy0, cx1, cy1 = (math.floor(bbox[0] / c), math.floor(bbox[1] / c), math.floor(bbox[2] / c), math.floor(bbox[3] / c))
        return None if (cx0, cy0) != (cx1, cy1) else [cx0 * c, cy0 * c, (cx0 + 1) * c, (cy0 + 1) * c]

    def area_url(cell):
        params = {'f': 'json', 'geometry': ','.join('%.6f' % v for v in cell), 'geometryType': 'esriGeometryEnvelope', 'inSR': 4326,
                  'spatialRel': 'esriSpatialRelIntersects', 'where': '1=1', 'outFields': 'OBJECTID,project,tile,resolution,photo_date,tif_link',
                  'returnGeometry': 'true', 'outSR': 4326, 'resultRecordCount': 200}
        return ri.INDEX + '/query?' + urllib.parse.urlencode(params)

    def fetch_area(cell):
        try:
            c = ri.DownloadCache(ri.ROOT / 'data/cache/http', 2 * 1024**3)
            try:
                c.fetch(area_url(cell), max_bytes=8 * 1024**2)
            finally:
                c.close()
        except Exception:
            pass

    def from_area(bbox, cache):
        cell = cell_of(bbox)
        if cell is None:
            return None
        url = area_url(cell); hit = cache.get(url)
        if hit is None:
            return None
        path, meta = hit
        if _time.time() - float(meta.get('fetched_unix_s', meta.get('stored_unix_s', 0)) or 0) > REGIONAL_AREA_TTL_S and meta.get('fetched_unix_s'):
            return None
        data = _json.loads(path.read_bytes())
        if 'error' in data or data.get('exceededTransferLimit'):
            return None
        import shapely
        box = shapely.box(*bbox); items = []
        for f in data.get('features', []):
            rings = (f.get('geometry') or {}).get('rings')
            if rings and shapely.Polygon(rings[0], rings[1:]).intersects(box):
                items.append(f['attributes'])
        if len(items) > 16:
            raise ValueError('Regional scene intersects more than sixteen source tiles')
        for item in items:
            ri.source_url(item['tif_link'])
        return {'provider': 'DRCOG DRAPP 2022', 'index_url': url, 'index_sha256': meta.get('sha256'), 'index_scope': 'area query of the 0.05 deg cell '
                '(the exact query did not answer within %.0f s); tiles whose footprint intersects the scene bounds' % REGIONAL_INDEX_BUDGET_S,
                'items': items, 'license': 'CC BY 3.0', 'license_url': ri.LICENSE_URL,
                'license_note': 'Catalog declares CC BY 3.0; its attribution hyperlink points to a 4.0 deed. Retain the declared 3.0 terms.',
                'attribution': 'Denver Regional Aerial Photography Project (DRAPP) 2022. DRCOG Regional Data Catalog. Modified crop/reprojection.'}

    def outside_layer(bbox, cache):
        # the index layer's own extent (its info document, cached) bounds every tile: a scene outside it has none
        try:
            path, _ = cache.fetch(ri.INDEX + '?f=json', max_bytes=2 * 1024**2)
            ext = _json.loads(path.read_bytes())['extent']; sr = ext['spatialReference'].get('latestWkid') or ext['spatialReference']['wkid']
            from pyproj import Transformer
            tr = Transformer.from_crs(4326, int(sr), always_xy=True)
            xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
            return max(xs) < ext['xmin'] or min(xs) > ext['xmax'] or max(ys) < ext['ymin'] or min(ys) > ext['ymax']
        except Exception:
            return False  # unknown: ask the index as before

    def discover(bbox, cache):
        if outside_layer(bbox, cache):  # e.g. Colorado Springs: the Denver-region index can only answer "no tiles"
            return {'provider': 'DRCOG DRAPP 2022', 'index_url': ri.INDEX + '?f=json', 'index_sha256': None,
                    'index_scope': 'scene outside the index layer extent: no tiles', 'items': [], 'license': 'CC BY 3.0',
                    'license_url': ri.LICENSE_URL, 'attribution': 'Denver Regional Aerial Photography Project (DRAPP) 2022.'}
        box = {}

        def work():
            try:
                c = ri.DownloadCache(ri.ROOT / 'data/cache/http', 2 * 1024**3)  # own connection: sqlite objects are per thread
                try:
                    box['ok'] = original_discover(bbox, c)
                finally:
                    c.close()
            except BaseException as error:  # noqa: B036 - re-raised in the caller
                box['error'] = error
        t = threading.Thread(target=work, daemon=True); t.start(); t.join(REGIONAL_INDEX_BUDGET_S)
        if 'ok' in box:
            cell = cell_of(bbox)
            if cell is not None:
                threading.Thread(target=fetch_area, args=(cell,), daemon=True).start()
            return box['ok']
        if 'error' in box and not isinstance(box['error'], (OSError, TimeoutError)):
            raise box['error']
        area = from_area(bbox, cache)
        if area is not None:
            return area
        raise RegionalIndexUnavailable('regional imagery index did not answer within %.0f s' % REGIONAL_INDEX_BUDGET_S)

    def prepare(path, catalog, cache_gib=2, max_size=8192):
        try:
            return original_prepare(path, catalog, cache_gib, max_size)
        except RegionalIndexUnavailable as error:
            return {'selected': False, 'reason': str(error) + '; the NAIP imagery is kept for this build'}
    discover._tt_budget = True
    ri.discover, ri.prepare = discover, prepare
    REPLACED[original_prepare] = prepare


def _shared_gpu_free(ns):
    # TT_DEGHOST_DEVICE=shared (a demo window that unloaded its scene and stopped rendering while this build runs):
    # the GPU decision skips the "an Unreal process is running" veto and keeps only the >= 4 GB free VRAM test
    gpu_free = ns.get('gpu_free')
    if gpu_free is not None and not getattr(gpu_free, '_tt_shared', False):
        def shared_gpu_free():
            if os.environ.get('TT_DEGHOST_DEVICE') != 'shared':
                return gpu_free()
            if not ns['ML_PYTHON_CUDA'].is_file():
                return False
            try:
                import subprocess
                q = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30).stdout
                tot, used = (float(v) for v in q.strip().splitlines()[0].split(','))
                return tot - used >= 4096
            except Exception:
                return False
        shared_gpu_free._tt_shared = True
        ns['gpu_free'] = shared_gpu_free


def patch_deghost_module():
    """For worker processes that import imagery_deghost_v1 as a module (its ring jobs)."""
    import imagery_deghost_v1 as m
    if not getattr(m.fill_region, '_tt_fast', False):
        import inspect
        src = inspect.getsource(m.inpaint)
        _srgb_lut(m.__dict__)
        _install_parallel_inpaint(m.__dict__, src)
        m.owl_detections = make_owl_wait(m.__dict__)
        f = make_fill_region(m.__dict__); f._tt_fast = True; m.fill_region = f
        m.line_residuals, m.linear_structures = make_line_filters(m.__dict__)
        m.overpass_extract = make_overpass_extract(m.__dict__)
    _shared_gpu_free(m.__dict__)  # ring workers / warm-ups: the OWL pass on the GPU while a demo window waits


def _psc_context_job(tools, scene_path, biome, season, parent_sha):
    import sys as _sys
    _sys.path.insert(0, tools)
    patch_libraries()
    import surface_classes  # noqa: F401  (patch_late's segment_filter substitute)
    patch_late()
    import json as _json
    import pickle
    import prepare_surface_classes as m
    scene = _json.loads(Path(scene_path).read_bytes().decode('utf-8-sig'))
    try:
        return True, m.prepare_context(scene, biome, season, parent_sha, Path(scene_path), volcanic=False)
    except Exception as error:
        try:
            pickle.dumps(error)
        except Exception:
            error = RuntimeError('%s: %s' % (type(error).__name__, error))
        return False, error


def _surface_classes(ns):
    """prepare_surface_classes.prepare classifies the core, then the context ring (prepare_context). The ring needs only
    the scene, biome, season and parent hash - known halfway through the core - plus the core's `volcanic` flag at the
    very end. Start the ring in a worker process (same scene file, same code) with volcanic=False as soon as season is
    known; at the original call its result is used when the flag is indeed False, otherwise the ring is computed there as
    before. prepare_context only reads the scene and writes content-addressed rasters. TT_SC_CONTEXT_AHEAD=0: original."""
    if os.environ.get('TT_SC_CONTEXT_AHEAD', '1') == '0' or 'prepare' not in ns or 'prepare_context' not in ns:
        return
    import copy as _copy
    import re

    def start(scene, biome, season, parent_sha, scene_path, context):
        if not context or not scene.get('surroundings', {}).get('imagery_file'):
            return None
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(1)
        fut = pool.submit(_psc_context_job, str(Path(__file__).resolve().parent), str(Path(scene_path).resolve()),
                          _copy.deepcopy(biome), _copy.deepcopy(season), parent_sha)
        return pool, fut, _copy.deepcopy(biome), _copy.deepcopy(season)

    def finish(job, scene, biome, season, parent_sha, scene_path, volcanic):
        if job is not None:
            pool, fut, b0, s0 = job
            if not volcanic and b0 == biome and s0 == season:
                try:
                    ok, value = fut.result()
                finally:
                    pool.shutdown(wait=False)
                if not ok:
                    raise value
                return value
            pool.shutdown(wait=False, cancel_futures=True)
        return ns['prepare_context'](scene, biome, season, parent_sha, scene_path, volcanic=volcanic)
    ns['_tt_context_start'], ns['_tt_context_finish'] = start, finish
    anchor = "    season, season_rule = sc.season_state(month, lat, biome['id'])\n"
    call = 'context_key = prepare_context(scene, biome, season, parent_sha, scene_path, volcanic=bool(volcanic))'
    import inspect
    src = inspect.getsource(ns['prepare'])
    if src.count(anchor) != 1 or src.count(call) != 1:
        return  # the tool changed: keep the original
    rewrite_functions(ns, ['prepare'], [
        (re.escape(anchor), lambda m: anchor + '    _tt_ctx = _tt_context_start(scene, biome, season, parent_sha, scene_path, context)\n'),
        (re.escape(call), lambda m: 'context_key = _tt_context_finish(_tt_ctx, scene, biome, season, parent_sha, scene_path, bool(volcanic))')])


TOOL_PATCHES = {'prepare_forest_grass.py': [_forest_grass], 'imagery_deghost_v1.py': [_deghost],
                'generate_vegetation.py': [_patch_vegetation_cells],
                'prepare_surface_classes.py': [_surface_classes],
                'canopy_trees_v1.py': [lambda ns: _patch_crown_feasibility(__import__('crown_gamut_v1'))]}


REPLACED = {}  # original function -> substitute (rebinds names a tool imported with `from module import name`)


def patch_tool(name, ns):
    for k, v in list(ns.items()):
        try:
            if v in REPLACED:
                ns[k] = REPLACED[v]
        except TypeError:  # unhashable values
            pass
    for p in TOOL_PATCHES.get(name, []):
        p(ns)
