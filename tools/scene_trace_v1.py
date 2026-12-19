"""MIT. Run a scene tool and record which top-level scene keys it reads (the input half of the build dependency graph).

    python tools/scene_trace_v1.py <trace.jsonl> <tool.py> [tool args ...]

Every JSON object parsed in the tool process that looks like a scene (has 'origin' and 'roads') becomes a dict subclass
that records top-level key access (get / [] / in / setdefault / pop; iterating the whole scene - other than to serialise
it - counts as reading every key, '*'). At exit one line {tool, args, reads, all_keys} is appended to <trace.jsonl>.
The written half (keys whose content changed) is measured by the build driver from the file before / after the step.
The tool runs unmodified (runpy, __main__, its own directory first on sys.path, like `python tool.py`).
"""
import atexit
import json
import linecache
import os
import runpy
import sys
import threading

_reads, _star, _star_sites = set(), [False], []
_quiet = threading.local()


# Reviewed copy-through sites: `{**scene, ...}` / `dict(scene)` whose copy only feeds code with known reads (listed in
# tools/scene_dag_v1.OVERRIDES). The copy's key-by-key reads at these sites are not recorded; anywhere else a whole-scene
# copy is a whole-scene read ('star').
# Matched by file and source text, not line number, so edits elsewhere in those files keep them reviewed.
COPY_SITES = {('grade_roads.py', "scene['road_surfaces']['curbs']=generate({**scene,'terrain':render_terrain(scene)})"),
              ('location_imagery_v1.py', 'out = dict(scene)'), ('grade_roads.py', "return {**source,'heights_m':values}"),
              ('buildings_v5.py', "t = dict(scene['terrain'])"),
              ('urban_paving.py', 'obstacles=ground_exclusions(dict(scene,buildings=[]))'),
              ('prepare_lake_bed.py', "protected=shapely.union_all(ground_exclusions({**scene,'inland_water':{},'coast':{},'landcover':[]}))")}
# Reviewed change-detection sites: the whole-scene key list feeds key_hashes() for scene_io_v1.write_changed_keys (which
# re-checks every key at write time), not the step's computation - not a data read.
FINGERPRINT_SITES = {('prepare_street_ground_v1.py', 'before = key_hashes(scene, [k for k in scene.keys()])')}
_copy = threading.local()


def _read(k):
    if getattr(_quiet, 'on', False):
        return
    pending = getattr(_copy, 'keys', None)
    if pending:
        if pending[-1] == k:
            pending.pop(); return
        _copy.keys = None
    _reads.add(k)


# Hub keys traced per sub-key ('terrain.heights_m'): almost every step reads terrain heights while the imagery steps
# write terrain.imagery_*. '<key>.*' = the whole sub-map read (iterated / copied outside a reviewed site), '<key>.#' = its
# existence. tools/scene_dag_v1.py diffs and merges these keys per sub-key.
SPLIT = {'terrain', 'surroundings', 'ground_materials', 'surroundings.features'}  # dotted = nested sub-map
SCHEMA = 4


def _site(depth):
    f = sys._getframe(depth)
    return '%s:%d' % (os.path.basename(f.f_code.co_filename), f.f_lineno)


def _copy_site(depth, sites=None):
    f = sys._getframe(depth)
    return (os.path.basename(f.f_code.co_filename), linecache.getline(f.f_code.co_filename, f.f_lineno).strip()) in (sites or COPY_SITES)


class TracedScene(dict):
    _prefix = ''

    def _wrap(self, k, v):
        if self._prefix + str(k) in SPLIT and isinstance(v, dict) and not isinstance(v, TracedScene):
            v = TracedScene(v); v._prefix = self._prefix + str(k) + '.'; dict.__setitem__(self, k, v)
        return v

    def _key(self, k):
        if self._prefix + str(k) in SPLIT:
            _read(self._prefix + str(k) + '.#')
        else:
            _read(self._prefix + str(k))

    def __getitem__(self, k):
        self._key(k); return self._wrap(k, dict.__getitem__(self, k))

    def get(self, k, d=None):
        self._key(k)
        return self._wrap(k, dict.__getitem__(self, k)) if dict.__contains__(self, k) else d

    def __contains__(self, k):
        self._key(k); return dict.__contains__(self, k)

    def setdefault(self, k, d=None):
        self._key(k); return self._wrap(k, dict.setdefault(self, k, d))

    def pop(self, k, *d):
        self._key(k); return dict.pop(self, k, *d)

    def _all(self):
        if getattr(_quiet, 'on', False):
            return
        if self._prefix:
            _read(self._prefix + '*'); site = self._prefix + _site(3)
        else:
            _star[0] = True; site = _site(3)
        if len(_star_sites) < 12 and site not in _star_sites:
            _star_sites.append(site)

    def __iter__(self):
        self._all(); return dict.__iter__(self)

    def keys(self):
        if not self._prefix and _copy_site(2, FINGERPRINT_SITES):
            return dict.keys(self)
        if _copy_site(2):
            # the unpacking reads every key next, in this order (SPLIT keys are read under '<k>.#', see _key)
            _copy.keys = list(reversed([self._prefix + str(k) + ('.#' if self._prefix + str(k) in SPLIT else '') for k in dict.keys(self)]))
        else:
            self._all()
        return dict.keys(self)

    def items(self):
        self._all(); return dict.items(self)

    def values(self):
        self._all(); return dict.values(self)

    def _clone(self, d):
        c = TracedScene(d); c._prefix = self._prefix; return c

    def copy(self):
        return self._clone(dict.items(self))  # pass-through copy; its reads are traced

    def __deepcopy__(self, memo):
        # A deep copy passes every key through unchanged (not a read); reads of the copy are traced like the original.
        import copy
        return self._clone(copy.deepcopy(dict(dict.items(self)), memo))

    def __reduce__(self):  # pickled into worker processes as a plain dict (a sub-map: read whole)
        if self._prefix:
            _read(self._prefix + '*')
        return (dict, (dict(dict.items(self)),))


def _note_whole(v, depth=0):
    """json.dumps of a SPLIT sub-map (hashing / copying it) reads all of it; a whole scene dumped is the output write."""
    if isinstance(v, TracedScene):
        if v._prefix:
            _read(v._prefix + '*')
        return
    if depth < 2 and isinstance(v, dict):
        for x in dict.values(v):
            _note_whole(x, depth + 1)
    elif depth < 2 and isinstance(v, (list, tuple)):
        for x in v[:64]:
            _note_whole(x, depth + 1)


def _hook(obj):
    return TracedScene(obj) if 'origin' in obj and 'roads' in obj else obj


def install():
    import json as _j
    loads, load, dumps, dump = _j.loads, _j.load, _j.dumps, _j.dump

    def _loads(s, *a, **k):
        if 'object_hook' in k or 'object_pairs_hook' in k or 'cls' in k:
            return loads(s, *a, **k)
        v = loads(s, *a, **k)
        return TracedScene(v) if isinstance(v, dict) and 'origin' in v and 'roads' in v else v

    def _load(fp, *a, **k):
        return _loads(fp.read(), *a, **k)

    def _quietly(f, note=False):
        def g(*a, **k):
            if note and a and not getattr(_quiet, 'on', False):
                _note_whole(a[0])
            prev = getattr(_quiet, 'on', False); _quiet.on = True
            try:
                return f(*a, **k)
            finally:
                _quiet.on = prev
        return g
    _j.loads, _j.load, _j.dumps, _j.dump = _loads, _load, _quietly(dumps, True), _quietly(dump, True)
    import importlib
    for name in ('grade_roads', 'buildings_v5'):  # render_terrain copies terrain: hand back a traced copy (its reads count)
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue

        def render_terrain(scene, original=module.render_terrain):
            out = original(scene)
            src = dict.get(scene, 'terrain') if isinstance(scene, dict) else None
            if isinstance(src, TracedScene) and isinstance(out, dict) and not isinstance(out, TracedScene):
                c = TracedScene(out); c._prefix = src._prefix; return c
            return out
        module.render_terrain = render_terrain
    try:  # change-detection fingerprints of whole scenes are not data reads; hashes of named keys (cache keys) are
        import scene_io_v1
        quiet_hashes = _quietly(scene_io_v1.key_hashes)

        def key_hashes(scene, keys=None):
            if keys is not None and isinstance(scene, TracedScene) and not scene._prefix and not getattr(_quiet, 'on', False)                     and set(keys) != set(dict.keys(scene)):  # all keys = a whole-scene change fingerprint
                for k in keys:
                    _read(k + '.*' if k in SPLIT else k)
            return quiet_hashes(scene, keys)
        scene_io_v1.key_hashes = key_hashes
    except ImportError:
        pass


_files = {'r': set(), 'w': set()}
_DATA = os.path.normcase(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
_SKIP = tuple(os.path.normcase(os.path.join(_DATA, d)) for d in ('cache',))


def install_files():
    """Record data/ files the tool opens (python-level open only; GDAL / C-level IO is not seen), minus caches."""
    import builtins
    import io
    real = builtins.open

    def traced(file, mode='r', *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)):
            try:
                p = os.path.normcase(os.path.abspath(os.fsdecode(file)))
                if p.startswith(_DATA) and not p.startswith(_SKIP):
                    _files['w' if any(c in mode for c in 'wax+') else 'r'].add(os.path.relpath(p, os.path.dirname(_DATA)).replace('\\', '/'))
            except (TypeError, ValueError):
                pass
        return real(file, mode, *a, **k)
    builtins.open = io.open = traced


SHIMS = ('perf_shim_v1.py', 'terrain_cache_shim_v1.py')


def _tool_name(tool, args):
    name = os.path.basename(tool)
    return os.path.basename(args[0]) if name in SHIMS and args else name


def main():
    out, tool, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    install(); install_files()

    def report():
        try:
            with open(out, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'tool': _tool_name(tool, args), 'step': os.environ.get('TT_TRACE_STEP'), 'args': args, 'reads': sorted(map(str, _reads)), 'star': _star[0], 'star_sites': _star_sites, 'schema': SCHEMA,
                                     'files_read': sorted(_files['r']), 'files_written': sorted(_files['w'])}) + '\n')
        except OSError:
            pass
    atexit.register(report)
    sys.argv = [tool, *args]; sys.path.insert(0, os.path.dirname(os.path.abspath(tool)))
    runpy.run_path(tool, run_name='__main__')


if __name__ == '__main__':
    main()
