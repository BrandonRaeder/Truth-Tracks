"""MIT. Run a scene tool with performance patches (identical results; the tool file itself is not edited).

    python tools/perf_shim_v1.py tools/<tool>.py <args ...>

Many generators are hash-locked (their own sha256 is recorded in their outputs and asserted by validators), so faster
code for them is substituted in-process instead of edited, as tools/terrain_cache_shim_v1.py does: library patches from
tools/perf_patches_v1.py are applied first, then the tool's module body runs with __name__ == '__main__' except its
`if __name__ == '__main__':` blocks, tool-level patches replace functions in that namespace, and finally the main blocks
run. __file__ is the tool's own path, so every recorded generator hash is unchanged. TT_PERF_SHIM=0 runs tools plainly.
"""
import ast
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _is_main_guard(node):
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == '__name__' and len(t.comparators) == 1
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value == '__main__')


def _record_stats(tool, t0):
    """TT_STEP_STATS: append this step's own process resources (tools/speedlog_v1.py joins them to the step timings)."""
    import atexit
    import json
    import time
    path = os.environ.get('TT_STEP_STATS')
    if not path:
        return

    def write():
        try:
            import psutil
            p = psutil.Process(); ct = p.cpu_times(); io = p.io_counters(); mem = p.memory_info()
            rec = {'tool': os.path.basename(tool), 'step': os.environ.get('TT_TRACE_STEP'), 'start_unix': t0, 'end_unix': time.time(),
                   'cpu_s': round(ct.user + ct.system, 2), 'io_read_mb': round(io.read_bytes / 1e6, 1), 'io_write_mb': round(io.write_bytes / 1e6, 1),
                   'peak_rss_mb': round(getattr(mem, 'peak_wset', mem.rss) / 1e6), 'threads': p.num_threads()}
            try:
                import range_cache_v1
                rec['range_download_mb'] = round(sum(s.downloaded for s in range_cache_v1._sources.values()) / 1e6, 1)
            except Exception:
                pass
            with open(path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec) + chr(10))
        except Exception:
            pass
    atexit.register(write)


class _SnapshotFinder:
    """Run from a benchmark snapshot (<repo>/.bench_tools_<rev>, tools/bench_scene_gen_v1.py): many tools put
    <repo>/tools on sys.path themselves (ROOT / 'tools'), which made a running benchmark import live, possibly half-edited
    modules. Every module that exists in the snapshot runs the snapshot's code, but keeps its tools/ path as __file__:
    producers record that path in their outputs and validators require it (roof surfaces: 'tools/...')."""
    def __init__(self, snap):
        self.snap = snap

    def find_spec(self, name, path=None, target=None):
        if '.' in name:
            return None
        f = self.snap / (name + '.py')
        if not f.is_file():
            return None
        live = ROOT / 'tools' / (name + '.py')
        if not live.is_file():
            return importlib.util.spec_from_file_location(name, f)
        import importlib.machinery
        return importlib.util.spec_from_file_location(name, live, loader=importlib.machinery.SourceFileLoader(name, str(f)))


def run(tool, args):
    import time
    here = Path(__file__).resolve().parent
    if here != ROOT / 'tools' and here.name.startswith('.bench_tools_'):
        sys.meta_path.insert(0, _SnapshotFinder(here))
    _record_stats(tool, time.time())
    tool = os.path.abspath(tool)
    sys.argv = [tool, *args]
    sys.path.insert(0, os.path.dirname(tool))
    if os.environ.get('TT_PERF_SHIM', '1') == '0':
        import runpy
        runpy.run_path(tool, run_name='__main__'); return
    import perf_patches_v1
    perf_patches_v1.patch_libraries()
    source = Path(tool).read_text(encoding='utf-8')
    tree = ast.parse(source, filename=tool)
    body = [n for n in tree.body if not _is_main_guard(n)]
    mains = [n for n in tree.body if _is_main_guard(n)]
    module = type(sys)('__main__'); module.__file__ = tool; module.__builtins__ = __builtins__
    ns = module.__dict__
    sys.modules['__main__'] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), tool, 'exec'), ns)
    perf_patches_v1.patch_late()
    perf_patches_v1.patch_tool(Path(tool).name, ns)
    for m in mains:
        exec(compile(ast.Module(body=m.body, type_ignores=[]), tool, 'exec'), ns)



if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:])
