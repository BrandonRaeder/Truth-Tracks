"""MIT. Run a linear chain of scene tools as a dependency graph (same results, overlapping independent steps).

Every scene tool reads the scene JSON, changes some top-level keys and writes it back, so the chain was strictly serial.
Here each step runs on its own copy of the scene as it stands after all the steps it depends on (snapshot isolation),
and only the top-level keys it changed are merged back. Step B waits for an earlier step A when
  * A writes (or removes) a key that B reads or writes,
  * A writes a data/ file that B reads or writes, or B writes a file A reads (files are not snapshot-isolated),
  * both commands name the same path besides the scene (e.g. the provider catalog of tools/prepare_location.py),
  * either tool is unknown (never traced) or B reads the whole scene (iterates every key).
Reads and writes are learned from traced runs (tools/scene_trace_v1.py) into data/bench/scene_deps_v1.json (`learn`).
Every graph run is traced again and validated at each merge against what the serial chain would have shown the step;
a violation raises GraphViolation (the caller then runs the plain serial chain) and the new trace is learned.

Library: run_graph(steps, staging, log, status, timeout_for, ...)      CLI: learn <trace.jsonl ...> | plan <speedlog.json>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent  # this tool's own directory (benchmark snapshots run a frozen copy)
DEPS = ROOT / 'data/bench/scene_deps_v1.json'
TRACER = TOOLS / 'scene_trace_v1.py'
SHIM = TOOLS / 'perf_shim_v1.py'
IGNORE_FILES = ('data/scenes/',)  # the scene file itself (graph copies live there too)


# Reviewed corrections where the tracer must be conservative: `{**scene, ...}` reads every key as far as the tracer can
# tell, although the copy only feeds a function with known reads.
OVERRIDES = {
    # grade_roads.py:159 generate({**scene, 'terrain': ...}): generate_curb_faces.generate reads road_surfaces + terrain
    'grade_roads.py': {'star': False, 'reads': ['road_surfaces', 'terrain']},
    # location_imagery_v1.evidence_scene: out = dict(scene) only carries keys through; it reads origin / radius_m / name
    'prepare_inland_water_v2.py': {'star': False, 'reads': ['origin', 'radius_m', 'name', 'landcover_raster']},
    # urban_paving.py: ground_exclusions(dict(scene, buildings=[])) - prepare_surface_mask.ground_exclusions (+
    # pedestrian_surface_exclusions.ground_polygons) reads only these keys of the copy (buildings replaced by [])
    'prepare_urban_ground.py': {'star': False, 'reads': ['road_surfaces', 'roads', 'coastal_surface', 'landcover', 'coast', 'inland_water',
                                                         'pedestrian_ground_exclusions', 'origin']},
    # imagery_deghost_v1 pickles the whole scene into its ring worker processes (traced as whole sub-map reads). Reviewed:
    # the workers (_ring_job -> process with src / ext given) read terrain, origin, source (OSM paths), buildings,
    # water_surfaces, inland_water and landcover_raster - never surroundings (the ring specs are read in the parent).
    'imagery_deghost_v1.py': {'reads': ['terrain.*', 'origin', 'source', 'buildings', 'water_surfaces', 'inland_water', 'landcover_raster'],
                              'not_reads': ['surroundings.*', 'surroundings.features.*']},
}


def _reviewed(tool, reads):
    o = OVERRIDES.get(tool) or {}
    return (set(reads) | set(o.get('reads', []))) - set(o.get('not_reads', []))


def load_deps():
    deps = json.loads(DEPS.read_text(encoding='utf-8'))['tools'] if DEPS.exists() else {}
    for tool, o in OVERRIDES.items():
        if tool in deps:
            d = deps[tool] = dict(deps[tool])
            d['star'] = o.get('star', d['star']); d['reads'] = sorted(_reviewed(tool, d['reads']))
    return deps


def learn(traces, deps=None):
    """Fold traced runs into the dependency table (union of everything ever read / written per tool)."""
    deps = deps if deps is not None else load_deps()
    for path in traces:
        if not Path(path).exists():
            continue
        for line in open(path, encoding='utf-8'):
            try:
                r = json.loads(line) if line.strip() else None
            except ValueError:
                r = None
            if not r:
                continue
            d = deps.setdefault(r['tool'], {'reads': [], 'writes': [], 'files_read': [], 'files_written': [], 'star': False, 'runs': 0})
            schema = r.get('schema', 1)  # finer (newer schema) records replace the coarser knowledge of this tool
            if 'reads' in r and d.get('schema_reads', 1) < schema:
                # only the coarse names of split maps are replaced; other learned reads (data-dependent ones that this
                # run may not have exercised) are kept
                hub = lambda n: any(n == p or n.startswith(p + '.') for p in SPLIT)
                d.update(reads=[n for n in d['reads'] if not hub(n)], star=False, star_sites=[], schema_reads=schema)
            if 'writes' in r and d.get('schema_writes', 1) < schema:  # as for reads: data-dependent writes are kept
                hub = lambda n: any(n == p or n.startswith(p + '.') for p in SPLIT)
                d.update(writes=[n for n in d['writes'] if not hub(n)], schema_writes=schema)
            if 'reads' in r:
                d['reads'] = sorted(set(d['reads']) | set(r['reads'])); d['star'] = d['star'] or r['star']
                d['files_read'] = sorted(set(d['files_read']) | {f for f in r.get('files_read', []) if not f.startswith(IGNORE_FILES)})
                d['files_written'] = sorted(set(d['files_written']) | {f for f in r.get('files_written', []) if not f.startswith(IGNORE_FILES)})
                d['runs'] += 1
                if r.get('star_sites'):
                    d['star_sites'] = sorted(set(d.get('star_sites', [])) | set(r['star_sites']))
            if 'writes' in r:
                d['writes'] = sorted(set(d['writes']) | set(r.get('writes', [])) | set(r.get('removes', [])))
    DEPS.parent.mkdir(parents=True, exist_ok=True)
    DEPS.write_text(json.dumps({'note': 'Learned by tools/scene_dag_v1.py from traced builds; union over runs. Delete to start over.', 'tools': deps},
                               indent=1, sort_keys=True), encoding='utf-8')
    return deps


SPLIT = {'terrain', 'surroundings', 'ground_materials', 'surroundings.features'}  # traced per sub-key (scene_trace_v1.SPLIT)
SCHEMA = 4  # tools/scene_trace_v1.SCHEMA


def _path(name):
    """'surroundings.features.understory' -> ['surroundings', 'features', 'understory'] (split prefixes walked; the rest of
    the name is one key); '<prefix>.#' -> [..., '#']."""
    segs = name.split('.'); path = [segs[0]]; i = 1
    while '.'.join(path) in SPLIT and i < len(segs):
        path.append(segs[i]); i += 1
    if i < len(segs):
        path[-1] = '.'.join([path[-1], *segs[i:]])
    return path


def _get(data, path):
    for p in path:
        if not isinstance(data, dict) or p not in data:
            return False, None
        data = data[p]
    return True, data


def _norm(names):
    return {n + '.*' if n in SPLIT else n for n in names}  # schema-1 records named the whole hub key


def _match(a, b):
    return a == b or (a.endswith('.*') and b.startswith(a[:-1])) or (b.endswith('.*') and a.startswith(b[:-1]))


def overlap(writes, reads):
    """Does any written name touch any read name? 'terrain.*' covers every terrain sub-key."""
    w, r = _norm(writes), _norm(reads)
    if w & r:
        return True
    if not any(x.endswith('.*') for x in w | r):
        return False
    return any(_match(a, b) for a in w for b in r)


def _paths(command, staging):
    return {a for a in command[1:] if a != str(staging) and ('/' in a or '\\' in a) and not a.startswith('-')}


def _conflict(a, b, ca, cb, staging):
    """Must step b (later in the chain) wait for step a?"""
    if _paths(ca, staging) & _paths(cb, staging):
        return True
    if a is None or b is None or b['star']:
        return True
    if overlap(a['writes'], set(b['reads']) | set(b['writes'])):
        return True
    fa, fb = set(a['files_written']), set(b['files_read']) | set(b['files_written'])
    return bool(fa & fb) or bool(set(a['files_read']) & set(b['files_written']))


def plan(commands, staging='', deps=None):
    """predecessors[i]: earlier step indices step i waits for."""
    deps = deps if deps is not None else load_deps()
    info = [deps.get(c[0]) for c in commands]
    pred = [[j for j in range(i) if _conflict(info[j], info[i], commands[j], commands[i], staging)] for i in range(len(commands))]
    # Every step reads the scene file the first step creates (even one that only looks for absent keys).
    return [p if i == 0 or 0 in p else [0] + p for i, p in enumerate(pred)]


def launch_after(commands, deps=None):
    """after[i]: earlier steps that must have STARTED before step i starts: i will change something they read (or they
    read everything), and their snapshot must not contain it."""
    deps = deps if deps is not None else load_deps()
    info = [deps.get(c[0]) for c in commands]
    out = []
    for i, b in enumerate(info):
        wb = set(b['writes']) if b else None
        out.append([j for j, a in enumerate(info[:i]) if a is None or b is None or a['star'] or overlap(wb, set(a['reads']) | set(a['writes']))])
    return out


def critical_path(commands, seconds, deps=None):
    pred = plan(commands, '', deps); finish = []
    for i, s in enumerate(seconds):
        finish.append(max((finish[j] for j in pred[i]), default=0) + s)
    return max(finish, default=0), pred, finish


# ------------------------------------------------------------------------------------------------ execution
def _loads(b):
    try:
        import orjson
        return orjson.loads(b)
    except (ImportError, ValueError):
        return json.loads(b)


def _enc(v):
    """Exact JSON text of a value as the tools write it (json.dumps keeps NaN / Infinity, unlike orjson)."""
    return json.dumps(v, separators=(',', ':'))


def _h(text):
    return hashlib.sha256(text.encode()).digest()


def fingerprints(data, texts=None, prefix=''):
    """name -> hash: top-level keys, and for SPLIT (sub-)maps '<k>.#' (presence) plus '<k>.<sub>' per sub-key."""
    out = {}
    for k, v in data.items():
        name = prefix + k
        if name in SPLIT and isinstance(v, dict):
            out[name + '.#'] = b'present'
            out.update(fingerprints(v, None, name + '.'))
        else:
            out[name] = _h(texts[k] if not prefix and texts and k in texts else _enc(v))
    return out


def _same(name, result, base):
    """A key whose text changed but whose value did not (a tool that re-serialises with sorted keys) is not a change."""
    path = _path(name)
    if path[-1] == '#':
        return False
    (fo, old), (fn, new) = _get(base, path), _get(result, path)
    return fo and fn and old == new


class Scene:
    """The merged scene with the serialised text of every top-level key cached (copies are concatenations)."""

    def __init__(self, data=None):
        self.data = data or {}; self.text = {k: _enc(v) for k, v in self.data.items()}
        self.fp = fingerprints(self.data, self.text)

    def dump(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # the same text, as one binary write: each key's encoded bytes are cached while its text object is unchanged
        cache = self.__dict__.setdefault('_bin', {})
        parts = []
        for k, t in self.text.items():
            hit = cache.get(k)
            if hit is None or hit[0] is not t:
                hit = cache[k] = (t, (json.dumps(k) + ':' + t).encode('utf-8'))
            parts.append(hit[1])
        for k in [k for k in cache if k not in self.text]:
            del cache[k]
        with open(path, 'wb') as fh:
            fh.write(b'{' + b','.join(parts) + b'}')

    def _refresh(self, k):
        for n in [n for n in self.fp if n == k or n.startswith(k + '.')]:
            self.fp.pop(n)
        if k in self.data:
            self.text[k] = _enc(self.data[k]); self.fp.update(fingerprints({k: self.data[k]}, self.text))
        else:
            self.text.pop(k, None)

    def merge(self, result, names):
        """Copy the changed names (top-level keys, '<k>.#' whole SPLIT keys, '<k>.<sub>' sub-keys) from a step result."""
        touched, copied = set(), set()
        for n in names:
            path = _path(n)
            if path[-1] == '#':
                path = path[:-1]  # the whole (sub-)map
            k = path[0]; touched.add(k)
            parent = self.data
            for i, p in enumerate(path[:-1]):  # copy-on-write: running steps keep the maps they were launched with
                if not isinstance(parent.get(p), dict):
                    found, value = _get(result, path[:i + 1])
                    if not found or not isinstance(value, dict):  # no map on either side: the value at this level
                        path = path[:i + 1]; break
                    parent[p] = {}; copied.add(tuple(path[:i + 1]))  # a map the step created: its keys follow
                elif tuple(path[:i + 1]) not in copied:
                    parent[p] = dict(parent[p]); copied.add(tuple(path[:i + 1]))
                parent = parent[p]
            found, value = _get(result, path)
            if found:
                parent[path[-1]] = value
            else:
                parent.pop(path[-1], None)
        for k in touched:
            self._refresh(k)


class GraphViolation(RuntimeError):
    pass


def _reads_of(trace, step):
    keys, star = set(), False
    if trace.exists():
        for line in open(trace, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                if r.get('step') == str(step):
                    keys |= set(r.get('reads', [])); star = star or r.get('star', False)
    return keys, star


TYPICAL = Path(__file__).resolve().parents[1] / 'data/bench/step_seconds_v1.json'


def _progress_writer(commands, labels):
    """TT_PROGRESS_FILE: the build's progress as JSON about once a second - steps done / total, and a fraction weighted
    by each step's typical duration (data/bench/step_seconds_v1.json; a running step counts up to 90 % of its typical
    time), plus the running steps' labels. Read by tools/demo_location_v1.py for the demo's loading view."""
    path = os.environ.get('TT_PROGRESS_FILE')
    if not path:
        return lambda *a, **k: None
    try:
        typ = json.loads(TYPICAL.read_text(encoding='utf-8'))['seconds']
    except (OSError, ValueError, KeyError):
        typ = {}
    w = [max(1.0, float(typ.get(c[0], 5.0))) for c in commands]; total = sum(w); last = [0.0]

    def write(done, running, force=False):
        now = time.time()
        if not force and now - last[0] < 1:
            return
        last[0] = now
        frac = (sum(w[i] for i in done) + sum(min(now - t0, .9 * w[i]) for i, t0 in running.items())) / total
        doc = {'done': len(done), 'total': len(commands), 'fraction': round(min(1.0, frac), 4),
               'running': [labels[i] for i in sorted(running)], 'updated_unix_s': now}
        tmp = path + '.tmp'
        try:
            Path(tmp).write_text(json.dumps(doc), encoding='utf-8'); os.replace(tmp, path)
        except OSError:
            pass
    return write


def run_graph(steps, staging, log, status, timeout_for, workers=None, speed=None, group='location', priority=None, not_star=()):
    """steps: [(message, command)] of the serial chain (command[0] = tool name under tools/, the staging path among the
    args). Writes the merged scene to `staging`. RuntimeError(message + ' failed; ...') like the serial loop."""
    staging = Path(staging); deps = load_deps(); commands = [c for _, c in steps]
    for t in not_star:  # the caller knows this tool's whole-scene read cannot happen in this chain (see prepare_location)
        if t in deps:
            deps[t] = dict(deps[t], star=False)
    pred = plan(commands, staging, deps); after = launch_after(commands, deps)
    workers = workers or int(os.environ.get('TT_GRAPH_WORKERS', '10'))
    scene = Scene(_loads(staging.read_bytes()) if staging.exists() and staging.stat().st_size else {})
    for old in staging.parent.glob('.graph_' + staging.stem + '*'):  # leftovers of earlier runs (best effort: files may be locked)
        shutil.rmtree(old, ignore_errors=True)
    work = staging.parent / ('.graph_%s_%d_%d' % (staging.stem, os.getpid(), int(time.time()))); work.mkdir(parents=True)
    def trace_of(i):  # one trace file per step: concurrent appends to a shared file can interleave
        return work / str(i) / 'trace.jsonl'
    pending, running, done, started = list(range(len(steps))), {}, {}, set()
    progress = _progress_writer(commands, [m for m, _ in steps])
    order = sorted(pending, key=lambda i: (-(priority or {}).get(i, 0), i))

    def launch(i):
        message, command = steps[i]
        copy = work / str(i) / staging.name
        if adopt(i, copy):
            return
        if scene.text:
            scene.dump(copy)
        else:
            copy.parent.mkdir(parents=True, exist_ok=True)
        args = [str(copy) if a == str(staging) else a for a in command[1:]]
        out = open(work / str(i) / 'log.txt', 'w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, str(TRACER), str(trace_of(i)), str(SHIM), str(TOOLS / command[0]), *args], cwd=ROOT,
                             stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, TT_TRACE_STEP=str(i)),
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        running[i] = dict(p=p, out=out, copy=copy, t0=time.time(), base=dict(scene.fp), data=dict(scene.data), seen=set(done))
        names = [steps[j][1][0] for j in running]
        status('preparing', message if len(names) == 1 else '%s (+%d running in parallel)' % (message, len(names) - 1))

    def finish(i, r):
        r['out'].close(); t1 = time.time()
        message, command = steps[i]
        log.write('\n==== %s (%s) exit %s after %.1f s\n' % (message, command[0], r['p'].returncode, t1 - r['t0']))
        log.write((work / str(i) / 'log.txt').read_text(encoding='utf-8', errors='replace')); log.flush()
        if speed:
            speed.record({'step': command[0], 'label': message, 'group': group, 'pid': r['p'].pid, 'exit': r['p'].returncode,
                          't0_unix': r['t0'], 't1_unix': t1, 'start_s': round(r['t0'] - speed.t0, 2), 'seconds': round(t1 - r['t0'], 2)})
        if r['p'].returncode:
            raise RuntimeError(message + ' failed; see ' + str(log.name if hasattr(log, 'name') else work / str(i) / 'log.txt'))
        result = _loads(r['copy'].read_bytes()) if r['copy'].exists() and r['copy'].stat().st_size else {}
        now = fingerprints(result)
        if r.get('adopted'):  # a speculative run's output: only the keys that run itself changed
            changed, removed = r['adopted']
        else:
            changed = [n for n, h in now.items() if h != r['base'].get(n) and not _same(n, result, r['data'])]
            removed = [n for n in r['base'] if n not in now]
        keys, star = _reads_of(trace_of(i), i)
        if command[0] in OVERRIDES:  # reviewed whole-scene copies (see OVERRIDES)
            star = OVERRIDES[command[0]].get('star', star); keys = _reviewed(command[0], keys)
        me = dict(changed=set(changed) | set(removed), touched=keys | set(changed) | set(removed), star=star, seen=r['seen'])

        def hits(writer, reader):
            return reader['star'] or overlap(writer['changed'], reader['touched'])

        def why(writer, reader):
            return 'reader reads everything' if reader['star'] else sorted(n for n in _norm(writer['changed']) if any(_match(n, r) for r in _norm(reader['touched'])))[:8]
        # the write half of the dependency table, recorded before the checks: a violation found while checking this step
        # must still teach the table what it wrote (else every such build repeats the violation and runs serially)
        with open(trace_of(i), 'a', encoding='utf-8') as fh:
            fh.write(json.dumps({'tool': command[0], 'step': str(i), 'writes': sorted(changed), 'removes': sorted(removed), 'schema': SCHEMA}) + '\n')
        # Serial semantics: every step sees exactly the merges of the steps before it in the chain.
        for j, d in done.items():
            if j < i and j not in me['seen'] and hits(d, me):      # an earlier step's change this step did not see
                raise GraphViolation('%s (step %d) missed changes of %s (step %d): %s' % (command[0], i, steps[j][1][0], j, why(d, me)))
            if j > i and j in me['seen'] and hits(d, me):          # a later step's change this step did see
                raise GraphViolation('%s (step %d) saw changes of the later %s (step %d): %s' % (command[0], i, steps[j][1][0], j, why(d, me)))
            if j > i and i not in d['seen'] and hits(me, d):       # a later, finished step missed this step's change
                raise GraphViolation('%s (step %d) missed changes of %s (step %d): %s' % (steps[j][1][0], j, command[0], i, why(me, d)))
        scene.merge(result, changed + removed)
        done[i] = me; done_t1[i] = t1

    # Speculative cache warming (SPECULATE): a network-bound step also runs early on the scene as it stands once its
    # `after` steps merged (or on another speculative run's output scene). Its scene output is discarded; its downloads
    # land in the persistent caches, so the real step (which waits for its speculative run) finds them.
    tool_index = {c[0]: i for i, c in enumerate(commands)}
    # (r26 also held a warm-up back until every earlier writer of a key it reads had finished, so that its result could be
    # adopted. That cost more than it saved: a surroundings warm-up then became ready together with the real step and never
    # ran, and the network-bound surroundings / context features moved onto the critical path - Littleton 637 -> 820 s.
    # Warm-ups start early to fill the caches; adoption is a bonus.)
    specs, spec_done, spec_files, done_t1, spec_meta = {}, {}, set(), {}, {}

    class _Adopted:
        returncode, pid = 0, 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def adopt(i, copy):
        """Use the finished speculative run of this step instead of running it again when that run's result is the one
        the step would compute now: same command, every key the run read (its trace) has the same fingerprint in the
        merged scene as in the run's input, and no step merged since the run started wrote a file the run read."""
        name = commands[i][0]; meta = spec_meta.get(name)
        if not meta or not spec_done.get(name) or not spec_done[name].exists() or os.environ.get('TT_ADOPT_SPECULATIVE', '1') == '0':
            return False
        rec = [json.loads(l) for l in open(meta['trace'], encoding='utf-8') if l.strip()] if meta['trace'].exists() else []
        rec = [r for r in rec if 'reads' in r]

        def reject(why):  # the graph log says why a finished warm-up was not used (its step runs again)
            log.write('%snot adopting the speculative run of %s: %s%s' % (chr(10), name, why, chr(10))); log.flush()
            return False
        if len(rec) != 1 or rec[0].get('star'):
            return reject('no single complete trace')
        reads, files = set(rec[0]['reads']), set(rec[0].get('files_read', []))
        if name in OVERRIDES:
            reads = _reviewed(name, reads)
        old, now = meta['in_fp'], scene.fp
        for n in reads:
            if n.endswith('.*'):
                k = n[:-1]
                a_, b_ = ({m: h for m, h in fp.items() if m.startswith(k)} for fp in (old, now))
                if a_ != b_:
                    return reject('read %s changed (%s)' % (n, ', '.join(sorted(m for m in set(a_) | set(b_) if a_.get(m) != b_.get(m))[:6])))
            elif n in SPLIT:
                a_, b_ = ({m: h for m, h in fp.items() if m == n or m.startswith(n + '.')} for fp in (old, now))
                if a_ != b_:
                    return reject('read %s changed (%s)' % (n, ', '.join(sorted(m for m in set(a_) | set(b_) if a_.get(m) != b_.get(m))[:6])))
            elif old.get(n) != now.get(n):
                return reject('read %s changed' % n)
        for j, t1 in done_t1.items():
            if t1 >= meta['t0'] and files & _files_written(trace_of(j)):
                return reject('step %s wrote %s after the run started' % (commands[j][0], ', '.join(sorted(files & _files_written(trace_of(j)))[:3])))
        result = _loads(spec_done[name].read_bytes())
        out_fp = fingerprints(result)
        changed = [n for n, h in out_fp.items() if h != old.get(n)]
        removed = [n for n in old if n not in out_fp]
        copy.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(spec_done[name], copy)
        with open(trace_of(i), 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(rec[0], step=str(i))) + chr(10))
        (work / str(i) / 'log.txt').write_text('adopted the speculative run of %s (same inputs)%s' % (name, chr(10)), encoding='utf-8')
        running[i] = dict(p=_Adopted(), out=open(work / str(i) / 'log.txt', 'a', encoding='utf-8'), copy=copy, t0=time.time(),
                          base=dict(scene.fp), data=dict(scene.data), seen=set(done), adopted=(changed, removed))
        return True

    def spec_ready(sp):
        if sp['tool'] not in tool_index and not sp.get('script'):
            return False
        if sp.get('needs'):  # a warm-up for a step (with an option) that this chain does not run warms nothing
            tool, arg = sp['needs']
            if tool not in tool_index or (arg and arg not in commands[tool_index[tool]]):
                return False
        if sp['tool'] in tool_index and tool_index[sp['tool']] in started:
            return False
        if sp.get('args_from') and sp['args_from'] not in tool_index:
            return False
        if any(b in tool_index and tool_index[b] in started for b in sp.get('blocks', ())):
            return False  # too late to help the step it warms
        after_list = sp['after']
        if sp.get('after_conus') and 'origin' in scene.data:
            from global_rasters import conus
            if conus(scene.data['origin']['latitude'], scene.data['origin']['longitude']):
                after_list = sp['after_conus']
        need = [tool_index[t] for t in after_list if t in tool_index]
        if after_list and not need:
            return False  # none of its anchor steps is in this chain (e.g. the V3 graph): it would warm nothing here
        # after_specs: other warm-ups that must finish first (Overpass serves ~2 queries per IP: the critical one first)
        return all(j in done for j in need) and (not sp.get('input') or sp['input'] in spec_done) and             all(o in spec_done for o in sp.get('after_specs', ()) if any(x['tool'] == o for x in SPECULATE))

    def spec_launch(sp):
        name = sp['tool']; d = work / ('spec_' + name); d.mkdir(parents=True, exist_ok=True)
        copy = d / staging.name
        in_fp = None
        if sp.get('input') and spec_done.get(sp['input']) and spec_done[sp['input']].exists() and sp.get('overlay'):
            # the merged scene as it stands, plus the keys only the earlier speculative run produced (e.g. its surroundings)
            extra = _loads(spec_done[sp['input']].read_bytes())
            merged = Scene(dict(scene.data))
            for k, v in extra.items():
                if k not in merged.data:
                    merged.data[k] = v; merged.text[k] = _enc(v)
            merged.dump(copy); in_fp = fingerprints(merged.data)
        elif sp.get('input') and spec_done.get(sp['input']) and spec_done[sp['input']].exists():
            shutil.copyfile(spec_done[sp['input']], copy); in_fp = fingerprints(_loads(copy.read_bytes()))
        else:
            scene.dump(copy); in_fp = dict(scene.fp)
        if not sp.get('script'):
            spec_meta[name] = dict(in_fp=in_fp, t0=time.time(), trace=d / 'trace.jsonl')
        if sp.get('script'):
            argv = [str(TOOLS / sp['script']), str(copy)]
            if sp.get('args_from') in tool_index:  # the real step's options (scene / output paths dropped)
                src, skip = commands[tool_index[sp['args_from']]][1:], False
                for x in src:
                    if skip or x == str(staging):
                        skip = False; continue
                    if x in ('--scene', '--output-scene', '--output'):
                        skip = True; continue
                    argv.append(x)
            argv += sp.get('extra_args', [])
        else:
            command = commands[tool_index[name]]
            argv = [str(TOOLS / name), *[str(copy) if a == str(staging) else a for a in command[1:]]]
        out = open(d / 'log.txt', 'w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, str(TRACER), str(d / 'trace.jsonl'), str(SHIM), *argv], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                             env=dict(os.environ, TT_TRACE_STEP='spec:' + name, TT_SPECULATIVE='1'), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        specs[name] = dict(p=p, out=out, copy=copy, t0=time.time())

    def spec_poll():
        for name, r in list(specs.items()):
            if r['p'].poll() is None and time.time() - r['t0'] > 3600:
                r['p'].kill(); r['p'].wait()
            if r['p'].poll() is not None:
                r['out'].close(); specs.pop(name); spec_done[name] = r['copy'] if r['p'].returncode == 0 else None
                log.write('%s==== speculative %s exit %s after %.1f s%s' % (chr(10), name, r['p'].returncode, time.time() - r['t0'], chr(10)))
                log.write((work / ('spec_' + name) / 'log.txt').read_text(encoding='utf-8', errors='replace')[-6000:]); log.flush()
                sp_def = next((x for x in SPECULATE if x['tool'] == name), {})
                fatal = sp_def.get('fatal_for')
                if r['p'].returncode == 3 and fatal in tool_index and tool_index[fatal] not in done:
                    log.write('%sthe warm-up %s showed %s cannot succeed with these inputs%s' % (chr(10), name, fatal, chr(10))); log.flush()
                    raise RuntimeError(steps[tool_index[fatal]][0] + ' failed; see ' + str(log.name if hasattr(log, 'name') else work / ('spec_' + name) / 'log.txt'))
                if speed:
                    speed.record({'step': name, 'label': 'speculative cache warm-up (exit %s)' % r['p'].returncode, 'group': group + '-speculative',
                                  'pid': r['p'].pid, 'exit': r['p'].returncode, 't0_unix': r['t0'], 't1_unix': time.time(),
                                  'start_s': round(r['t0'] - speed.t0, 2), 'seconds': round(time.time() - r['t0'], 2)})
        for sp in SPECULATE if os.environ.get('TT_SPECULATE', '1') != '0' else []:
            if sp['tool'] not in specs and sp['tool'] not in spec_done and spec_ready(sp):
                spec_launch(sp)

    try:
        while pending or running:
            spec_poll()
            for i in list(order):
                if len(running) >= workers:
                    break
                if commands[i][0] in specs or any(commands[i][0] in sp.get('blocks', ()) for sp in SPECULATE if sp['tool'] in specs):
                    continue  # its speculative run is still warming the caches
                if i in pending and all(j in done for j in pred[i]) and all(j in started for j in after[i]):
                    pending.remove(i); order.remove(i); started.add(i); launch(i)
            for i, r in list(running.items()):
                if r['p'].poll() is None and time.time() - r['t0'] > timeout_for(steps[i][1][0]):
                    r['p'].kill(); r['p'].wait()
                if r['p'].poll() is not None:
                    running.pop(i); finish(i, r)
            progress(done, {i: r['t0'] for i, r in running.items()})
            if running:
                time.sleep(.02)
        progress(done, {}, force=True)
    finally:
        for r in list(running.values()) + list(specs.values()):
            if r['p'].poll() is None:
                r['p'].kill(); r['p'].wait()
            r['out'].close()
        step_traces = [p for p in work.glob('*/trace.jsonl') if not p.parent.name.startswith('spec_')]
        learn(step_traces, load_deps())
        _drop_speculative_files(list(work.glob('spec_*/trace.jsonl')), step_traces)
        if sys.exc_info()[0] is not None:  # failed build: keep the step logs, drop the scene copies
            for d in work.glob('*'):
                if d.is_dir():
                    (d / staging.name).unlink(missing_ok=True)
    tmp = staging.with_suffix('.graph.tmp'); scene.dump(tmp); os.replace(tmp, staging)
    shutil.rmtree(work, ignore_errors=True)


def _files_written(path):
    out = set()
    if path.exists():
        for line in open(path, encoding='utf-8'):
            try:
                out |= set(json.loads(line).get('files_written', [])) if line.strip() else set()
            except ValueError:
                pass
    return out


def _drop_speculative_files(spec_traces, traces):
    """Delete data/ files only the speculative runs wrote (e.g. surroundings folders keyed by their partial scene)."""
    spec = set().union(*map(_files_written, spec_traces)) if spec_traces else set()
    real = set().union(*map(_files_written, traces)) if traces else set()
    for f in sorted(spec - real):
        if f.startswith('data/') and not f.startswith(IGNORE_FILES):
            p = ROOT / f
            p.unlink(missing_ok=True)
            try:
                p.parent.rmdir()  # only when empty
            except OSError:
                pass


# Network-bound steps warmed early (tools/prepare_location.py chain). `after`: chain steps that must have merged (steps
# absent from the chain are ignored); `input`: run on that speculative run's output scene instead of the merged one;
# `script`: run this helper instead of the tool itself.
SPECULATE = [
    {'tool': 'prepare_best_imagery.py', 'after': ['inspect_sources.py', 'prepare_rasters.py']},
    # the surrounding-buildings OSM extract only needs the origin: fetch it right after the first step
    {'tool': 'context_osm', 'script': 'context_osm_prefetch_v1.py', 'args_from': 'prepare_context_features_v2.py', 'after': ['prepare_scene.py'],
     'blocks': ['prepare_context_features_v2.py']},
    # the Overpass queries of the late massing (V3 chain) / industrial (post) steps: origin, radius and core footprints
    {'tool': 'post_osm', 'script': 'post_osm_prefetch_v1.py', 'args_from': 'prepare_context_features_v2.py', 'after': ['prepare_scene.py'],
     'after_specs': ['context_osm']},
    {'tool': 'post_osm_ring', 'script': 'post_osm_prefetch_v1.py', 'args_from': 'prepare_context_features_v2.py', 'extra_args': ['--ring-only'],
     'after': ['prepare_context_features_v2.py'], 'after_specs': ['prepare_urban_ground.py']},
    # (tools/surroundings_prefetch_v1.py warmed the distant ring's downloads concurrently: on a saturated link it only
    # duplicated the speculative surroundings run's transfers - r9 - so it is not scheduled)
    # CONUS keeps its regional rasters (location_imagery / location_elevation do not change the ring requests): start early
    # the horizon mosaic of the surroundings step, right after the imagery season is chosen: warms its source blocks, and
    # when the ranked dates cannot cover the ring (exit 3; tools/context_imagery_prefetch_v1.py) the attempt fails now with
    # the surroundings step's own failure instead of ~10 minutes later (the demo then tries its smaller ring)
    {'tool': 'context_imagery', 'script': 'context_imagery_prefetch_v1.py', 'args_from': 'prepare_surroundings_v2.py',
     'after': ['location_imagery_v1.py'], 'fatal_for': 'prepare_surroundings_v2.py'},
    {'tool': 'prepare_surroundings_v2.py', 'after': ['prepare_rasters.py', 'location_imagery_v1.py', 'location_elevation_v1.py', 'prepare_ecology.py'],
     'after_conus': ['prepare_rasters.py', 'prepare_ecology.py']},
    {'tool': 'prepare_best_context.py', 'after': ['prepare_rasters.py'], 'input': 'prepare_surroundings_v2.py'},
    {'tool': 'prepare_context_features_v2.py', 'after': ['generate_building_details.py', 'location_imagery_v1.py', 'prepare_ecology.py'],
     'input': 'prepare_best_context.py', 'overlay': True, 'after_conus': ['generate_building_details.py', 'prepare_ecology.py']},
    # its Overpass paving extent is the union of the core and the context ground extents: only once context ground merged
    # is the request the real step's own (earlier, it warmed a URL the real step never asks for)
    {'tool': 'prepare_urban_ground.py', 'after': ['generate_building_details.py', 'prepare_context_ground.py']},
    {'tool': 'deghost_owl_core', 'script': 'deghost_prefetch_v1.py', 'needs': ('imagery_deghost_v1.py', None), 'after': ['prepare_best_imagery.py', 'location_imagery_v1.py'],
     'blocks': ['imagery_deghost_v1.py']},
    # the rings' Overpass extract (a large query on a 2-slot server) needs only the largest ring extent: the distant ring
    # (prepare_surroundings_v2) bounds the feature collar, so the request is the de-ghosting step's own from then on
    # OWL on the distant ring's seam collar (exists once the real surroundings step merged): not blocking - de-ghosting
    # waits on its lock only if it gets there first (tools/deghost_prefetch_v1.py --only)
    {'tool': 'deghost_owl_collar', 'script': 'deghost_prefetch_v1.py', 'extra_args': ['--only', 'collar'], 'after': ['prepare_surroundings_v2.py'],
     'needs': ('imagery_deghost_v1.py', '--rings')},
    {'tool': 'deghost_ring_osm', 'script': 'deghost_prefetch_v1.py', 'extra_args': ['--osm-only'], 'needs': ('imagery_deghost_v1.py', '--rings'), 'after': ['prepare_best_imagery.py'],
     'input': 'prepare_surroundings_v2.py', 'blocks': ['imagery_deghost_v1.py'], 'after_specs': ['context_osm']},
    # (OWL on the ring / collar images ahead of de-ghosting: the feature collar exists only after the real context
    # features step and needs ~140 s of GPU; blocking de-ghosting on it delayed the step - r9. The de-ghosting ring
    # worker runs it itself, concurrently with the core image.)
]


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'learn':
        print(len(learn([Path(p) for p in sys.argv[2:]])), 'tools')
    elif cmd == 'plan':
        doc = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
        steps = [s for s in doc['steps'] if s.get('group') == (sys.argv[3] if len(sys.argv) > 3 else 'location')]
        cp, pred, fin = critical_path([[s['step']] for s in steps], [s['seconds'] for s in steps])
        for s, p, f in zip(steps, pred, fin):
            print('%-34s %7.1f  finish %7.1f  after %s' % (s['step'], s['seconds'], f, ','.join(steps[j]['step'][:16] for j in p[-3:])))
        print('serial %.0f s  critical path %.0f s' % (sum(s['seconds'] for s in steps), cp))
