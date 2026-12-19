"""MIT. Scene-generation speed log: per-step wall time and the resource that bounds each step.

Library (used by tools/prepare_location.py, tools/run_location_v3_chain.py, tools/demo_location_v1.py, tools/scene_build_v1.py):
    log = SpeedLog.from_env()                      # TT_SPEEDLOG=<json path>; None when unset
    with log.step('prepare_scene.py', 'Fetching OpenStreetMap geometry'): run(...)
Each step records start offset / duration; a build-wide monitor process samples the system every 0.5 s (psutil +
nvidia-smi) and fold() gives each step its mean / peak CPU (in cores), disk read / write MB, network receive MB, mean
GPU utilisation and a bound-by label:
    network | cpu-1 (one core saturated) | cpu-N (several cores) | disk | gpu | wait (nothing busy: latency / sleeps)
Several processes may append to the same log (steps run in parallel): every record is a line in <path>.jsonl and
finish() folds them into <path> (the revision document the Speed Log page reads, $TT_WORK_ROOT/Saved/Runs/_speedlog).

CLI: python tools/speedlog_v1.py fold <log.json> [--revision R --location L --cache cold|warm]
     python tools/speedlog_v1.py table <log.json>
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEEDLOG_DIR = Path(str(WORK_ROOT / 'Saved/Runs/_speedlog'))


class Sampler:
    """System-wide 0.5 s samples: (t, cpu_cores, disk_read_B, disk_write_B, net_recv_B, gpu_util %)."""

    def __init__(self, period=.5):
        import psutil
        self.psutil, self.period, self.samples, self._stop = psutil, period, [], threading.Event()
        self.cores = psutil.cpu_count()
        self._gpu = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start(); return self

    def _gpu_util(self):
        # nvidia-smi in a background loop: one long-lived process instead of one per sample
        if self._gpu is None:
            try:
                self._gpu = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits', '-lms', '500'],
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self._gpu_last = 0.
                threading.Thread(target=self._gpu_reader, daemon=True).start()
            except OSError:
                self._gpu = False
        return getattr(self, '_gpu_last', 0.)

    def _gpu_reader(self):
        for line in self._gpu.stdout:
            try:
                self._gpu_last = float(line.strip())
            except ValueError:
                pass

    def _run(self):
        ps = self.psutil; ps.cpu_percent(None)
        while not self._stop.is_set():
            d, n = ps.disk_io_counters(), ps.net_io_counters()
            self.samples.append((time.time(), ps.cpu_percent(None) / 100 * self.cores, d.read_bytes, d.write_bytes, n.bytes_recv, self._gpu_util()))
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        if self._gpu:
            self._gpu.kill()


def bound_by_step(r):
    """Per-step label: from the step's own process when known (cores = CPU s / wall s; downloads), else the system
    window. gpu: GPU busy during the step and the process itself mostly idle (detector subprocess)."""
    p = r.get('proc')
    if not p:
        return bound_by(r)
    if r.get('gpu_util_mean', 0) >= 40 and p['cores'] < .5:
        return 'gpu'
    if p['cores'] >= 1.5:
        return 'cpu-N'
    if p['cores'] >= .6:
        return 'cpu-1'
    if p.get('range_download_mb', 0) * 8 / max(1, r['seconds']) >= 20 or r.get('net_mbps', 0) >= 40:
        return 'network'
    return 'wait (network latency / subprocess)'


def bound_by(r):
    """Dominant resource of a step from its window means (system-wide, so parallel steps share the attribution)."""
    if not r:
        return 'short'
    if r.get('gpu_util_mean', 0) >= 40:
        return 'gpu'
    if r.get('cpu_cores_mean', 0) >= 1.6:
        return 'cpu-N'
    if r.get('cpu_cores_mean', 0) >= .75:
        return 'cpu-1'
    if r.get('net_mbps', 0) >= 20:
        return 'network'
    if r.get('disk_mbs', 0) >= 150:
        return 'disk'
    return 'network-latency' if r.get('net_recv_mb', 0) > 0.5 else 'wait'


class SpeedLog:
    """Step timing records (cheap: no sampling in the step's process). Resource use comes from the build-wide monitor
    process (`speedlog_v1.py monitor`, started by the build driver) and is joined to the steps by fold()."""

    def __init__(self, path, t0=None):
        self.path = Path(path); self.lines = self.path.with_suffix('.jsonl')
        self.t0 = float(os.environ.get('TT_SPEEDLOG_T0') or t0 or time.time())
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls):
        p = os.environ.get('TT_SPEEDLOG')
        return cls(p) if p else None

    def record(self, rec):
        with self._lock, open(self.lines, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')

    @contextmanager
    def step(self, name, label='', group=''):
        t = time.time(); rec = {'step': name, 'label': label, 'group': group, 'pid': os.getpid()}
        try:
            yield rec
            rec.setdefault('exit', 0)
        except BaseException:
            rec['exit'] = rec.get('exit') or 1
            raise
        finally:
            t1 = time.time(); rec.update(t0_unix=t, t1_unix=t1, start_s=round(t - self.t0, 2), seconds=round(t1 - t, 2))
            self.record(rec)


def monitor(path, stop_file=None):
    """Write system samples to <path>.samples.jsonl until <stop_file> exists (or the process is killed)."""
    path = Path(path); out = path.with_suffix('.samples.jsonl'); sm = Sampler().start(); n = 0
    try:
        while not (stop_file and Path(stop_file).exists()):
            time.sleep(2)
            new = sm.samples[n:]; n += len(new)
            with open(out, 'a', encoding='utf-8') as fh:
                fh.writelines(json.dumps(x) + '\n' for x in new)
    finally:
        sm.stop()


def _window(samples, t0, t1):
    s = [x for x in samples if t0 - .5 <= x[0] <= t1 + .5]
    if len(s) < 2:
        return {}
    dt = s[-1][0] - s[0][0] or 1e-9
    cpu = [x[1] for x in s[1:]]
    out = {'cpu_cores_mean': round(sum(cpu) / len(cpu), 2), 'cpu_cores_peak': round(max(cpu), 2),
           'disk_read_mb': round((s[-1][2] - s[0][2]) / 1e6, 1), 'disk_write_mb': round((s[-1][3] - s[0][3]) / 1e6, 1),
           'net_recv_mb': round((s[-1][4] - s[0][4]) / 1e6, 1), 'gpu_util_mean': round(sum(x[5] for x in s) / len(s), 1)}
    out['net_mbps'] = round(out['net_recv_mb'] * 8 / dt, 1)
    out['disk_mbs'] = round((out['disk_read_mb'] + out['disk_write_mb']) / dt, 1)
    return out


def _jsonl(path):
    """Values of a JSON-lines file appended to by concurrent processes: two records may share a line, and a torn
    fragment is skipped."""
    out, dec = [], json.JSONDecoder()
    if not path.exists():
        return out
    for line in open(path, encoding='utf-8', errors='replace'):
        i, line = 0, line.strip()
        while i < len(line):
            try:
                value, i = dec.raw_decode(line, i)
            except ValueError:
                j = min([k for k in (line.find('{', i + 1), line.find('[', i + 1)) if k >= 0], default=-1)
                if j < 0:
                    break
                i = j; continue
            out.append(value)
            while i < len(line) and line[i] in ' ,':
                i += 1
    return out


def fold(path, revision=None, location=None, cache=None, extra=None):
    path = Path(path); recs = [r for r in _jsonl(path.with_suffix('.jsonl')) if isinstance(r, dict) and 'start_s' in r]
    recs.sort(key=lambda r: r['start_s'])
    samples = [s for s in _jsonl(path.with_suffix('.samples.jsonl')) if isinstance(s, list) and len(s) >= 6]
    stats = [s for s in _jsonl(path.with_suffix('.stepstats.jsonl')) if isinstance(s, dict) and 'tool' in s]
    for r in recs:
        if 't0_unix' in r:
            res = _window(samples, r['t0_unix'], r['t1_unix']); r.update(res)
            own = [s for s in stats if s['tool'] == r['step'] and r['t0_unix'] - 1 <= s['start_unix'] <= r['t1_unix']]
            if own:  # the step's own process (tools/perf_shim_v1.py): CPU seconds over wall time, IO, downloads
                s = own[0]; r['proc'] = {k: s[k] for k in s if k not in ('tool', 'step', 'start_unix', 'end_unix')}
                r['proc']['cores'] = round(s['cpu_s'] / max(.01, r['seconds']), 2)
            r['bound_by'] = bound_by_step(r)
    if samples:
        t0 = min(r['t0_unix'] for r in recs if 't0_unix' in r); t1 = max(r['t1_unix'] for r in recs if 't1_unix' in r)
        doc_res = _window(samples, t0, t1)
    else:
        doc_res = {}
    doc = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    doc.update({k: v for k, v in (('revision', revision), ('location', location), ('cache', cache)) if v})
    doc.update(extra or {})
    doc['steps'] = recs; doc['resources'] = doc_res
    doc['total_s'] = round(max((r['start_s'] + r['seconds'] for r in recs), default=0) - min((r['start_s'] for r in recs), default=0), 1)
    doc['sum_step_s'] = round(sum(r['seconds'] for r in recs if not r.get('group') == 'chain'), 1)
    path.write_text(json.dumps(doc, indent=1), encoding='utf-8')
    return doc


def table(doc):
    rows = ['%-58s %9s %9s  %-15s %6s %7s %7s' % ('step', 'start_s', 'dur_s', 'bound_by', 'cpu', 'net_MB', 'disk_MB')]
    for r in doc['steps']:
        rows.append('%-58s %9.1f %9.1f  %-15s %6.2f %7.1f %7.1f' % ((r.get('group') + ':' if r.get('group') else '') + r['step'][:56 - len(r.get('group', ''))],
                    r['start_s'], r['seconds'], r['bound_by'], r.get('cpu_cores_mean', 0), r.get('net_recv_mb', 0), r.get('disk_read_mb', 0) + r.get('disk_write_mb', 0)))
    rows.append('total wall %.1f s' % doc['total_s'])
    return '\n'.join(rows)


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(); a.add_argument('cmd', choices=['fold', 'table', 'monitor']); a.add_argument('log'); a.add_argument('--stop-file')
    a.add_argument('--revision'); a.add_argument('--location'); a.add_argument('--cache'); args = a.parse_args()
    if args.cmd == 'monitor':
        monitor(args.log, args.stop_file); raise SystemExit
    d = fold(args.log, args.revision, args.location, args.cache) if args.cmd == 'fold' else json.loads(Path(args.log).read_text(encoding='utf-8'))
    print(table(d))
