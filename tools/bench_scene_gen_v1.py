"""MIT. Scene-generation benchmark: one world-only location build (the demo "Update scene here" chain) with per-step
timing and system sampling, folded into $TT_WORK_ROOT/Saved/Runs/_speedlog/<revision>.json (Speed Log page).

    python tools/bench_scene_gen_v1.py --revision r1 --location littleton [--cache cold|warm] [--trace]

Locations come from data/bench/scene_gen_locations_v1.json (benchmark data, not code). The build runs from a frozen copy
of tools/ (<repo>/.bench_tools_<revision>; edits made meanwhile cannot change it) with --cache cold: empty download and
range caches for this run (every provider download, OSM response and tile is fetched again), or warm: the real caches.
--trace records the keys each step reads / writes (tools/scene_trace_v1.py) into <log>.trace.jsonl.
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from speedlog_v1 import SPEEDLOG_DIR, fold, table  # noqa: E402


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ''


def make_snapshot(revision):
    """<repo>/.bench_tools_<revision>: a frozen copy of tools/ (edits made meanwhile cannot change a running benchmark).
    It sits directly in the repository, so every tool still resolves the real repository as ROOT (parents[1]) and reads
    / writes the real data/; the build drivers launch steps from their own directory, i.e. from the snapshot."""
    snap = ROOT / ('.bench_tools_' + revision)
    if snap.exists():
        shutil.rmtree(snap, onexc=lambda f, p, e: (os.chmod(p, 0o666), f(p)))
    shutil.copytree(ROOT / 'tools', snap, ignore=shutil.ignore_patterns('__pycache__', 'installers', '_scratch'))
    return snap


def restore_cache():
    """Undo a cold-cache swap (data/cache junction -> real cache), also after an interrupted benchmark."""
    cache, held = ROOT / 'data/cache', ROOT / 'data/cache_warm_hold'
    if not held.exists():
        return
    if cache.is_junction():
        cache.rmdir()
    for _ in range(60):
        try:
            os.replace(held, cache); return
        except PermissionError:
            time.sleep(2)
    raise SystemExit('could not restore data/cache from data/cache_warm_hold')


DEGHOST = ROOT / 'data/rasters/imagery_deghost_v1'
TOOL_HOLD = ROOT / 'data/cache_bench_tool_hold'


def hold_tool_caches():
    """Cold runs: tool-level result caches outside data/cache would otherwise make a repeated location warm - the
    de-ghosting result index (a hit skips the whole detection / inpaint) and its OWLv2 boxes. Set aside for the run."""
    restore_tool_caches()
    TOOL_HOLD.mkdir(parents=True)
    if (DEGHOST / 'index.json').exists():
        os.replace(DEGHOST / 'index.json', TOOL_HOLD / 'index.json')
    if (DEGHOST / 'owl').exists():
        os.replace(DEGHOST / 'owl', TOOL_HOLD / 'owl')
    (DEGHOST / 'owl').mkdir(parents=True, exist_ok=True)


def restore_tool_caches():
    """Put the held caches back, keeping what the run added (also after an interrupted benchmark)."""
    if not TOOL_HOLD.exists():
        return
    held_index = TOOL_HOLD / 'index.json'
    if held_index.exists():
        index = json.loads(held_index.read_text(encoding='utf-8'))
        if (DEGHOST / 'index.json').exists():
            for k, v in json.loads((DEGHOST / 'index.json').read_text(encoding='utf-8')).items():
                index.setdefault(k, v)
        (DEGHOST / 'index.json').write_text(json.dumps(index, indent=1), encoding='utf-8'); held_index.unlink()
    if (TOOL_HOLD / 'owl').exists():
        for f in (DEGHOST / 'owl').glob('*') if (DEGHOST / 'owl').exists() else []:
            if not (TOOL_HOLD / 'owl' / f.name).exists():
                os.replace(f, TOOL_HOLD / 'owl' / f.name)
        shutil.rmtree(DEGHOST / 'owl', ignore_errors=True)
        os.replace(TOOL_HOLD / 'owl', DEGHOST / 'owl')
    shutil.rmtree(TOOL_HOLD, ignore_errors=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--revision', required=True); a.add_argument('--location', required=True)
    a.add_argument('--cache', choices=['cold', 'warm'], default='cold'); a.add_argument('--trace', action='store_true')
    a.add_argument('--note', default='')
    a.add_argument('--cache-from', help='reuse the download / range caches of an earlier cold run (same source bytes: equivalence checks)')
    a.add_argument('--prefetch-around', help='LAT,LON: first (untimed) run the demo background warm-up around that place '
                   '(tools/demo_prefetch_v1.py, all ring points), as if the user had looked at it for a while')
    a.add_argument('--serial', action='store_true', help='reference build: plain serial chain (TT_BUILD_GRAPH=0, no speculation)')
    args = a.parse_args()
    loc = json.loads((ROOT / 'data/bench/scene_gen_locations_v1.json').read_text(encoding='utf-8'))['locations'][args.location]
    SPEEDLOG_DIR.mkdir(parents=True, exist_ok=True)
    log = SPEEDLOG_DIR / (args.revision + '.json')
    for p in (log, log.with_suffix('.jsonl'), log.with_suffix('.samples.jsonl'), log.with_suffix('.trace.jsonl'), log.with_suffix('.stop'),
              log.with_suffix('.stepstats.jsonl')):
        p.unlink(missing_ok=True)
    name = 'bench_%s_%s' % (args.location, args.revision.replace('.', '_'))
    for p in (ROOT / 'data/scenes').glob(name + '*.json'):
        p.unlink()
    snap = make_snapshot(args.revision)
    commit = git_commit()  # the code the snapshot holds (HEAD may move while the benchmark runs)
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'tools'], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    t0 = time.time()
    env = dict(os.environ, TT_SPEEDLOG=str(log), TT_SPEEDLOG_T0=str(t0), TT_STEP_STATS=str(log.with_suffix('.stepstats.jsonl')))
    cache, held = ROOT / 'data/cache', ROOT / 'data/cache_warm_hold'
    restore_cache(); restore_tool_caches()
    if args.serial:
        env.update(TT_BUILD_GRAPH='0', TT_SPECULATE='0')
    if args.cache == 'cold' or args.cache_from:
        # data/cache -> junction to an empty directory for this run (tools also read cached blobs by path), range cache
        # -> empty directory; the real caches are restored afterwards (and at the start of any later benchmark).
        cold = Path(str(WORK_ROOT / 'bench_cache')) / args.revision
        if cold.exists():
            shutil.rmtree(cold)
        if args.cache_from:
            # this run's own copy of the source run's caches (hard links: blobs / range blocks are immutable; the sqlite
            # indexes are copied), so the source stays as it was and runs from it remain comparable
            source = Path(str(WORK_ROOT / 'bench_cache')) / args.cache_from
            for f in source.rglob('*'):
                t = cold / f.relative_to(source)
                if f.is_dir():
                    t.mkdir(parents=True, exist_ok=True); continue
                t.parent.mkdir(parents=True, exist_ok=True)
                if f.suffix in ('.sqlite', '.db', '.json', '.journal', '.wal') or f.name.endswith(('-wal', '-shm', '-journal')):
                    shutil.copy2(f, t)
                else:
                    os.link(f, t)
        (cold / 'cache').mkdir(parents=True, exist_ok=True)
        for _ in range(60):
            try:
                os.replace(cache, held); break
            except PermissionError:
                time.sleep(2)
        else:
            raise SystemExit('data/cache is in use; cannot start a cold benchmark')
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(cache), str(cold / 'cache')], check=True, capture_output=True)
        env['TT_RANGE_CACHE'] = str(cold / 'ranges')
        hold_tool_caches()  # also for --cache-from runs: a move to a new spot must not reuse an earlier run's de-ghosting
    if args.trace:
        env['TT_SCENE_TRACE'] = str(log.with_suffix('.trace.jsonl'))
    if args.prefetch_around:
        plat, plon = (float(v) for v in args.prefetch_around.split(','))
        pre_env = {k: v for k, v in env.items() if not k.startswith(('TT_SPEEDLOG', 'TT_STEP_STATS'))}
        tp = time.time()
        subprocess.run([sys.executable, str(snap / 'demo_prefetch_v1.py'), '--latitude', repr(plat), '--longitude', repr(plon),
                        '--radius', str(loc.get('radius_m', 400)), '--utc', loc.get('utc', '2026-07-15T18:00:00Z')], cwd=ROOT, env=pre_env)
        print(json.dumps({'prefetch_seconds': round(time.time() - tp, 1)}), flush=True)
        t0 = time.time(); env['TT_SPEEDLOG_T0'] = str(t0)
    mon = subprocess.Popen([sys.executable, str(ROOT / 'tools/speedlog_v1.py'), 'monitor', str(log), '--stop-file', str(log.with_suffix('.stop'))], cwd=ROOT)
    try:
        cmd = [sys.executable, str(snap / 'demo_location_v1.py'), '--name', name, '--latitude', str(loc['latitude']), '--longitude', str(loc['longitude']),
               '--radius', str(loc.get('radius_m', 400)), '--utc', loc.get('utc', '2026-07-15T18:00:00Z')] +               (['--world-only'] if loc.get('world_only', True) else [])
        code = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    finally:
        log.with_suffix('.stop').write_text('stop'); mon.wait(timeout=30)
        restore_cache(); restore_tool_caches()
    status = json.loads((ROOT / 'data/preparation' / (name + '.status.json')).read_text(encoding='utf-8'))
    doc = fold(log, args.revision, args.location, 'from ' + args.cache_from if args.cache_from else args.cache, {'serial_reference': args.serial,
        'commit': commit + ('+uncommitted tools' if dirty else ''), 'exit': code, 'state': status.get('state'), 'scene': status.get('scene'), 'note': args.note,
        'latitude': loc['latitude'], 'longitude': loc['longitude'], 'radius_m': loc.get('radius_m', 400), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
        'hardware': 'AMD Ryzen 9 9900X 12C/24T, 128 GB, RTX 5070 Ti 16 GB'})
    print(table(doc))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
