"""MIT. Run the full V3 scenery chain (docs/SCENERY_OVERHAUL_V3.md) on a freshly prepared location scene.

    python tools/run_location_v3_chain.py data/scenes/<name>.json [--report reports/<name>_v3_chain.json]

Order (doc table): 1 prepare_surface_classes (binds in-process) -> 2 bind_surface_classes_v3 -> 3 prepare_crop_scatter_v1 ->
canopy_trees_v1 -> 3a relation buildings v5 -> 3b regional roofs/landmarks -> 3c heights v4 -> 4 materials v2 ->
5 typology -> 6 massing -> 6b old-fabric facades v4 -> 7 roof imagery -> 7b placement v5. Every step after 1 runs on the
derived <name>_classes_v3.json (each tool reads the current file and replaces it atomically); the parent is never written.
Stops at the first failing step.
"""
import argparse
import os
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent  # this tool's own directory (benchmark snapshots run a frozen copy)
STEPS = ['bind_surface_classes_v3.py', 'prepare_crop_scatter_v1.py', 'canopy_trees_v1.py', 'prepare_relation_buildings_v5.py',
         'prepare_regional_buildings_v1.py', 'prepare_buildings_v4_heights.py', 'prepare_building_materials_v2.py',
         'prepare_building_typology_v1.py', 'prepare_building_massing_v1.py', 'prepare_buildings_v4_facades.py',
         'prepare_roof_imagery_v1.py', 'prepare_buildings_v5_placement.py', 'prepare_facades_v1.py']


def run(cmd, log):
    import os
    sys.path.insert(0, str(TOOLS))
    from speedlog_v1 import SpeedLog
    speed, trace = SpeedLog.from_env(), os.environ.get('TT_SCENE_TRACE')  # tools/speedlog_v1.py, tools/scene_trace_v1.py
    runner = [str(TOOLS / 'scene_trace_v1.py'), trace] if trace else []
    target = Path(cmd[1]) if len(cmd) > 1 and cmd[1].endswith('.json') else None
    before = {}
    if trace and target and target.exists():
        from scene_io_v1 import key_hashes
        before = key_hashes(json.loads(target.read_bytes()))
    t = time.time()
    with speed.step(Path(cmd[0]).name, 'V3 chain', 'v3') if speed else open(os.devnull) as rec:
        p = subprocess.run([sys.executable, *runner, str(TOOLS / 'perf_shim_v1.py'), *cmd], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if speed:
            rec['exit'] = p.returncode
    if trace and target and target.exists():
        from scene_io_v1 import key_hashes
        after = key_hashes(json.loads(target.read_bytes()))
        with open(trace, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps({'tool': Path(cmd[0]).name, 'writes': sorted(k for k in after if after[k] != before.get(k)), 'removes': sorted(k for k in before if k not in after)}) + chr(10))
    log.append({'cmd': cmd, 'exit': p.returncode, 'seconds': round(time.time() - t, 1), 'tail': (p.stdout + p.stderr)[-1500:]})
    print(json.dumps({k: log[-1][k] for k in ('cmd', 'exit', 'seconds')}), flush=True)
    return p.returncode


def main():
    a = argparse.ArgumentParser(); a.add_argument('scene', type=Path); a.add_argument('--report', type=Path)
    a.add_argument('--from-step', help='resume at this STEPS entry (earlier steps already passed on the derived scene)')
    a.add_argument('--then', action='append', default=[], metavar='"TOOL [ARGS]"',
                   help='non-essential in-place step on the derived scene after the chain (TOOL <derived> ARGS); in graph mode it '
                        'runs in the same dependency graph, so it overlaps the chain where its learned reads allow')
    args = a.parse_args()
    scene = args.scene.resolve(); derived = scene.with_name(scene.stem + '_classes_v3.json'); log = []
    steps = STEPS[STEPS.index(args.from_step):] if args.from_step else STEPS
    then = [(t.split()[0], t.split()[1:]) for t in args.then]; then_log = []
    ok = True if args.from_step else run([str(TOOLS / 'prepare_surface_classes.py'), str(scene), '--report', str(ROOT / 'reports' / (scene.stem + '_surface_classes.json')),
              '--sheet', str(ROOT / 'reports/screenshots/progress' / (scene.stem + '_surface_classes.png'))], log) == 0
    if ok and os.environ.get('TT_BUILD_GRAPH', '1') != '0' and not os.environ.get('TT_SCENE_TRACE'):
        # dependency-graph execution of the derived-scene steps (tools/scene_dag_v1.py); serial on a violation
        from scene_dag_v1 import run_graph, GraphViolation
        from speedlog_v1 import SpeedLog
        graph_log = ROOT / 'data/preparation' / (scene.stem + '_v3_chain.log')
        try:
            with open(graph_log, 'w', encoding='utf-8') as fh:
                t = time.time()
                run_graph([('V3 ' + st, [st, str(derived)]) for st in steps] + [('then ' + tool, [tool, str(derived), *extra]) for tool, extra in then],
                          derived, fh, lambda *a: None, lambda tool: 3600, speed=SpeedLog.from_env(), group='v3')
            log += [{'cmd': ['tools/' + st, str(derived)], 'exit': 0, 'seconds': None, 'tail': 'graph run, %.1f s total' % (time.time() - t)} for st in steps]
            then_log = [{'cmd': ['tools/' + tool, str(derived), *extra], 'exit': 0, 'seconds': None, 'tail': 'graph run'} for tool, extra in then]
            steps = then = []
        except GraphViolation as violation:
            print(json.dumps({'graph_violation': str(violation)}), flush=True)
        except RuntimeError as error:
            if not then:
                log.append({'cmd': ['graph'], 'exit': 1, 'seconds': None, 'tail': str(error)[-1500:]}); steps = []; ok = False
            # else: a step failed in the graph, possibly a non-essential --then step: rerun serially, where only the chain
            # steps are fatal (graph runs publish nothing until every step passed, so the derived scene is as before)
    for step in steps if ok else []:
        if run([str(TOOLS / step), str(derived)], log):
            ok = False; break
    for tool, extra in then if ok else []:  # non-essential: a failure leaves the derived scene as the previous step wrote it
        run([str(TOOLS / tool), str(derived), *extra], then_log)
    report = args.report or ROOT / 'reports' / (scene.stem + '_v3_chain.json')
    if args.from_step and report.exists():  # keep the earlier passed steps in the report
        log = [r for r in json.loads(report.read_text(encoding='utf-8'))['steps'] if r['exit'] == 0] + log
    report.write_text(json.dumps({'scene': scene.relative_to(ROOT).as_posix(), 'derived': derived.relative_to(ROOT).as_posix(),
                                  'passed': all(r['exit'] == 0 for r in log) and len(log) >= len(STEPS) + 1, 'steps': log, 'then': then_log}, indent=1), encoding='utf-8')
    print(report)
    raise SystemExit(0 if all(r['exit'] == 0 for r in log) and len(log) >= len(STEPS) + 1 else 1)


if __name__ == '__main__':
    main()
