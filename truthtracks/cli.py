"""truthtracks command line. Run `truthtracks <command> --help` for each command's options.

    truthtracks doctor                                   check the installation
    truthtracks paths                                    print the configured locations
    truthtracks build [--package]                        compile the Unreal project (and optionally package the demo)
    truthtracks scene build --name N --lat .. --lon ..   prepare a scene at a GPS point
    truthtracks scene list                               list prepared scenes
    truthtracks demo [--scene N] [--static]              open the interactive demo
    truthtracks optical plan|render|clip ...             optical (RGB + labels + tracks) datasets
    truthtracks sar ocean|ocean-rendered|site ...        SAR (radar) datasets
    truthtracks tool <script> [args...]                  run any tools/ script with the project environment

Add --dry-run (before the command) to print the underlying command instead of running it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import api
from .paths import paths as P


def _rest(ns):
    r = list(getattr(ns, 'extra', None) or [])
    return r[1:] if r[:1] == ['--'] else r


def cmd_doctor(ns):
    res = api.doctor()
    w = max(map(len, res))
    bad = 0
    for k, (ok, d) in res.items():
        opt = k.startswith('optional:')
        mark = 'ok ' if ok else ('-- ' if opt else 'MISSING')
        bad += (not ok and not opt and k not in ('prepared_scenes',))
        print(f'{k:<{w}}  {mark:<7}  {d}')
    return 1 if bad else 0


def cmd_paths(ns):
    for k in ('repo', 'work', 'ue_root', 'radar_root', 'uproject', 'scenes', 'editor', 'python', 'radar_python', 'packaged_demo'):
        print(f'{k:<14} {getattr(P, k)}')
    return 0


def cmd_build(ns):
    ue = P.ue_root
    if ns.package:
        uat = ue / 'Engine/Build/BatchFiles/RunUAT.bat'
        out = Path(ns.out) if ns.out else P.repo / 'Packaged'
        cmd = [str(uat), 'BuildCookRun', f'-project={P.uproject}', '-noP4', '-platform=Win64', f'-clientconfig={ns.config}',
               '-build', '-cook', '-stage', '-pak', '-archive', f'-archivedirectory={out}', '-utf8output']
    else:
        target = 'TruthTracksEditor' if ns.target == 'editor' else 'TruthTracks'
        cmd = [str(ue / 'Engine/Build/BatchFiles/Build.bat'), target, 'Win64', ns.config, f'-Project={P.uproject}',
               '-WaitMutex', '-NoHotReloadFromIDE']
    helpers = ['cmd', '/c', str(P.tools / 'build_native_helpers.cmd')]
    if ns.dry_run:
        print(subprocess.list2cmdline(cmd))
        if not ns.package:
            print(subprocess.list2cmdline(helpers))
        return 0
    code = subprocess.call(cmd, cwd=P.repo, env=P.env())
    if code == 0 and not ns.package and not ns.no_helpers:
        # native C++ helpers used by the ocean / seakeeping / cloud tools (artifacts/tests)
        code = subprocess.call(helpers, cwd=P.repo, env=P.env())
    return code


def cmd_scene(ns):
    if ns.scene_cmd == 'list':
        for f in sorted(P.scenes.glob('*.json')) if P.scenes.is_dir() else []:
            if not f.name.endswith(('.status.json',)):
                print(f.stem)
        return 0
    return api.build_scene(ns.name, ns.lat, ns.lon, radius_m=ns.radius, random=ns.random, seed=ns.seed,
                           world_only=ns.world_only, deghost=ns.deghost, utc=ns.utc, extra=_rest(ns), dry_run=ns.dry_run)


def cmd_demo(ns):
    if ns.quit:
        return api.quit_demo()
    r = api.launch_demo(ns.scene, static=ns.static, width=ns.width, height=ns.height,
                        packaged={'auto': None, 'yes': True, 'no': False}[ns.packaged], extra=_rest(ns), wait=ns.wait,
                        dry_run=ns.dry_run)
    if r is not None and not ns.wait:
        print(f'demo started (pid {r.pid}); close the window or run: truthtracks demo --quit')
    return r if isinstance(r, int) else 0


def cmd_optical(ns):
    if ns.op == 'plan':
        plan = api.plan_optical_dataset(ns.name, ns.clips, root=ns.root, duration_s=ns.duration, fps=ns.fps, width=ns.width,
                                        height=ns.height, samples=ns.samples, seed=ns.seed, scenes=ns.scenes, rigs=ns.rigs,
                                        extra=_rest(ns), dry_run=ns.dry_run)
        print(plan); return 0
    if ns.op == 'render':
        return api.render_optical_dataset(ns.plan, session_clips=ns.session_clips, retries=ns.retries, only=ns.only,
                                          max_clips=ns.max_clips, extra=_rest(ns), dry_run=ns.dry_run)
    return api.export_optical_clip(ns.scene, ns.report, duration_s=ns.duration, width=ns.width, height=ns.height, fps=ns.fps,
                                   labels=not ns.no_labels, extra=_rest(ns), dry_run=ns.dry_run)


def cmd_sar(ns):
    if ns.op == 'ocean':
        return api.sar_ocean_dataset(ns.out, split=ns.split, start=ns.start, count=ns.count, ids=ns.ids,
                                     stages=ns.stages.split(','), dry_run=ns.dry_run)
    if ns.op == 'ocean-rendered':
        return api.sar_ocean_rendered(ns.out, ns.ids, split=ns.split, dry_run=ns.dry_run)
    return api.sar_site(ns.name, ns.cphd, ns.work, center=ns.center, half_size_m=ns.half_size, device=ns.device,
                        extra=_rest(ns), dry_run=ns.dry_run)


def cmd_tool(ns):
    return api.run_tool(ns.script, _rest(ns), radar=ns.radar, check=False, dry_run=ns.dry_run)


def parser():
    ap = argparse.ArgumentParser(prog='truthtracks', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='print the underlying command, do not run it')
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('doctor', help='check the installation').set_defaults(fn=cmd_doctor)
    sub.add_parser('paths', help='print the configured locations').set_defaults(fn=cmd_paths)

    b = sub.add_parser('build', help='compile the Unreal project (UnrealBuildTool) or package the demo (UAT)')
    b.add_argument('--target', choices=['editor', 'game'], default='editor')
    b.add_argument('--config', default='Development', choices=['Development', 'Shipping', 'DebugGame'])
    b.add_argument('--package', action='store_true', help='BuildCookRun: a standalone Win64 demo in Packaged/ (or --out)')
    b.add_argument('--out')
    b.add_argument('--no-helpers', action='store_true', help='skip the native helper build (tools/build_native_helpers.cmd)')
    b.set_defaults(fn=cmd_build)

    s = sub.add_parser('scene', help='prepare / list scenes')
    ss = s.add_subparsers(dest='scene_cmd', required=True)
    sb = ss.add_parser('build', help='prepare a scene at a GPS point (tools/demo_location_v1.py)')
    sb.add_argument('--name', required=True); sb.add_argument('--lat', type=float); sb.add_argument('--lon', type=float)
    sb.add_argument('--radius', type=float, default=400, help='core radius in metres (default 400)')
    sb.add_argument('--random', action='store_true', help='a random populated place instead of --lat/--lon')
    sb.add_argument('--seed', type=int); sb.add_argument('--utc')
    sb.add_argument('--world-only', action='store_true', help='scenery only: no lanes / traffic, people, wildlife')
    sb.add_argument('--deghost', choices=['off', 'core', 'all'], default='core')
    sb.add_argument('extra', nargs=argparse.REMAINDER)
    ss.add_parser('list', help='list prepared scenes')
    s.set_defaults(fn=cmd_scene)

    d = sub.add_parser('demo', help='open the interactive demo')
    d.add_argument('--scene', help='scene name in data/scenes or a scene JSON path (default: the demo opens empty)')
    d.add_argument('--static', action='store_true', help='scenery only: no traffic, people, wildlife, ships or aircraft')
    d.add_argument('--width', type=int, default=1920); d.add_argument('--height', type=int, default=1080)
    d.add_argument('--packaged', choices=['auto', 'yes', 'no'], default='auto', help='use a packaged build (default: if present)')
    d.add_argument('--wait', action='store_true', help='block until the window is closed')
    d.add_argument('--quit', action='store_true', help='close a running demo')
    d.add_argument('extra', nargs=argparse.REMAINDER, help='extra -TT... switches passed to the game')
    d.set_defaults(fn=cmd_demo)

    o = sub.add_parser('optical', help='optical datasets: plan, render, single clip')
    os_ = o.add_subparsers(dest='op', required=True)
    op = os_.add_parser('plan', help='balanced clip plan over the prepared scenes (tools/plan_dataset_v1.py)')
    op.add_argument('--name', default='pilot'); op.add_argument('--clips', type=int, default=24); op.add_argument('--root')
    op.add_argument('--duration', type=float, default=3.0); op.add_argument('--fps', type=int, default=10)
    op.add_argument('--width', type=int, default=960); op.add_argument('--height', type=int, default=540)
    op.add_argument('--samples', type=int, default=4); op.add_argument('--seed', type=int, default=1)
    op.add_argument('--scenes', help='comma list of scene-name substrings'); op.add_argument('--rigs', help='comma list of rigs')
    op.add_argument('extra', nargs=argparse.REMAINDER)
    orr = os_.add_parser('render', help='render + label + QA + index a plan (tools/run_dataset_v2.py)')
    orr.add_argument('plan'); orr.add_argument('--session-clips', type=int, default=8); orr.add_argument('--retries', type=int, default=2)
    orr.add_argument('--only'); orr.add_argument('--max-clips', type=int)
    orr.add_argument('extra', nargs=argparse.REMAINDER)
    oc = os_.add_parser('clip', help='one clip from one scene (tools/run_dataset_export.py)')
    oc.add_argument('--scene', required=True); oc.add_argument('--report', required=True)
    oc.add_argument('--duration', type=float, default=2.0); oc.add_argument('--fps', type=int, default=30)
    oc.add_argument('--width', type=int, default=1280); oc.add_argument('--height', type=int, default=720)
    oc.add_argument('--no-labels', action='store_true')
    oc.add_argument('extra', nargs=argparse.REMAINDER)
    o.set_defaults(fn=cmd_optical)

    r = sub.add_parser('sar', help='SAR (radar) datasets')
    rs = r.add_subparsers(dest='op', required=True)
    ro = rs.add_parser('ocean', help='open-ocean ship SAR clips (tools/ocean_mesh/mesh_gen.py)')
    ro.add_argument('--out', required=True); ro.add_argument('--split', default='pilot')
    ro.add_argument('--start', type=int, default=0); ro.add_argument('--count', type=int, default=1); ro.add_argument('--ids')
    ro.add_argument('--stages', default='plan,ocean,sar', help='comma list of plan, ocean, sar (default: all, in order)')
    rr = rs.add_parser('ocean-rendered', help='paired Unreal optical + SAR ocean clips (tools/ocean_mesh/mesh_unreal.py)')
    rr.add_argument('--out', required=True); rr.add_argument('--ids', required=True); rr.add_argument('--split', default='unreal_pilot')
    rt = rs.add_parser('site', help='land SAR vs a real Umbra collect (radar/scripts/run_site.py)')
    rt.add_argument('--name', required=True); rt.add_argument('--cphd', required=True); rt.add_argument('--work', required=True)
    rt.add_argument('--center'); rt.add_argument('--half-size', type=float, default=600); rt.add_argument('--device', default='gpu')
    rt.add_argument('extra', nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_sar)

    t = sub.add_parser('tool', help='run any tools/ (or radar/) script with the project environment')
    t.add_argument('script', help='e.g. track_export_v1.py or radar/scripts/run_sim.py')
    t.add_argument('--radar', action='store_true', help='use the radar interpreter')
    t.add_argument('extra', nargs=argparse.REMAINDER)
    t.set_defaults(fn=cmd_tool)
    return ap


def main(argv=None):
    ns = parser().parse_args(argv)
    try:
        return ns.fn(ns) or 0
    except api.ToolError as e:
        print(f'truthtracks: {e}', file=sys.stderr)
        return e.code or 1
    except (FileNotFoundError, ValueError) as e:
        print(f'truthtracks: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
