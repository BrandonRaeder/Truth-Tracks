"""Python API: each function runs one documented tool with the project's environment.

The tools stay the source of truth (their docstrings document every option); these wrappers pick the right interpreter,
pass the configured roots (TT_WORK_ROOT, TT_UE_ROOT, TT_RADAR_ROOT) and turn the common options into keyword arguments.
Anything else can be passed through with ``extra=[...]``.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

from .paths import Paths, paths as _default


class ToolError(RuntimeError):
    def __init__(self, cmd, code):
        super().__init__(f'exit code {code}: {" ".join(map(str, cmd))}')
        self.cmd, self.code = cmd, code


def _flag(args: list, name: str, value):
    if value is None or value is False:
        return
    if value is True:
        args.append(name)
    else:
        args += [name, str(value)]


def run_tool(script: str, args: Sequence = (), *, radar: bool = False, check: bool = True, p: Paths = _default,
             dry_run: bool = False) -> int:
    """Run tools/<script> (or radar/<script> when it starts with 'radar/') with the project or radar interpreter."""
    path = p.repo / script if script.startswith(('radar/', 'tools/')) else p.tools / script
    py = p.radar_python if radar else p.python
    cmd = [str(py), str(path), *map(str, args)]
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return 0
    code = subprocess.call(cmd, cwd=p.repo, env=p.env())
    if check and code:
        raise ToolError(cmd, code)
    return code


# ----------------------------------------------------------------------------------------------------------- scenes
def build_scene(name: str, latitude: float | None = None, longitude: float | None = None, *, radius_m: float = 400,
                random: bool = False, seed: int | None = None, world_only: bool = False, deghost: str = 'core',
                utc: str | None = None, extra: Iterable = (), p: Paths = _default, dry_run: bool = False) -> int:
    """Prepare a scene at a GPS point with the standard location chain (tools/demo_location_v1.py).

    Downloads open map / elevation / imagery data for the area (network needed; cached under the work root) and writes
    data/scenes/<name>*.json. ``world_only`` skips traffic lanes, people and wildlife (scenery only)."""
    if not random and (latitude is None or longitude is None):
        raise ValueError('give latitude and longitude, or random=True')
    a = ['--name', name, '--radius', radius_m, '--deghost', deghost]
    if random:
        a.append('--random')
    else:
        a += ['--latitude', latitude, '--longitude', longitude]
    _flag(a, '--seed', seed); _flag(a, '--utc', utc); _flag(a, '--world-only', world_only)
    return run_tool('demo_location_v1.py', [*a, *extra], p=p, dry_run=dry_run)


# ------------------------------------------------------------------------------------------------------------- demo
def launch_demo(scene: str | None = None, *, static: bool = False, width: int = 1920, height: int = 1080,
                packaged: bool | None = None, extra: Iterable = (), wait: bool = False, p: Paths = _default,
                dry_run: bool = False):
    """Open the interactive demo (fly camera, Demo / Scene / Dataset tabs, Go to GPS, Random location).

    ``static=True`` shows the scenery only: no traffic, people, wildlife, ships or aircraft (-TTWorldOnly).
    Uses a packaged build (truthtracks build --package) when one exists, else the editor in -game mode."""
    args = ['-windowed', '-WinX=0', '-WinY=0', f'-ResX={width}', f'-ResY={height}', '-nosplash']
    if scene:
        args.append(f'-TTScene={p.scene_file(scene)}')
    if static:
        args.append('-TTWorldOnly')
    args += list(extra)
    exe = p.packaged_demo if packaged in (None, True) else None
    if packaged and exe is None:
        raise FileNotFoundError('no packaged demo found: run "truthtracks build --package" or set TT_DEMO_EXE')
    import time
    log = p.repo / 'Saved/Logs' / time.strftime('demo_%Y%m%dT%H%M%S.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    if exe:
        cmd = [str(exe), *args, f'-abslog={log}']
    else:
        cmd = [str(p.editor), str(p.uproject), '/Game/Maps/TruthTracks', '-game', *args, f'-abslog={log}']
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return None
    proc = subprocess.Popen(cmd, cwd=p.repo, env=p.env())
    return proc.wait() if wait else proc


def quit_demo(p: Paths = _default) -> int:
    """Close a running demo window cleanly (tools/quit_demo.py)."""
    return run_tool('quit_demo.py', check=False, p=p)


# ---------------------------------------------------------------------------------------------------------- optical
def plan_optical_dataset(name: str = 'pilot', clips: int = 24, *, root: str | os.PathLike | None = None,
                         duration_s: float = 3.0, fps: int = 10, width: int = 960, height: int = 540, samples: int = 4,
                         seed: int = 1, scenes: str | None = None, rigs: str | None = None, extra: Iterable = (),
                         p: Paths = _default, dry_run: bool = False) -> Path:
    """Sample a balanced plan of labelled clips over the prepared scenes (tools/plan_dataset_v1.py).
    Returns the plan JSON path (<root>/plans/<name>.json)."""
    root = Path(root) if root else p.work / 'Dataset' / name
    a = ['--clips', clips, '--name', name, '--root', root, '--duration', duration_s, '--fps', fps, '--width', width,
         '--height', height, '--samples', samples, '--seed', seed]
    _flag(a, '--scenes', scenes); _flag(a, '--rigs', rigs)
    run_tool('plan_dataset_v1.py', [*a, *extra], p=p, dry_run=dry_run)
    return root / 'plans' / f'{name}.json'


def render_optical_dataset(plan: str | os.PathLike, *, session_clips: int = 8, retries: int = 2, only: str | None = None,
                           max_clips: int | None = None, extra: Iterable = (), p: Paths = _default, dry_run: bool = False) -> int:
    """Render, label, QA and index every clip of a plan (tools/run_dataset_v2.py): RGB, semantic / instance / depth /
    normals / velocity labels, track products (native tracks, STANAG 4676 ...), dataset index. Resumable."""
    a = ['--plan', plan, '--session-clips', session_clips, '--retries', retries]
    _flag(a, '--only', only); _flag(a, '--max-clips', max_clips)
    return run_tool('run_dataset_v2.py', [*a, *extra], p=p, dry_run=dry_run)


def export_optical_clip(scene: str, report: str | os.PathLike, *, duration_s: float = 2.0, width: int = 1280, height: int = 720,
                        fps: int = 30, labels: bool = True, extra: Iterable = (), p: Paths = _default, dry_run: bool = False) -> int:
    """One clip from one scene with the runtime map (tools/run_dataset_export.py): quick check / single export."""
    a = ['--scene', Path(p.scene_file(scene)).stem, '--runtime', '--duration', duration_s, '--width', width, '--height', height,
         '--fps', fps, '--report', report]
    _flag(a, '--labels', labels)
    return run_tool('run_dataset_export.py', [*a, *extra], p=p, dry_run=dry_run)


# -------------------------------------------------------------------------------------------------------------- SAR
def sar_ocean_dataset(out: str | os.PathLike, *, split: str = 'pilot', start: int = 0, count: int = 1, ids: str | None = None,
                      stages: Sequence[str] = ('plan', 'ocean', 'sar'), p: Paths = _default, dry_run: bool = False) -> int:
    """Open-ocean ship SAR clips with mesh-consistent returns and labels (tools/ocean_mesh/mesh_gen.py).

    Stages: ``plan`` (scenarios, ship motion, placement; project interpreter), ``ocean`` (Unreal GPU ocean surface dumps
    for each sea), ``sar`` (radar echo synthesis + image formation + labels; radar interpreter, CUDA GPU)."""
    for st in stages:
        a = [st, '--out', out, '--split', split]
        a += ['--ids', ids] if ids else ['--start', start, '--count', count]
        run_tool('ocean_mesh/mesh_gen.py', a, radar=(st == 'sar'), p=p, dry_run=dry_run)
    return 0


def sar_ocean_rendered(out: str | os.PathLike, ids: str, *, split: str = 'unreal_pilot', p: Paths = _default, dry_run: bool = False) -> int:
    """Paired optical + SAR ocean clips: Unreal render of the planned ships, then the radar stage on the same poses
    (tools/ocean_mesh/mesh_unreal.py render / sar)."""
    for st in ('render', 'sar'):
        run_tool('ocean_mesh/mesh_unreal.py', [st, '--out', out, '--split', split, '--ids', ids], radar=True, p=p, dry_run=dry_run)
    return 0


def sar_site(name: str, cphd: str, work: str | os.PathLike, *, center: str | None = None, half_size_m: float = 600,
             device: str = 'gpu', extra: Iterable = (), p: Paths = _default, dry_run: bool = False) -> int:
    """Land SAR: simulate a real Umbra collect's geometry over a site and compare with the real image
    (radar/scripts/run_site.py; needs the CPHD (CC BY 4.0 open data) and US 3DEP lidar for the site)."""
    a = ['--name', name, '--cphd', cphd, '--work', work, '--half-size', half_size_m, '--device', device]
    _flag(a, '--center', center)
    return run_tool('radar/scripts/run_site.py', [*a, *extra], radar=True, p=p, dry_run=dry_run)


# ----------------------------------------------------------------------------------------------------------- doctor
def doctor(p: Paths = _default) -> dict:
    """Check the installation; returns {check: (ok, detail)}."""
    r = {}

    def chk(name, ok, detail=''):
        r[name] = (bool(ok), str(detail))

    chk('platform', platform.system() == 'Windows', platform.platform() + ' (Unreal parts are Windows-only)')
    chk('unreal_editor', p.editor.is_file(), p.editor)
    chk('project_binaries', (p.repo / 'Binaries/Win64').is_dir(), 'Binaries/Win64 (build with: truthtracks build)')
    chk('content', (p.repo / 'Content/Maps/TruthTracks.umap').is_file(), 'Content/Maps/TruthTracks.umap (git lfs pull)')
    chk('python', Path(p.python).exists(), p.python)
    chk('radar_python', Path(p.radar_python).exists(), p.radar_python)
    scenes = sorted(p.scenes.glob('*.json')) if p.scenes.is_dir() else []
    chk('prepared_scenes', bool(scenes), f'{len(scenes)} in data/scenes (truthtracks scene build ...)')
    chk('work_root', True, p.work)
    for mod, interp in (('numpy', p.python), ('scipy', p.python), ('cupy', p.radar_python), ('finufft', p.radar_python),
                        ('mitsuba', p.radar_python)):
        try:
            out = subprocess.run([str(interp), '-c', f'import {mod}; print({mod}.__version__)'], capture_output=True, text=True, timeout=120)
            chk(f'py:{mod}', out.returncode == 0, (out.stdout or out.stderr).strip().splitlines()[-1] if (out.stdout or out.stderr) else '')
        except Exception as e:  # noqa: BLE001
            chk(f'py:{mod}', False, e)
    smi = shutil.which('nvidia-smi')
    if smi:
        out = subprocess.run([smi, '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
        chk('gpu', out.returncode == 0, out.stdout.strip())
    else:
        chk('gpu', False, 'nvidia-smi not found (SAR synthesis needs a CUDA GPU)')
    chk('optional:cesium', (p.repo / 'Plugins/CesiumForUnreal').is_dir(), 'Google 3D Tiles comparison in the demo (optional)')
    chk('optional:truth_dynamic_wind', (p.repo / 'Plugins/TruthDynamicWind').is_dir(), 'native skeletal tree wind (optional)')
    return r
