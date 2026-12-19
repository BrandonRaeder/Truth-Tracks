"""Where things live. All locations come from environment variables with portable defaults (see tools/tt_paths.py)."""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _first(*cands):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return Path(cands[-1]) if cands and cands[-1] else None


@dataclass(frozen=True)
class Paths:
    repo: Path = REPO
    work: Path = field(default_factory=lambda: Path(os.environ.get('TT_WORK_ROOT') or (REPO.parent / 'TruthTracksWork')))
    ue_root: Path = field(default_factory=lambda: Path(os.environ.get('TT_UE_ROOT') or 'C:/Program Files/Epic Games/UE_5.8'))
    radar_root: Path = field(default_factory=lambda: Path(os.environ.get('TT_RADAR_ROOT') or (REPO / 'radar')))

    @property
    def uproject(self) -> Path:
        return self.repo / 'TruthTracks.uproject'

    @property
    def tools(self) -> Path:
        return self.repo / 'tools'

    @property
    def scenes(self) -> Path:
        return self.repo / 'data' / 'scenes'

    @property
    def editor(self) -> Path:
        return self.ue_root / 'Engine/Binaries/Win64/UnrealEditor.exe'

    @property
    def editor_cmd(self) -> Path:
        return self.ue_root / 'Engine/Binaries/Win64/UnrealEditor-Cmd.exe'

    @property
    def python(self) -> Path:
        """Interpreter for the scene / optical tools: TT_PYTHON, else <repo>/.venv, else this one."""
        return _first(os.environ.get('TT_PYTHON'), self.repo / '.venv/Scripts/python.exe', self.repo / '.venv/bin/python', sys.executable)

    @property
    def radar_python(self) -> Path:
        """Interpreter with the radar extras (cupy, finufft, mitsuba...): TT_RADAR_PYTHON, else <repo>/.venv-radar, else python."""
        return _first(os.environ.get('TT_RADAR_PYTHON'), self.repo / '.venv-radar/Scripts/python.exe', self.repo / '.venv-radar/bin/python', str(self.python))

    @property
    def packaged_demo(self) -> Path | None:
        """A packaged demo build (truthtracks build --package) if one exists."""
        for c in (os.environ.get('TT_DEMO_EXE'), self.repo / 'Packaged/Windows/TruthTracks.exe', self.work / 'Packaged/Windows/TruthTracks.exe'):
            if c and Path(c).is_file():
                return Path(c)
        return None

    def scene_file(self, scene: str | os.PathLike) -> Path:
        """A scene name (data/scenes/<name>.json, also *_classes_v3*) or a path."""
        p = Path(scene)
        if p.suffix == '.json' and p.exists():
            return p.resolve()
        for cand in (self.scenes / f'{scene}.json', self.scenes / f'{scene}_classes_v3.json', self.scenes / f'{scene}_classes_v3_lanes_v1.json'):
            if cand.exists():
                return cand
        raise FileNotFoundError(f'no prepared scene {scene!r} in {self.scenes} (build one with: truthtracks scene build ...)')

    def env(self) -> dict:
        """Environment for child tools: the roots above, exported so every tool agrees."""
        e = dict(os.environ)
        e.setdefault('TT_WORK_ROOT', str(self.work))
        e.setdefault('TT_UE_ROOT', str(self.ue_root))
        e.setdefault('TT_RADAR_ROOT', str(self.radar_root))
        e.setdefault('TT_RADAR_PYTHON', str(self.radar_python))
        e.setdefault('PYTHONUTF8', '1')
        pp = [str(self.radar_root), str(self.tools)]
        if e.get('PYTHONPATH'):
            pp.append(e['PYTHONPATH'])
        e['PYTHONPATH'] = os.pathsep.join(pp)
        return e


paths = Paths()


def which(name: str) -> str | None:
    return shutil.which(name)
