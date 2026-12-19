"""MIT. Configurable filesystem roots for Truth Tracks tools.

Nothing in the tools should name a machine-specific folder. Large outputs, caches and datasets go under one work root:

    TT_WORK_ROOT   work root (datasets, runs, caches, previews). Default: <repo>/../TruthTracksWork
    TT_RADAR_ROOT  the rfecho radar code (folder that contains the rfecho package). Default: <repo>/radar
    TT_RADAR_PYTHON  Python interpreter that has the radar dependencies (numpy, scipy, finufft, cupy...). Default: this one
    TT_UE_ROOT     Unreal Engine 5.8 install (folder that contains Engine/). Default: C:/Program Files/Epic Games/UE_5.8
    TT_BLENDER     Blender executable (asset authoring scripts only). Default: C:/Program Files/Blender Foundation/Blender 5.0/blender.exe

The historical layout under the work root is kept so existing commands work unchanged:
    Dataset/<name>            generated datasets
    Runs/<name>, Saved/Runs   run folders, previews (_previews), speed log (_speedlog)
    cache/...                 range cache, OSM local index / extracts, Overpass slots, signed-URL cache
    ue_queue, ue_job.lock     Unreal job queue (tools/ue_lock.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get('TT_WORK_ROOT') or (REPO_ROOT.parent / 'TruthTracksWork'))
RADAR_ROOT = Path(os.environ.get('TT_RADAR_ROOT') or (REPO_ROOT / 'radar'))
RADAR_PYTHON = Path(os.environ.get('TT_RADAR_PYTHON') or sys.executable)
UE_ROOT = Path(os.environ.get('TT_UE_ROOT') or 'C:/Program Files/Epic Games/UE_5.8')
UE_EDITOR = UE_ROOT / 'Engine/Binaries/Win64/UnrealEditor.exe'
UE_EDITOR_CMD = UE_ROOT / 'Engine/Binaries/Win64/UnrealEditor-Cmd.exe'
BLENDER = Path(os.environ.get('TT_BLENDER') or 'C:/Program Files/Blender Foundation/Blender 5.0/blender.exe')


def work(*parts: str) -> Path:
    """Path under the work root (not created)."""
    return WORK_ROOT.joinpath(*parts)
