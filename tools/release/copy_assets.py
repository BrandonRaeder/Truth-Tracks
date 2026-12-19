"""MIT. Add the large files of the full-project zip to a code-only checkout.

    python tools/release/copy_assets.py <unpacked full project folder> [--dry-run]

The code-only repository leaves out the Unreal assets (Content/), source meshes (*.fbx) and the mesh UV audit files that
scene building reads (reports/*.f32, reports/*.uv). This copies exactly those from an unpacked full-project zip into this
checkout. Existing files are not overwritten unless their size differs.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def wanted(rel: Path) -> bool:
    p = rel.as_posix()
    return (p.startswith('Content/') or p.endswith('.fbx') or (p.startswith('reports/') and (p.endswith('.f32') or '.uv' in rel.name)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('source', type=Path, help='folder holding TruthTracks.uproject from the full-project zip')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    src = a.source.resolve()
    if not (src / 'TruthTracks.uproject').is_file():
        sub = [d for d in src.iterdir() if (d / 'TruthTracks.uproject').is_file()] if src.is_dir() else []
        if len(sub) != 1:
            sys.exit(f'{src} does not contain TruthTracks.uproject')
        src = sub[0]
    n = b = 0
    for f in src.rglob('*'):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if not wanted(rel):
            continue
        dst = ROOT / rel
        if dst.is_file() and dst.stat().st_size == f.stat().st_size:
            continue
        n += 1
        b += f.stat().st_size
        if not a.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    print(f'{"would copy" if a.dry_run else "copied"} {n} files, {b / 2**30:.2f} GiB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
