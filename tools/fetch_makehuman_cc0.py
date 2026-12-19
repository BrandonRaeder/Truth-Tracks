"""MIT. Fetch the CC0 MakeHuman data needed for crowd bodies v2 (no code is downloaded or executed).

Pinned commit of github.com/makehumancommunity/makehuman (assets released CC0-1.0 in September 2020, see LICENSE.ASSETS.md):
  makehuman/data/3dobjs/base.obj                   base mesh with helper geometry (skirt, tights, hair, eyes, joint cubes)
  makehuman/data/rigs/default.mhskel + default_weights.mhw   default skeleton and skin weights
  makehuman/data/targets/macrodetails/universal-*  gender x age x muscle x weight macro morph targets (child/young/old)
  makehuman/data/targets/macrodetails/<group>-<gender>-<age>  gender/age shape targets (applied as MakeHuman's default equal mix)

Output: Saved/AssetStaging/crowd_v2/makehuman/<commit[:12]>/<repo path>  and  data/assets/crowd_v2/makehuman_sources.json
Usage:  .venv/Scripts/python.exe tools/fetch_makehuman_cc0.py
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from download_cache import fetch_bytes  # noqa: E402

COMMIT = 'a8bc2d54ff0ac92e78ff71431b1023eda42bf482'
RAW = f'https://raw.githubusercontent.com/makehumancommunity/makehuman/{COMMIT}/'
OUT = ROOT / 'Saved/AssetStaging/crowd_v2/makehuman' / COMMIT[:12]
MANIFEST = ROOT / 'data/assets/crowd_v2/makehuman_sources.json'


def wanted():
    files = ['LICENSE.ASSETS.md', 'makehuman/data/3dobjs/base.obj', 'makehuman/data/rigs/default.mhskel', 'makehuman/data/rigs/default_weights.mhw']
    for g, a, m, w in itertools.product(('female', 'male'), ('child', 'young', 'old'), ('min', 'average', 'max'), ('min', 'average', 'max')):
        files.append(f'makehuman/data/targets/macrodetails/universal-{g}-{a}-{m}muscle-{w}weight.target')
    # Gender/age shape lives in the ethnic macro targets; bodies use MakeHuman's default equal three-way mix.
    for r, g, a in itertools.product(('african', 'asian', 'caucasian'), ('female', 'male'), ('child', 'young', 'old')):
        files.append(f'makehuman/data/targets/macrodetails/{r}-{g}-{a}.target')
    return files


def main():
    rows = []
    for rel in wanted():
        dst = OUT / rel
        if not dst.is_file():
            payload, _ = fetch_bytes(RAW + rel, max_bytes=16 * 1024**2)
            text = payload[:4096].decode('utf-8', 'replace')
            if rel.endswith(('.obj', '.target')) and 'CC0' not in text:
                raise SystemExit(f'{rel}: CC0 notice not found in header; refusing')
            dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(payload)
        data = dst.read_bytes()
        rows.append(dict(path=rel, url=RAW + rel, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        print(rel, len(data))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(dict(schema_version=1, source='https://github.com/makehumancommunity/makehuman', commit=COMMIT,
                                        license='CC0-1.0 (MakeHuman assets, LICENSE.ASSETS.md; file headers state explicit CC0 release, September 2020)',
                                        staging=OUT.relative_to(ROOT).as_posix(), files=rows), indent=1) + '\n')
    print('files', len(rows), 'bytes', sum(r['bytes'] for r in rows))


if __name__ == '__main__':
    main()
