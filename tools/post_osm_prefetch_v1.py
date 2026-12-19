"""MIT. Warm the Overpass downloads of the late building / industrial steps early (speculative step of
tools/scene_dag_v1.py).

    python tools/post_osm_prefetch_v1.py <scene.json> [prepare_context_features_v2 args: --radius R ...]

tools/prepare_building_massing_v1.py (V3 chain) and tools/prepare_industrial_v1.py (post step) each wait 30-45 s on an
Overpass query that depends only on the scene origin / radius / core building footprints, while they run 15-20 min into
a build. This makes the same requests (same functions, so the same URLs in the bounded http cache) as soon as the scene
exists. Nothing else is written: the massing snapshot goes to a scratch folder, so the real step still builds its own from
the (now cached) response. A mismatched request (footprints changed later in the chain) only costs one unused download.
"""
import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import industrial_v1  # noqa: E402
import prepare_building_massing_v1 as massing  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--radius', type=float, default=2000)
    p.add_argument('--ring-only', action='store_true', help='only the context-ring extract (run once the fitted feature radius is known)')
    a, _ = p.parse_known_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    out = {}

    def parts():
        scratch_root = ROOT / 'data/preparation'; scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch_root, prefix='massing_prefetch_') as scratch:  # under ROOT: fetch() records it relative
            massing.SNAPSHOTS = Path(scratch)
            data, _ = massing.fetch(scene, 'prefetch')
            out['massing_parts'] = len(data['parts'])

    def core():
        if industrial_v1.source_path(scene) is None:
            out['industrial_core'] = industrial_v1.overpass_extract(scene, [])[0] is not None

    def ring():
        # industrial_v1.context_ring asks for surroundings.features.radius_m: the fitted feature radius once context
        # features ran (the requested radius before; equal unless the vertex budget stepped it down)
        feat = (scene.get('surroundings') or {}).get('features') or {}
        radius = float(feat.get('radius_m') or a.radius)
        out['industrial_ring'] = industrial_v1.overpass_extract(scene, None, radius=radius, ring=True)[0] is not None
        out['ring_radius_m'] = radius
    with ThreadPoolExecutor(3) as pool:
        for f in [pool.submit(fn) for fn in ((ring,) if a.ring_only else (parts, core, ring))]:
            try:
                f.result()
            except Exception as error:  # a prefetch failure only means the real step fetches itself
                out.setdefault('errors', []).append(repr(error)[:200])
    print(json.dumps(out))


if __name__ == '__main__':
    main()
