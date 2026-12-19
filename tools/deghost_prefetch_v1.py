"""MIT. Warm the OWLv2 detection cache of tools/imagery_deghost_v1.py early (speculative step of tools/scene_dag_v1.py).

    python tools/deghost_prefetch_v1.py <scene.json> [--osm-only] [--only RING]

--only RING: just that ring / collar image (e.g. features_collar, launched by the context-features step as soon as its
collar image exists), holding owl_<key>.json.lock while it runs so the de-ghosting step waits for it instead of
running the same detector a second time (tools/perf_patches_v1._deghost).

Runs imagery_deghost_v1.owl_detections for the core imagery and every surroundings ring / collar image the scene
already names, with exactly the image path and ground spacing that imagery_deghost_v1.process() passes, so the
de-ghosting step later finds the cached boxes (owl_<key>.json, keyed by image bytes + OWL script + spacing) instead of
running the detector itself. Device choice is the deghost tool's own (CUDA when no Unreal process holds the GPU).
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import imagery_deghost_v1 as dg  # noqa: E402
try:  # the same in-process substitutes as the de-ghosting step (raced Overpass mirrors)
    import perf_patches_v1
    perf_patches_v1.patch_deghost_module()
except ImportError:
    pass


def owl_out(src, gsd):
    """imagery_deghost_v1.owl_detections' cache file for this image + spacing."""
    p = ROOT / src if not Path(src).is_absolute() else Path(src)
    key = dg.sha_bytes((dg.sha_file(p) + dg.sha_file(dg.OWL_SCRIPT) + '%.4f' % gsd).encode())[:24]
    return dg.OUT_DIR / 'owl' / f'owl_{key}.json'


def images(scene, only=None):
    if only:
        sp = dg.ring_specs(scene).get(only)
        if sp:
            W, H = Image.open(ROOT / sp['file']).size; e = sp['extent_m']
            yield sp['file'], ((e['east_m'] - e['west_m']) / W + (e['north_m'] - e['south_m']) / H) / 2
        return
    t = scene.get('terrain') or {}
    if t.get('imagery_file') and (ROOT / t['imagery_file']).is_file():
        W, H = Image.open(ROOT / t['imagery_file']).size
        _, px, py = dg.grid_of(scene, (W, H))
        yield t['imagery_file'], (px + py) / 2
    for sp in dg.ring_specs(scene).values():
        W, H = Image.open(ROOT / sp['file']).size; e = sp['extent_m']
        yield sp['file'], ((e['east_m'] - e['west_m']) / W + (e['north_m'] - e['south_m']) / H) / 2


def main():
    import threading
    scene = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    if '--delete-scene' in sys.argv:  # a private temporary copy handed over by the caller
        Path(sys.argv[1]).unlink(missing_ok=True)
    specs = dg.ring_specs(scene)
    osm = None
    only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
    if specs and not only:  # the rings' own OSM extract (process_rings: radius of the largest ring image), same request, meanwhile
        R = max(max(abs(v) for v in sp['extent_m'].values()) for sp in specs.values())
        osm = threading.Thread(target=lambda: print(json.dumps({'ring_osm': str(dg.overpass_extract(scene, radius=R, ring=True))}), flush=True))
        osm.start()
    if '--osm-only' not in sys.argv:
        for src, gsd in images(scene, only):
            rep = {}; lock = None
            if only:
                import os
                out = owl_out(src, gsd)
                if out.is_file():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                lock = Path(str(out) + '.lock')
                try:
                    with open(lock, 'x') as fh:
                        fh.write(str(os.getpid()))
                except FileExistsError:
                    continue  # another run is computing it
            try:
                dg.owl_detections(ROOT / src if not Path(src).is_absolute() else Path(src), gsd, rep)
            finally:
                if lock is not None:
                    lock.unlink(missing_ok=True)
            print(json.dumps({'image': src, 'gsd_m': round(gsd, 4), 'refiner': str(rep.get('refiner'))[:120]}), flush=True)
    if osm is not None:
        osm.join()


if __name__ == '__main__':
    main()
