"""MIT. Wall / roof appearance coverage for buildings added after the appearance preparation (demo_location chain step).

building_wall_appearance / building_roof_surface (prepare_location --wall-appearance / --roof-appearance) cover only the
buildings present when they run. Later chain steps add more: multipolygon relation buildings (relation_v5) and building:part
volumes (massing_v1 parts). Without an appearance the native loader rejects the whole scene (dense downtowns are full of
both). This step gives each uncovered building the appearance of the nearest prepared building, and each massing part its
parent's, and sets the prepared core count to the building list. Inferred, not measured: the count of inherited
appearances is recorded in scene['appearance_coverage_v1']. Same rule as tools/broll_v1.fill_walls; location-independent.

  python tools/appearance_coverage_v1.py SCENE.json
"""
import json
import sys
from pathlib import Path

import numpy as np

BLOCKS = (('wall_appearance', 'building_wall_appearance'), ('roof_appearance', 'building_roof_surface'))


def cover(scene):
    buildings = scene.get('buildings', []); report = {}
    centre = lambda b: np.asarray([p[:2] for p in b['footprint']], float).mean(0)
    for field, block in BLOCKS:
        if block not in scene:
            continue
        good = [(centre(b), b[field]) for b in buildings if field in b]
        nearest = parts = 0
        if good:
            points = np.asarray([g[0] for g in good])
            for b in buildings:
                if field not in b:
                    b[field] = dict(good[int(np.argmin(np.linalg.norm(points - centre(b), axis=1)))][1]); nearest += 1
                for part in (b.get('massing_v1') or {}).get('parts', []):
                    if field not in part:
                        part[field] = dict(b[field]); parts += 1
        recount = scene[block].get('core_buildings') != len(buildings)
        scene[block]['core_buildings'] = len(buildings)
        report[field] = {'nearest_building_inherited': nearest, 'massing_parts_inherited_from_parent': parts, 'core_count_updated': recount}
    if report:
        scene['appearance_coverage_v1'] = {'version': 1, 'tool': 'tools/appearance_coverage_v1.py', **report,
                                           'note': 'Inherited (not prepared) appearances for buildings added after the appearance steps.'}
    return report


def main():
    path = Path(sys.argv[1]); scene = json.loads(path.read_text(encoding='utf-8'))
    report = cover(scene)
    if report:
        tmp = path.with_suffix('.coverage.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(path)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
