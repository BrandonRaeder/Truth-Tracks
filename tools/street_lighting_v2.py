"""MIT. Weather v2 night: street-lamp supplement by road-class spacing priors (sidecar, the scene file is not modified).

    street_lighting_v2.py <scene.json> [--stats]   -> data/weather_v2/street_lighting/<stem>_<scene sha16>.json (cached)

The scene's street_lighting (mapped OSM highway=street_lamp nodes first, then lit=yes / dense-frontage priors at 32 m) is
kept. Roads still left dark inside the settled area get lamps on their road-class spacing (practice of mounting height
x ~3.5-4: motorway/trunk 40 m, primary 35 m, secondary 32 m, tertiary / residential / unclassified 30 m, service 35 m,
living street / pedestrian lanes 22 m wall or short-pole lanterns), alternating sides, outside the pavement, buildings
and water, never within 0.6 spacing of an existing lamp. Settled = >= 2 buildings within 60 m of the road point (or OSM
lit=yes); lit=no, tunnels and bridges are skipped. Read natively only by weather runs (-TTWxStreetLightsV2, sha256
checked); with weather off the render is unchanged. Priors, not an asset inventory.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/weather_v2/street_lighting'
VERSION = 1
# class: (spacing m, mounting height m, lumens, arm)
CLASSES = {'motorway': (40, 12, 12000, True), 'trunk': (40, 11, 12000, True), 'primary': (35, 10, 10000, True), 'secondary': (32, 9, 8000, True),
           'tertiary': (30, 8, 6500, True), 'residential': (30, 6, 4000, True), 'unclassified': (30, 6, 4000, True), 'service': (35, 5, 3000, False),
           'living_street': (22, 4.5, 2500, False), 'pedestrian': (22, 4.5, 2500, False)}
for k in ('motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'):
    CLASSES[k] = CLASSES[k.split('_')[0]]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def supplement(scene):
    lighting = scene.get('street_lighting') or {}; existing = [Point(f['position'][:2]) for f in lighting.get('fixtures') or []]
    polys = [Polygon([p[:2] for p in b['footprint']]) for b in scene.get('buildings', []) if len(b.get('footprint') or []) >= 3]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    tree = STRtree(polys) if polys else None; blocked = unary_union(polys).buffer(.6) if polys else Polygon()
    water = []
    for r in (scene.get('coastal_surface') or scene.get('coast') or {}).get('water_regions', []) or []:
        try:
            water.append(Polygon(r['exterior'], r.get('holes', [])))
        except Exception:
            pass
    water = unary_union(water) if water else Polygon()
    t = scene['terrain']; bounds = box(t['west_m'] + 2, t['south_m'] + 2, t['east_m'] - 2, t['north_m'] - 2)
    roads = [(r, LineString([p[:2] for p in r['points']])) for r in scene.get('roads', []) if len(r.get('points') or []) >= 2]
    pavement = unary_union([ln.buffer(float(r.get('width_m') or 6.) / 2 + .3) for r, ln in roads if (r.get('tags') or {}).get('highway') in CLASSES])
    grid = {}
    def add_index(pt):
        grid.setdefault((int(pt.x // 50), int(pt.y // 50)), []).append(pt)
    def near(pt, d):
        cx, cy = int(pt.x // 50), int(pt.y // 50); r = int(d // 50) + 1
        return any(q.distance(pt) < d for i in range(-r, r + 1) for j in range(-r, r + 1) for q in grid.get((cx + i, cy + j), ()))
    for q in existing:
        add_index(q)
    out = []; dark_before = dark_after = total = 0.
    for road, line in sorted(roads, key=lambda rl: rl[0].get('id', '')):
        tags = road.get('tags') or {}; kind = tags.get('highway')
        if kind not in CLASSES or tags.get('lit') == 'no' or tags.get('tunnel') not in (None, 'no') or tags.get('bridge') not in (None, 'no'):
            continue
        spacing, height, lumens, arm = CLASSES[kind]; width = float(road.get('width_m') or (4. if kind in ('living_street', 'pedestrian') else 7.))
        n = int(line.length // spacing)
        for i in range(n + 1):
            d = min(line.length, spacing / 2 + i * spacing)
            if d > line.length:
                break
            p = line.interpolate(d); a = line.interpolate(max(0., d - .5)); b = line.interpolate(min(line.length, d + .5))
            dx, dy = b.x - a.x, b.y - a.y; L = math.hypot(dx, dy)
            if L < .01 or not bounds.contains(p):
                continue
            settled = tags.get('lit') == 'yes'
            if not settled and tree is not None:
                ids = tree.query(p.buffer(60), predicate='intersects'); settled = len(ids) >= 2
            if not settled:
                continue
            total += spacing
            if near(p, spacing * .6 + width / 2):
                continue
            dark_before += spacing
            offset = width / 2 + (1.0 if arm else .7)
            placed = False
            for side in ((1, -1) if i % 2 == 0 else (-1, 1)):
                q = Point(p.x - side * dy / L * offset, p.y + side * dx / L * offset)
                if not bounds.contains(q) or blocked.intersects(q) or water.intersects(q) or pavement.contains(q):
                    continue
                toward = [(p.x - q.x) / offset, (p.y - q.y) / offset] if arm else [0., 0.]
                out.append({'id': f"v2_{road.get('id', 'road')}_{i}", 'position': [round(q.x, 3), round(q.y, 3), 0], 'height_m': height,
                            'arm_direction_enu': [round(toward[0], 4), round(toward[1], 4)], 'lumens': lumens, 'temperature_k': 3000 if kind in ('living_street', 'pedestrian', 'residential') else 4000,
                            'road_class': kind, 'position_source': 'road_class_spacing_prior_v2'})
                add_index(q); placed = True; break
            if not placed and tree is not None:   # narrow built-up street: wall-mounted lantern on the nearest facade
                for side in ((1, -1) if i % 2 == 0 else (-1, 1)):
                    probe = Point(p.x - side * dy / L * (width / 2 + 4), p.y + side * dx / L * (width / 2 + 4))
                    best = None
                    for j in tree.query(LineString([p, probe]), predicate='intersects'):
                        poly = polys[int(j)]; e = poly.exterior; t_ = e.project(p); w = e.interpolate(t_)
                        if best is None or w.distance(p) < best.distance(p):
                            best = w
                    if best is None or best.distance(p) > width / 2 + 5:
                        continue
                    ux, uy = (p.x - best.x), (p.y - best.y); ul = math.hypot(ux, uy) or 1.
                    q = Point(best.x + ux / ul * .25, best.y + uy / ul * .25)
                    if water.intersects(q) or not bounds.contains(q):
                        continue
                    out.append({'id': f"v2w_{road.get('id', 'road')}_{i}", 'position': [round(q.x, 3), round(q.y, 3), 0], 'height_m': min(height, 5.),
                                'arm_direction_enu': [round(ux / ul, 4), round(uy / ul, 4)], 'lumens': min(lumens, 3000), 'temperature_k': 3000,
                                'road_class': kind, 'mount': 'wall', 'position_source': 'road_class_spacing_prior_v2_wall'})
                    add_index(q); placed = True; break
            if not placed:
                dark_after += spacing
    if len(out) + len(existing) > 3000:
        out = out[:max(0, 3000 - len(existing))]
    return out, dict(settled_road_m=round(total), dark_road_m_before=round(dark_before), dark_road_m_after=round(dark_after),
                     scene_fixtures=len(existing), supplement_fixtures=len(out))


def ensure(scene_path):
    scene_path = Path(scene_path); sha = digest(scene_path)
    path = OUT / f'{scene_path.stem}_{sha[:16]}.json'
    if not path.exists():
        scene = json.loads(scene_path.read_text(encoding='utf-8'))
        fixtures, stats = supplement(scene)
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(version=VERSION, tool='tools/street_lighting_v2.py', scene=scene_path.name, scene_sha256=sha, stats=stats,
                                       classes={k: dict(spacing_m=v[0], height_m=v[1], lumens=v[2], arm=v[3]) for k, v in CLASSES.items()},
                                       fixtures=fixtures, scope='Road-class spacing priors in settled areas; not surveyed lamps or photometry.'),
                                  separators=(',', ':')), encoding='utf-8')
        tmp.replace(path)
    return path, digest(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); a = ap.parse_args()
    p, h = ensure(a.scene); print(p, h); print(json.loads(p.read_text())['stats'])
