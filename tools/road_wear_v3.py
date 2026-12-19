"""MIT. Street surfaces v2 road-wear sidecar: lane-centre oil drip lines conformed to the asphalt (no scene-file change).

    road_wear_v3.py data/scenes/<scene>.json [...]        (scenes with lanes_v1 + road_wear_v2)

Vehicles leak oil / coolant / rubber fines mostly between the wheel paths, so every lane gets a 0.5 m drip band on its
centreline (intensity from road class, the traffic-volume prior road_wear_v2 uses for wheel paths; stronger on controlled
approaches where traffic queues). Geometry is conformed to the rendered asphalt faces exactly like road_wear_v2 (same uv /
strength encoding: uv = [across 0..1, along m]) and clipped off carriageways that street_ground_v1 resurfaces (setts,
concrete, gravel ...). Scene files stay untouched (crowd / traffic / wildlife bind to their bytes): the layer is written to
data/road_wear_v3/<scene>_<sha12>.json and indexed by scene file stem in data/road_wear_v3/index.json together with the
asphalt vertex / triangle counts it was conformed to. TruthRoadWear.cpp draws it (M_RoadDripV2) only when those counts
match the loaded scene. Nothing is location-specific: geometry comes from the scene's lane network, intensity from road class.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from generate_road_surfaces import conformed_paint  # noqa: E402
from road_wear_v2 import _attributes, _strip  # noqa: E402

OUT = ROOT / 'data/road_wear_v3'
WIDTH_M = .5


def carriageway_cover(scene):
    """Union of street_ground_v1 carriageway layers (resurfaced: no asphalt wear drawn there)."""
    sg = scene.get('street_ground_v1') or {}
    polys = []
    for L in sg.get('layers') or []:
        if L.get('kind') != 'carriageway':
            continue
        import street_ground_v1 as SG
        rec, tris = SG.read_layer(L['file'], L.get('sha256'))
        if len(tris):
            P = np.asarray(rec['p'], float)[:, :2][tris.astype(np.int64)]
            polys.append(shapely.union_all(shapely.polygons(P)).buffer(.05))
    return shapely.union_all(polys) if polys else None


def drips(net):
    feats = []
    for l in net.links:
        if l.kind != 'lane' or l.length <= 8:
            continue
        rank = max(1, l.rank or 3)
        wear = float(np.clip(.25 + .07 * rank, .3, .85))
        end = 'b' if l.direction == 'forward' else 'a'
        cl = net.clusters.get(l.end_cluster)
        if (cl.get('control', {}).get(f'{l.edge}{end}') if cl else None) in ('signal', 'stop', 'yield'):
            wear = min(1., wear + .15)
        line = shapely.ops.substring(LineString(l.p), 2., l.length - 2.)
        if line.length > 4:
            feats.append(_strip(line, WIDTH_M, wear, 'drip'))
    return feats


def build(scene):
    from lane_network_v1 import Network
    net = Network(scene, scene['lanes_v1']['conventions'], seed=7)
    feats = [f for f in drips(net) if f.poly.is_valid and not f.poly.is_empty]
    asphalt = scene['road_surfaces']['asphalt']
    v = np.asarray(asphalt['vertices']); fc = np.asarray(asphalt['triangles']).reshape(-1, 3)
    counts = dict(asphalt_vertices=int(len(v)), asphalt_triangles=int(len(fc)))
    e1 = v[fc[:, 1], :2] - v[fc[:, 0], :2]; e2 = v[fc[:, 2], :2] - v[fc[:, 0], :2]
    keep = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-9
    fc = fc[keep]; asphalt = dict(asphalt, triangles=fc.ravel().tolist())
    footprint = shapely.union_all(shapely.polygons(v[fc, :2])).buffer(0)
    geom = shapely.union_all([f.poly for f in feats]).intersection(footprint) if feats else shapely.Polygon()
    cw = carriageway_cover(scene)
    if cw is not None and not geom.is_empty:
        geom = geom.difference(cw)
    mesh = conformed_paint(geom, asphalt, scene['terrain'])
    if mesh['vertices']:
        tree = shapely.STRtree([f.poly for f in feats]); uv, col = [], []
        for x, y, _ in mesh['vertices']:
            best = None
            for i in tree.query(Point(x, y).buffer(.05)):
                dd = feats[i].poly.distance(Point(x, y))
                if best is None or dd < best[0]:
                    best = (dd, i)
            f = feats[best[1]] if best else feats[0]
            uv.append(_attributes(f, (x, y))); col.append(round(f.strength, 3))
        mesh['uv'] = uv; mesh['strength'] = col
        mesh['vertices'] = [[round(a, 4), round(b, 4), round(c, 4)] for a, b, c in mesh['vertices']]
    audit = dict(features=len(feats), vertices=len(mesh['vertices']), triangles=len(mesh['triangles']) // 3, area_m2=round(geom.area, 1),
                 clipped_resurfaced=cw is not None)
    return {'version': 1, 'source': 'tools/road_wear_v3.py (lanes_v1 network; lane-centre drip bands, road-class intensity prior)',
            'layers': {'drips': mesh} if mesh['vertices'] else {}, 'audit': audit, **counts,
            'encoding': 'as road_wear_v2: vertices ENU m (z on the asphalt face), triangles, uv=[across 0..1, along m], strength 0..1',
            'limitations': ['Drip intensity follows road class / controlled approaches, not measured traffic or parking']}


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {'version': 1, 'scenes': {}}
    for p in map(Path, paths):
        scene = json.loads(p.read_text(encoding='utf-8'))
        if 'lanes_v1' not in scene or 'road_wear_v2' not in scene:
            print(p.stem, 'skipped (needs lanes_v1 + road_wear_v2)'); continue
        data = build(scene)
        blob = json.dumps(data, separators=(',', ':')).encode()
        sha = hashlib.sha256(blob).hexdigest()
        rel = f'data/road_wear_v3/{p.stem}_{sha[:12]}.json'
        (ROOT / rel).write_bytes(blob)
        old = index['scenes'].get(p.stem, {}).get('file')
        if old and old != rel and (ROOT / old).exists():
            (ROOT / old).unlink()
        index['scenes'][p.stem] = dict(file=rel, sha256=sha, asphalt_vertices=data['asphalt_vertices'], asphalt_triangles=data['asphalt_triangles'])
        print(p.stem, json.dumps(data['audit']))
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
