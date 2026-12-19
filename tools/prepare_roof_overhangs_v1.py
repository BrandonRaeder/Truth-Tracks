"""MIT. Roof overhangs v1: eave / rake depth per wall-ring edge of every pitched building -> scene key `roof_overhangs_v1`.

    .venv/Scripts/python.exe tools/prepare_roof_overhangs_v1.py data/scenes/<scene>.json [...] [--dry-run] [--scale 1.0]

Native: Source/TruthTracks/TruthRoofOverhangs.cpp extends the prepared roof mesh (roof_detail.vertices / triangles) past
the walls along each roof plane, with a fascia and a soffit (-TTNoRoofOverhangs or TT_ROOF_OVERHANGS=0 disables; scenes
without the key render as before).

Depth priors (not surveyed; documented in docs/INFRASTRUCTURE_V1.md, "Realism v1"):
* by building use (OSM `building`): detached houses / bungalows / chalets 0.50 m, terraces 0.30 m, apartments 0.40 m,
  barns / sheds / farm buildings 0.35 m, garages 0.30 m, churches 0.40 m, commercial / retail / industrial /
  warehouses 0.30 m; `building=yes` with a pitched roof and < 250 m2 footprint counts as a house;
* by region / climate (scene origin + biome): tropics (|lat| < 23.5) x1.5, alpine / snow (biome alpine or elevation
  > 1000 m at |lat| > 40) x1.6, East Asia x1.4, north-west Europe / Mediterranean (masonry, tight eaves) x0.6;
* OSM `roof:overhang` (metres) overrides; clamped to <= 1.2 m and <= 12 % of the footprint's short side;
* party walls: 0 where the wall edge lies within 0.6 m of another building (terraces, attached houses); elsewhere the
  depth is reduced so the eave stays 0.2 m clear of neighbouring buildings.
Flat roofs (pitch < 8 deg) get no overhang (parapets / flush edges).
"""
import argparse
import datetime
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
KEY = 'roof_overhangs_v1'

USE_DEPTH = {
    'house': .5, 'detached': .5, 'bungalow': .5, 'chalet': .6, 'cabin': .45, 'semidetached_house': .45, 'farm': .5,
    'residential': .45, 'terrace': .3, 'apartments': .4, 'dormitory': .4, 'hut': .3, 'barn': .35, 'farm_auxiliary': .35,
    'shed': .25, 'stable': .35, 'cowshed': .35, 'garage': .3, 'garages': .3, 'carport': .2, 'church': .4, 'chapel': .4,
    'temple': .7, 'shrine': .6, 'school': .4, 'commercial': .3, 'retail': .3, 'office': .3, 'industrial': .3,
    'warehouse': .3, 'hangar': .2, 'service': .25, 'kiosk': .3,
}


def region_factor(lat, lon, biome, elevation_m):
    """Climate / building-tradition multiplier on the use depth (engineering prior)."""
    a = abs(lat)
    if biome in ('alpine', 'arctic_tundra') or (elevation_m > 1000 and a > 40):
        return 1.6, 'alpine_snow'
    if a < 23.5:
        return 1.5, 'tropical'
    if 100 <= lon <= 150 and 20 <= lat <= 46:
        return 1.4, 'east_asia'
    if -11 <= lon <= 32 and 35 <= lat <= 61:
        return .6, 'europe_masonry'
    return 1.0, 'default'


def use_depth(tags, area):
    b = (tags or {}).get('building', 'yes')
    if b in USE_DEPTH:
        return USE_DEPTH[b], b
    if b == 'yes':
        return (.5, 'yes_small_pitched') if area < 250 else (.3, 'yes_large_pitched')
    return .3, 'other'


def num(v):
    try:
        x = float(str(v).split()[0])
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, IndexError):
        return None


def prepare(path, dry_run=False, scale=1.0, report=True):
    scene = json.loads(Path(path).read_text(encoding='utf-8'))
    o = scene['origin']; lat, lon = o['latitude'], o['longitude']
    bd = (((scene.get('ground_materials') or {}).get('surface_classes_v3') or {}).get('biome_detail') or {})
    rf, region = region_factor(lat, lon, bd.get('id'), float(bd.get('elevation_m') or o.get('altitude_m') or 0.))
    blds = scene.get('buildings') or []
    polys, ids = [], []
    for b in blds:
        ring = (b.get('roof_detail') or {}).get('wall_ring') or b.get('footprint') or []
        try:
            p = Polygon([q[:2] for q in ring]).buffer(0)
        except Exception:
            p = Polygon()
        polys.append(p); ids.append(b.get('id'))
    tree = shapely.STRtree(polys)
    out, stats = {}, Counter()
    for k, b in enumerate(blds):
        d = b.get('roof_detail') or {}
        ring = d.get('wall_ring')
        pitch = float(d.get('pitch_deg') or 0.)
        if not ring or len(ring) < 3 or not d.get('vertices') or not d.get('triangles'):
            stats['skip_no_detail'] += 1; continue
        if pitch < 8.:
            stats['skip_flat'] += 1; continue
        fu = (b.get('facade_detail') or {}).get('use')
        if fu == 'canopy' or b.get('open_structure_v1') or b.get('floating_v1'):
            stats['skip_open'] += 1; continue
        P = polys[k]
        if P.is_empty or P.area < 6:
            stats['skip_small'] += 1; continue
        tags = b.get('tags') or {}
        base, use = use_depth(tags, P.area)
        mapped = num(tags.get('roof:overhang'))
        depth = mapped if mapped is not None else base * rf * scale
        mrr = P.minimum_rotated_rectangle
        xy = np.asarray(mrr.exterior.coords)[:4, :2]
        short = float(min(np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])))
        depth = float(np.clip(depth, 0., min(1.2, .12 * short)))
        if depth < .08:
            stats['skip_shallow'] += 1; continue
        near = [j for j in tree.query(P.buffer(depth + .8)) if j != k and not polys[j].is_empty]
        R = np.asarray([q[:2] for q in ring], float)
        per = []
        for i in range(len(R)):
            a, c = R[i], R[(i + 1) % len(R)]
            seg = LineString([a, c])
            e = depth
            if seg.length < .05:
                per.append(0.); continue
            for j in near:
                Q = polys[j]
                # shared / party wall: most of the edge hugs the neighbour
                if seg.buffer(.6, cap_style='flat').intersection(Q.boundary).length > .5 * seg.length or Q.buffer(.05).contains(seg.centroid):
                    e = 0.; stats['party_wall_edges'] += 1; break
                # eave strip (outward side, ends trimmed 0.7 m so attached neighbours at a corner do not count)
                L_ = seg.length; t0 = min(.7, L_ * .3)
                u = (c - a) / L_; nrm = np.array([u[1], -u[0]])
                if P.contains(shapely.Point(*(0.5 * (a + c) + nrm * .05))):
                    nrm = -nrm
                a1, c1 = a + u * t0, c - u * t0
                strip = Polygon([a1, c1, c1 + nrm * (depth + .2), a1 + nrm * (depth + .2)])
                if strip.intersects(Q):
                    dist = LineString([a1, c1]).distance(Q)
                    e = min(e, max(0., dist - .2))
            per.append(round(e, 3))
        if not any(v > 0 for v in per):
            stats['skip_all_party'] += 1; continue
        out[str(b.get('id'))] = dict(depth_m=per, fascia_m=.2 if depth >= .25 else .14, use=use,
                                     source='osm roof:overhang' if mapped is not None else f'prior {use} x {region}')
        stats['buildings'] += 1; stats[f'use:{use}'] += 1
    value = dict(schema_version=1, generator='tools/prepare_roof_overhangs_v1.py',
                 prepared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                 region=region, region_factor=rf, scale=scale, buildings=out,
                 limitations=['Eave depths are use / region priors (or roof:overhang), not measured from imagery',
                              'Gutters, exposed rafter tails and brackets are not modelled; soffits are flat'])
    depths = [max(v['depth_m']) for v in out.values()]
    rep = dict(scene=Path(path).stem, region=region, factor=rf, stats=dict(stats),
               depth_m=dict(min=min(depths, default=0), median=float(np.median(depths)) if depths else 0, max=max(depths, default=0)))
    print(json.dumps(rep))
    if not dry_run:
        from scene_io_v1 import update_scene_keys
        update_scene_keys(path, {KEY: value})
        print(f'wrote {KEY} to {path}')
    rd = ROOT / 'reports' / 'infrastructure_v1' / 'roof_overhangs'
    if report:
        rd.mkdir(parents=True, exist_ok=True)
    if report:
        (rd / f'{Path(path).stem}.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--scale', type=float, default=1.0, help='multiplier on the prior depths')
    a = ap.parse_args()
    for s in a.scenes:
        prepare(s, a.dry_run, a.scale)


if __name__ == '__main__':
    main()
