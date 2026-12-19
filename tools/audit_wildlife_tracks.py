"""MIT. Audit wildlife tracks (wildlife_tracks.csv from a dataset run or tools/wildlife_sim_harness.py) against the prepared habitat raster.

Usage: .venv/Scripts/python.exe tools/audit_wildlife_tracks.py <wildlife_tracks.csv> --wildlife data/wildlife/<scene>_wildlife_v1.json
           [--species species.json] [--out audit.json]
Checks (every row / frame):
  * in_building      ground animals inside a core building footprint (birds perched on a flat roof at its top, roof spots of a
                     view-focus file, count apart as roof_perch); flying birds below a building top they are over
  * in_water         land animals standing in deep water (> wading depth: birds 0.3 m, mammals 0.65 m); swimmers off water
  * on_carriageway   ground animals on rendered asphalt (leashed dogs within 3 m of their owner = crossing with the owner, counted apart)
  * ground_contact   ground animals more than 8 cm above / below the support surface (swimmers vs the water level)
  * flock_separation flying birds of one flock closer than 0.3 wingspans (3D)
  * ground_overlap   ground animals overlapping (closer than 0.6 x the sum of their radii)
  * speed / teleport speeds above 1.5 x the species maximum, jumps between frames
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
HABITATS = ['none', 'building', 'carriageway', 'paved', 'urban_green', 'pasture', 'grassland', 'cropland', 'shrub', 'forest',
            'wetland', 'bare', 'beach', 'snow', 'water_shallow', 'water_deep', 'sea']
H = {n: i for i, n in enumerate(HABITATS)}
GROUND_STATES = {'stand', 'walk', 'trot', 'run', 'graze', 'lie', 'sit'}


class Grid:
    def __init__(self, doc):
        g = doc['grid']; self.x0, self.y0, self.c, self.W, self.H = g['x0'], g['y0'], g['cell_m'], g['width'], g['height']
        b = (ROOT / g['file']).read_bytes(); n = self.W * self.H; o = 0
        self.ground = np.frombuffer(b, '<f4', n, o).reshape(self.H, self.W); o += 4 * n
        self.level = np.frombuffer(b, '<f4', n, o).reshape(self.H, self.W); o += 4 * n
        self.top = np.frombuffer(b, '<f4', n, o).reshape(self.H, self.W); o += 4 * n
        self.hab = np.frombuffer(b, 'u1', n, o).reshape(self.H, self.W); o += n
        self.flags = np.frombuffer(b, 'u1', n, o).reshape(self.H, self.W)

    def ij(self, x, y):
        i = np.clip(np.floor((x - self.x0) / self.c).astype(int), 0, self.W - 1); j = np.clip(np.floor((y - self.y0) / self.c).astype(int), 0, self.H - 1)
        return j, i

    def ground_at(self, x, y):   # bilinear like FGrid::GroundAt
        fx = np.clip((x - self.x0) / self.c - .5, 0, self.W - 1); fy = np.clip((y - self.y0) / self.c - .5, 0, self.H - 1)
        i = np.minimum(fx.astype(int), self.W - 2); j = np.minimum(fy.astype(int), self.H - 2); u = fx - i; v = fy - j; G = self.ground
        return (G[j, i] * (1 - u) + G[j, i + 1] * u) * (1 - v) + (G[j + 1, i] * (1 - u) + G[j + 1, i + 1] * u) * v


def load_species(doc, path):
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text())
    from wildlife_sim_harness import load_models, species_rows
    rows, _, _ = species_rows(doc, load_models()[0])
    return {r['key']: dict(model=r['model'], dims=r['dims'], radius=r['radius'], speeds=r['speeds']) for r in rows}


def audit(tracks, wildlife, species_path=None, max_items=25):
    doc = json.loads(Path(wildlife).read_text()); G = Grid(doc); sp = load_species(doc, species_path)
    rows = list(csv.DictReader(open(tracks, newline='')))
    res = dict(rows=len(rows), animals=len({r['target_id'] for r in rows}), checks={}, examples=defaultdict(list))
    if not rows:
        res['passed'] = True; return res
    x = np.array([float(r['east_m']) for r in rows]); y = np.array([float(r['north_m']) for r in rows]); z = np.array([float(r['up_m']) for r in rows])
    st = np.array([r['state'] for r in rows]); air = np.array([r.get('airborne', '0') == '1' for r in rows]); spc = np.array([r['species'] for r in rows])
    own = np.array([bool(r.get('owner_id')) for r in rows]); t = np.array([float(r['time_s']) for r in rows]); tid = np.array([r['target_id'] for r in rows])
    scale = np.array([float(r.get('scale') or 1) for r in rows])
    j, i = G.ij(x, y); hab = G.hab[j, i]; lev = G.level[j, i]; gnd = G.ground_at(x, y); top = G.top[j, i]
    ground_rows = ~air & np.isin(st, list(GROUND_STATES))
    # dabbling / grazing on the water surface (water birds, geese) counts as swimming (wildlife v2)
    wbeh = {k for k, e in doc['species'].items() if e.get('behaviour') in ('water_bird', 'formation_bird', 'coastal_bird')}
    swim = (st == 'swim') | ((st == 'graze') & np.isin(spc, list(wbeh)) & np.isfinite(lev) & (np.abs(z - lev) < .1))
    ground_rows = ground_rows & ~swim
    bird = np.array([sp.get(s, {}).get('dims', {}).get('wingspan', 0) > 0 for s in spc])

    def ex(name, mask, extra=None):
        idx = np.flatnonzero(mask)[:max_items]
        res['examples'][name] = [dict(t=round(float(t[k]), 3), id=str(tid[k]), species=str(spc[k]), state=str(st[k]), xyz=[round(float(x[k]), 2), round(float(y[k]), 2), round(float(z[k]), 2)],
                                      **({'value': round(float(extra[k]), 3)} if extra is not None else {})) for k in idx]
        return int(mask.sum())
    # building
    roof = ground_rows & bird & (hab == H['building']) & (np.abs(z - top) <= .4) & (z > gnd + 2.)   # perched on the roof (TruthWildlifeSim spot kind 2)
    # wildlife v2 perches: tree crowns (kind 3, z ~ crown top - 0.3) and overhead wires (kind 4, above every obstacle top of the cell)
    perch = ground_rows & bird & ~roof & (z > gnd + 2.) & ((np.abs(z - top) <= .5) | (z > top + .5))
    in_b = ground_rows & (hab == H['building']) & ~roof; through = air & (hab == H['building']) & (z < top - .1)
    res['checks']['in_building'] = dict(ground=ex('in_building', in_b), flight_through_roof=ex('flight_through_roof', through), roof_perch=int(roof.sum()), tree_or_wire_perch=int(perch.sum()))
    # water
    depth = np.where(np.isfinite(lev), lev - gnd, 0.)
    wade = np.where(bird, .3, .65)
    wet = ground_rows & ((np.isin(hab, [H['water_deep'], H['sea']]) & np.isfinite(lev)) | (depth > wade))
    off_water = swim & ~np.isfinite(lev)
    res['checks']['in_water'] = dict(land_animal_in_deep_water=ex('in_water', wet, depth), swimmer_off_water=ex('swimmer_off_water', off_water))
    # carriageway
    road = ground_rows & (hab == H['carriageway'])
    res['checks']['on_carriageway'] = dict(animals=ex('on_carriageway', road & ~own), leashed_dog_with_owner=int((road & own).sum()))
    # ground contact
    err = np.where(swim, z - lev, np.where(roof, z - top, np.where(perch, 0., z - gnd)))
    # leashed dogs stand on the crowd's 0.5 m walking-surface raster (kerbs, sidewalk meshes) like their owners: 0.3 m tolerance vs this 1 m grid
    bad = (ground_rows | swim) & np.isfinite(err) & (np.abs(err) > np.where(own, .3, .08))
    res['checks']['ground_contact'] = dict(violations=ex('ground_contact', bad, err), max_abs_m=round(float(np.nanmax(np.abs(np.where((ground_rows | swim) & ~own, err, 0)))), 3),
                                           leashed_dog_max_abs_m=round(float(np.nanmax(np.abs(np.where(ground_rows & own, err, 0)))), 3))
    under = air & (z < gnd - .05)
    res['checks']['flight_underground'] = ex('flight_underground', under)
    # per frame: flock separation + ground overlap
    frames = defaultdict(list)
    for k, r in enumerate(rows):
        frames[r['frame']].append(k)
    sep_min = []; sep_bad = np.zeros(len(rows), bool); ov_bad = np.zeros(len(rows), bool); worst_sep = 1e9
    grp = np.array([r['group'] for r in rows])
    for fr, ks in frames.items():
        ks = np.array(ks)
        a = ks[air[ks]]
        if len(a) > 1:
            P = np.column_stack((x[a], y[a], z[a]))
            for g in np.unique(grp[a]):
                m = a[grp[a] == g]
                if len(m) < 2:
                    continue
                Q = np.column_stack((x[m], y[m], z[m])); D = np.linalg.norm(Q[:, None] - Q[None], axis=2); np.fill_diagonal(D, np.inf)
                ws = np.array([sp.get(s, {}).get('dims', {}).get('wingspan', .5) for s in spc[m]]) * scale[m]
                rel = D / ws[:, None]
                worst_sep = min(worst_sep, float(rel.min())); sep_min.append(float(rel.min()))
                sep_bad[m[(rel < .3).any(1)]] = True
        gr_ = ks[ground_rows[ks] | swim[ks]]
        if len(gr_) > 1:
            Q = np.column_stack((x[gr_], y[gr_])); D = np.linalg.norm(Q[:, None] - Q[None], axis=2); np.fill_diagonal(D, np.inf)
            rad = np.array([sp.get(s, {}).get('radius', .3) for s in spc[gr_]]) * scale[gr_]
            ov_bad[gr_[(D < .6 * (rad[:, None] + rad[None])).any(1)]] = True
    res['checks']['flock_separation'] = dict(violations=ex('flock_separation', sep_bad), min_distance_wingspans=round(worst_sep, 3) if sep_min else None,
                                             median_min_distance_wingspans=round(float(np.median(sep_min)), 3) if sep_min else None)
    res['checks']['ground_overlap'] = dict(violations=ex('ground_overlap', ov_bad))
    # speed / continuity
    vmax = {k: max(v.get('speeds', {}).values() or [10]) for k, v in sp.items()}
    order = np.lexsort((t, tid)); jumps = np.zeros(len(rows), bool); fast = np.zeros(len(rows), bool); speed = np.zeros(len(rows))
    for a_, b_ in zip(order[:-1], order[1:]):
        if tid[a_] != tid[b_] or t[b_] <= t[a_]:
            continue
        dt = t[b_] - t[a_]; d = math.dist((x[a_], y[a_], z[a_]), (x[b_], y[b_], z[b_])); v = d / dt; speed[b_] = v
        lim = vmax.get(spc[b_], 10) * 1.5 + .5
        fast[b_] = v > lim; jumps[b_] = d > lim * dt * 2 + .3
    res['checks']['speed'] = dict(too_fast=ex('too_fast', fast & ~jumps, speed), teleports=ex('teleport', jumps, speed))
    per_species = defaultdict(lambda: dict(rows=0, airborne=0, states=defaultdict(int)))
    for k in range(len(rows)):
        e = per_species[spc[k]]; e['rows'] += 1; e['airborne'] += int(air[k]); e['states'][st[k]] += 1
    res['per_species'] = {k: dict(v, states=dict(v['states'])) for k, v in per_species.items()}
    c = res['checks']
    res['passed'] = bool(c['in_building']['ground'] == 0 and c['in_building']['flight_through_roof'] == 0 and c['in_water']['land_animal_in_deep_water'] == 0
                         and c['in_water']['swimmer_off_water'] == 0 and c['on_carriageway']['animals'] == 0 and c['ground_contact']['violations'] == 0
                         and c['flight_underground'] == 0 and c['flock_separation']['violations'] == 0 and c['speed']['teleports'] == 0
                         and c['ground_overlap']['violations'] <= .002 * len(rows))
    res['examples'] = {k: v for k, v in res['examples'].items() if v}
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument('tracks'); p.add_argument('--wildlife', required=True); p.add_argument('--species'); p.add_argument('--out')
    a = p.parse_args()
    r = audit(a.tracks, a.wildlife, a.species)
    text = json.dumps(r, indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(json.dumps({k: r[k] for k in ('rows', 'animals', 'checks', 'passed')}, indent=1))
    raise SystemExit(0 if r['passed'] else 1)


if __name__ == '__main__':
    main()
