"""MIT. Wildlife v2 offline flight audit: speeds, heights, wingbeat vs speed, obstacle clearance, flock spacing, V formations.

    .venv/Scripts/python.exe tools/audit_bird_flight_v2.py <harness_out_dir> --wildlife data/wildlife/<scene>_wildlife_v1.json [--out audit_flight.json]

Inputs: <dir>/wildlife_tracks.csv (runtime / harness format) and <dir>/flight_samples.csv (harness only: per-sample flap clip rate
from the native simulation: frame,target_id,species,state,speed_mps,vz_mps,flap_hz). Checks per bird species:
  * horizontal flight speed (median / p95) against the catalogue cruise speed (speeds_mps.fly);
  * height above the flight floor (max of ground, water surface, roofs, crowns from the prepared 1 m grid) - airborne samples below
    the floor by more than 0.3 m are penetrations (failure), perched / standing birds must sit within 0.5 m of a surface;
  * wingbeat: cruise flap rate (median in level flight near cruise speed) vs Pennycuick's allometric estimate
    f = m^(3/8) g^(1/2) b^(-23/24) S^(-1/3) rho^(-3/8) (Pennycuick 2008, eq. 3.9) from typical mass / span / wing area, and the
    slow-flight rise (rate at < 60 % cruise speed / rate near cruise > 1);
  * flock spacing: nearest airborne neighbour of the same group in wingspans (min, p5);
  * V formations (formation_bird): angle between the two arms and depth of the V per sampled frame.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / 'tools'))
# typical mass (kg), wingspan (m), wing area (m2) of the modelled species (field-guide / Pennycuick tables, rounded)
MORPH = {'pigeon': (.35, .65, .065), 'sparrow': (.03, .25, .012), 'gull': (.9, 1.38, .2), 'crow': (.5, .95, .12), 'raptor': (.9, 1.25, .25),
         'duck': (1.1, .9, .1), 'heron': (1.5, 1.75, .36), 'goose': (3.3, 1.6, .3), 'goose_skein': (3.3, 1.6, .3), 'swallow': (.019, .33, .012),
         'swift': (.04, .43, .016), 'stork': (3.5, 2.0, .55), 'crane_skein': (5.0, 2.1, .6), 'starling_murmuration': (.08, .39, .018), 'vulture': (7.0, 2.4, .9)}


def pennycuick_hz(m, b, S, rho=1.2, g=9.81):
    return m ** (3 / 8) * g ** .5 * b ** (-23 / 24) * S ** (-1 / 3) * rho ** (-3 / 8)


class Floor:
    def __init__(self, doc):
        gr = doc['grid']; W, H = gr['width'], gr['height']; n = W * H
        raw = np.fromfile(ROOT / gr['file'], np.uint8)
        f32 = lambda k: np.frombuffer(raw[k * 4 * n:(k + 1) * 4 * n].tobytes(), '<f4').reshape(H, W)
        self.ground, self.level, self.top = f32(0), f32(1), f32(2)
        self.x0, self.y0, self.c, self.W, self.H = gr['x0'], gr['y0'], gr['cell_m'], W, H
        from audit_wildlife_tracks import Grid
        self.g = Grid(doc)

    def surfaces(self, x, y):
        """(n, 3) candidate surface heights: ground, water level (NaN dry), obstacle top."""
        i = np.clip(((np.asarray(x) - self.x0) / self.c).astype(int), 0, self.W - 1); j = np.clip(((np.asarray(y) - self.y0) / self.c).astype(int), 0, self.H - 1)
        inside = (np.asarray(x) > self.x0) & (np.asarray(y) > self.y0) & (np.asarray(x) < self.x0 + self.W * self.c) & (np.asarray(y) < self.y0 + self.H * self.c)
        top = np.where(self.top[j, i] > self.ground[j, i] + .05, self.top[j, i], np.nan)   # obstacle tops only (ground = bilinear like FGrid::GroundAt)
        return np.stack([self.g.ground_at(np.asarray(x, float), np.asarray(y, float)), self.level[j, i], top], 1), inside

    def at(self, x, y, r=0):
        i = np.clip(((np.asarray(x) - self.x0) / self.c).astype(int), 0, self.W - 1); j = np.clip(((np.asarray(y) - self.y0) / self.c).astype(int), 0, self.H - 1)
        f = np.maximum(self.ground[j, i], self.top[j, i])
        lv = self.level[j, i]
        f = np.where(np.isfinite(lv), np.maximum(f, lv), f)
        inside = (np.asarray(x) > self.x0) & (np.asarray(y) > self.y0) & (np.asarray(x) < self.x0 + self.W * self.c) & (np.asarray(y) < self.y0 + self.H * self.c)
        return f, inside


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--wildlife', required=True); ap.add_argument('--out')
    a = ap.parse_args(); run = Path(a.run)
    doc = json.loads(Path(a.wildlife).read_text()); fl = Floor(doc)
    df = pd.read_csv(run / 'wildlife_tracks.csv'); df = df[df['class'] == 'bird']
    fs = pd.read_csv(run / 'flight_samples.csv') if (run / 'flight_samples.csv').is_file() else None
    out = dict(species={}, failures=[])
    for sp, d in df.groupby('species'):
        e = doc['species'].get(sp, {}); cruise = float((e.get('speeds_mps') or {}).get('fly', 10)); beh = e.get('behaviour')
        air = d[d['airborne'] == 1]; rec = dict(behaviour=beh, samples=int(len(d)), airborne_fraction=round(len(air) / max(1, len(d)), 3), cruise_catalogue_mps=cruise)
        if len(air):
            hs = np.hypot(air['velocity_east_mps'], air['velocity_north_mps']).to_numpy()
            flying = air[~air['state'].isin(['takeoff', 'land'])]
            hsf = np.hypot(flying['velocity_east_mps'], flying['velocity_north_mps']).to_numpy() if len(flying) else hs
            rec['speed_mps'] = dict(median=round(float(np.median(hsf)), 2), p95=round(float(np.percentile(hsf, 95)), 2), max=round(float(hs.max()), 2))
            f, inside = fl.at(air['east_m'].to_numpy(), air['north_m'].to_numpy())
            agl = air['up_m'].to_numpy() - f
            m = inside
            rec['height_above_floor_m'] = dict(min=round(float(agl[m].min()), 2) if m.any() else None, median=round(float(np.median(agl[m])), 1) if m.any() else None,
                                               p95=round(float(np.percentile(agl[m], 95)), 1) if m.any() else None)
            tk = (air['state'] == 'takeoff').to_numpy()   # rising out from under a tree crown (crown footprint = obstacle top over the whole cell)
            pen = int(((agl < -.3) & m & ~tk).sum()); rec['penetrations'] = pen; rec['takeoff_under_crown_samples'] = int(((agl < -.3) & m & tk).sum())
            if pen:
                out['failures'].append(f'{sp}: {pen} airborne samples below the flight floor')
            # flock spacing (same group, same frame)
            ws = MORPH.get(sp, (0, .6, 0))[1]; nn = []
            cruising = air[~air['state'].isin(['takeoff', 'land'])]   # take-off / touch-down crowding at the patch is expected
            for (_g, _f), q in cruising.groupby(['group', 'frame']):
                if len(q) < 2:
                    continue
                P = q[['east_m', 'north_m', 'up_m']].to_numpy(); D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); nn.append(D.min(1))
            if nn:
                nn = np.concatenate(nn) / ws
                rec['nearest_neighbour_wingspans'] = dict(min=round(float(nn.min()), 2), p5=round(float(np.percentile(nn, 5)), 2), median=round(float(np.median(nn)), 2))
                if np.percentile(nn, 1) < .5:
                    out['failures'].append(f'{sp}: flock members closer than half a wingspan (p1 {np.percentile(nn, 1):.2f})')
            if beh == 'formation_bird':
                ang = []; frames = sorted(air['frame'].unique())[::15]
                for (_g, fr), q in air[air['frame'].isin(frames)].groupby(['group', 'frame']):
                    if len(q) < 5:
                        continue
                    v = np.array([q['velocity_east_mps'].mean(), q['velocity_north_mps'].mean()]); sv = np.linalg.norm(v)
                    if sv < 3:
                        continue
                    fw = v / sv; lf = np.array([-fw[1], fw[0]]); P = q[['east_m', 'north_m']].to_numpy(); lead = P[np.argmax(P @ fw)]
                    rel = P - lead; back = -(rel @ fw); side = rel @ lf
                    L, R = (side > .5), (side < -.5)
                    arms = [math.degrees(math.atan2(np.median(np.abs(side[k])), np.median(back[k]))) for k in (L, R) if k.sum() >= 2]
                    if arms:
                        ang.append(sum(arms) if len(arms) == 2 else arms[0])
                if ang:
                    rec['formation_v_angle_deg'] = dict(median=round(float(np.median(ang)), 1), n=len(ang))
        st = d[d['airborne'] == 0]
        if len(st):
            f, inside = fl.surfaces(st['east_m'].to_numpy(), st['north_m'].to_numpy())
            # grounded / perched birds sit on a surface: ground, water level, roof or crown top (nearest), or a wire (above all of them)
            z = st['up_m'].to_numpy(); d = z[:, None] - f
            gap = np.where(z >= np.nanmax(f, 1) - .05, z - np.nanmax(f, 1), d[np.arange(len(z)), np.nanargmin(np.abs(d), 1)])
            rec['grounded_height_above_floor_m'] = dict(min=round(float(gap[inside].min()), 2) if inside.any() else None, max=round(float(gap[inside].max()), 2) if inside.any() else None)
            below = int(((gap < -.5) & inside).sum())
            if below:
                out['failures'].append(f'{sp}: {below} grounded samples below the surface')
        if fs is not None:
            q = fs[(fs['species'] == sp) & fs['state'].isin(['fly'])]
            if len(q) > 20:
                near = q[(q['speed_mps'] > .8 * cruise) & (q['speed_mps'] < 1.2 * cruise) & (q['vz_mps'].abs() < .5)]
                slow = q[q['speed_mps'] < .6 * cruise]
                cr = float(np.median(near['flap_hz'])) if len(near) else float(np.median(q['flap_hz']))
                mm = MORPH.get(sp)
                rec['wingbeat'] = dict(cruise_hz=round(cr, 2), pennycuick_hz=round(pennycuick_hz(*mm), 2) if mm else None,
                                       slow_over_cruise=round(float(np.median(slow['flap_hz'])) / cr, 3) if len(slow) > 5 else None,
                                       corr_speed=round(float(np.corrcoef(q['speed_mps'], q['flap_hz'])[0, 1]), 3) if q['speed_mps'].std() > 1e-3 else None)
                if mm and not (.6 < cr / pennycuick_hz(*mm) < 1.6):
                    out['failures'].append(f'{sp}: cruise wingbeat {cr:.2f} Hz vs Pennycuick {pennycuick_hz(*mm):.2f} Hz')
        out['species'][sp] = rec
    out['passed'] = not out['failures']
    txt = json.dumps(out, indent=1)
    (Path(a.out) if a.out else run / 'audit_flight.json').write_text(txt + '\n')
    print(txt)
    raise SystemExit(0 if out['passed'] else 1)


if __name__ == '__main__':
    main()
