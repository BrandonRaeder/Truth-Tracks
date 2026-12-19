"""MIT. Trails & barriers v1: writes the scene key `trails_barriers_v1` (tools/scene_io_v1.py) + TTR1 ribbon layers.

    .venv/Scripts/python.exe tools/prepare_trails_barriers_v1.py data/scenes/<scene>.json [...] [--network] [--dry-run] [--plot]

Read natively by Source/TruthTracks/TruthTrailsBarriers.cpp (material M_TrailSurfaceV1 / M_BarrierV1 from
tools/author_trails_barriers_v1.py). Sources: the scene's own OSM map extract (tools/trails_barriers_v1.osm_extract), the
scene imagery + GroundClassV3 calibration (colour), rendered terrain (tools/scene_qa_v1.SceneModel: steps, retaining walls,
water), surface_classes_v3 class weights (canopy / forest floor -> roots, regional bare-ground and rock colour) and biome.
Report: reports/trails_barriers_v1/<scene>.json (+ --plot PNG top view).
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, MultiLineString, Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import trails_barriers_v1 as TB  # noqa: E402

KEY = TB.VERSION
REPORTS = ROOT / 'reports' / KEY
BARRIER_WAYS = ('fence', 'wall', 'retaining_wall', 'city_wall', 'hedge', 'guard_rail', 'cable_barrier', 'jersey_barrier', 'handrail')
GATES = ('gate', 'swing_gate', 'sliding_gate', 'wicket_gate', 'hampshire_gate', 'kissing_gate', 'stile', 'lift_gate', 'cattle_grid')


def log(*a):
    print(*a, flush=True)


def lines_of(g):
    if g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g]
    if g.geom_type in ('MultiLineString', 'GeometryCollection'):
        return [x for x in g.geoms if x.geom_type == 'LineString']
    return []


class Ctx:
    def __init__(self, path, network=False):
        t0 = time.time()
        self.path = Path(path)
        self.scene = scene = json.loads(self.path.read_text(encoding='utf-8'))
        self.name = self.path.stem
        o = scene['origin']; self.lat0, self.lon0 = o['latitude'], o['longitude']
        import scene_qa_v1
        self.qa = scene_qa_v1.SceneModel(scene, self.path)
        t = scene['terrain']
        self.core = shapely.box(t['west_m'] + 3, t['south_m'] + 3, t['east_m'] - 3, t['north_m'] - 3)
        payload, self.osm_source = TB.osm_extract(scene, network)
        self.nodes, self.ways = TB.parse_osm(payload)
        from prepare_scene import local_point
        self.local = lambda lat, lon: local_point(lat, lon, self.lat0, self.lon0, None)[:2]
        self.xy = {nid: np.array(self.local(la, lo)) for nid, (la, lo, _) in self.nodes.items()}
        sc = ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {})
        bd = sc.get('biome_detail') or {}
        self.biome = bd.get('id') or 'temperate'
        self.aridity = bd.get('aridity') or 'humid'
        self.arid = self.aridity == 'arid'
        self.alpine = self.biome in ('alpine', 'arctic_tundra') or (bd.get('elevation_m') or 0) > (bd.get('treeline_m') or 1e9) - 150
        self.classes = {c['name']: c for c in sc.get('classes') or []}
        self.gain = {n: float(np.clip(float((c.get('tint_calibration') or {}).get('gain') or 1.) ** .6, .4, 2.)) for n, c in self.classes.items()}
        self._weights(sc)
        from prepare_street_ground_v1 import Imagery, Tint
        self.imagery = Imagery(scene); self.tint = Tint(scene)
        self._regional()
        # building cover (rural / built-up) on the QA grid, 60 m window
        from scipy.ndimage import uniform_filter
        self.bcov = uniform_filter((self.qa.bld_id > 0).astype(np.float32), size=max(3, int(round(60 / self.qa.g.cell))), mode='constant')
        roads = []
        for r in scene.get('roads') or []:
            pts = [p[:2] for p in r.get('points') or []]
            if len(pts) >= 2:
                roads.append(LineString(pts).buffer(float(r.get('width_m') or 6.) / 2, cap_style='flat'))
        self.road_ids = {str(r.get('id', '')).replace('osm_way_', '') for r in scene.get('roads') or []}
        self.roads = shapely.union_all(roads) if roads else shapely.Polygon()
        self.bld = shapely.union_all([p.buffer(.3) for p in self.qa.bld_polys]) if len(self.qa.bld_polys) else shapely.Polygon()
        log(f'{self.name}: biome={self.biome}/{self.aridity} alpine={self.alpine} osm={self.osm_source["kind"]} nodes={len(self.nodes)} '
            f'ways={len(self.ways)} imagery={"%.2f m" % self.imagery.px if self.imagery.ok else "coarse"} {time.time() - t0:.1f}s')

    # ---- rasters
    def _weights(self, sc):
        self.W = None
        ws = sc.get('weights') or []
        if len(ws) == 4 and all((ROOT / w['file']).is_file() for w in ws):
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            self.W = [np.asarray(Image.open(ROOT / w['file']).convert('RGBA')) for w in ws[:2]]
            self.wext = sc['extent_m']

    def weight(self, xy, cls):
        """surface_classes_v3 weight 0-1 of a class at points (nearest)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if self.W is None:
            return np.zeros(len(xy))
        order = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel']
        k = order.index(cls); img = self.W[k // 4]; H, Wd = img.shape[:2]; e = self.wext
        j = np.clip(((xy[:, 0] - e['west_m']) / (e['east_m'] - e['west_m']) * Wd).astype(int), 0, Wd - 1)
        i = np.clip(((e['north_m'] - xy[:, 1]) / (e['north_m'] - e['south_m']) * H).astype(int), 0, H - 1)
        return img[i, j, k % 4] / 255.

    def _regional(self):
        """Regional colours from the scene's own calibrated tint: bare ground (soil/gravel/sand dominant) and rock."""
        self.regional = {}
        if self.W is None or not self.tint.ok:
            return
        rng = np.random.default_rng(7)
        e = self.wext
        xy = np.column_stack((rng.uniform(e['west_m'], e['east_m'], 200000), rng.uniform(e['south_m'], e['north_m'], 200000)))
        bare = self.weight(xy, 'soil') + self.weight(xy, 'gravel') + self.weight(xy, 'sand')
        rock = self.weight(xy, 'rock')
        for name, m in (('bare', bare > .6), ('rock', rock > .6)):
            if m.sum() >= 300:
                c = self.tint.at(xy[m])
                self.regional[name] = np.median(c, axis=0)

    def ground(self, xy):
        return self.qa.rendered(np.asarray(xy, float).reshape(-1, 2))

    def urban(self, xy):
        v = self.qa.g.at(self.bcov, np.asarray(xy, float).reshape(-1, 2), fill=0.)
        return float(np.nanmax(v)) > .04 if len(v) else False

    def ring(self, line):
        """Median calibrated ground tint (linear) 1-3 m either side of a trail window, else None."""
        L = line.length
        if L < .2:
            return None
        n = max(2, int(L))
        pts = np.asarray([line.interpolate(k / (n - 1) * L).coords[0] for k in range(n)])[:, :2]
        t = np.gradient(pts, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nr = np.column_stack((-t[:, 1], t[:, 0]))
        q = np.vstack([pts + nr * d for d in (-3., -2., -1.2, 1.2, 2., 3.)])
        c = self.tint.at(q)
        return None if c is None or not len(c) else np.median(c, axis=0)

    def colour(self, line, spec, under_canopy):
        """Linear albedo for a trail window: imagery lit median (resolved, open sky) -> regional tint -> prior."""
        surface = spec['surface']; cls = TB.GROUND[surface]
        if self.imagery.ok and not under_canopy and spec['width'] >= 3 * self.imagery.px:
            c = self.imagery.colour(line.buffer(max(.2, spec['width'] * .35), cap_style='flat'), min_px=12)
            if c is not None:
                c = np.asarray(c) * self.gain.get(cls, 1.)
                green = c[1] > 1.12 * c[0] and c[1] > 1.15 * c[2]
                if not green or surface == 'grass':
                    return TB.clamp_albedo(c, surface), 'imagery'
        if surface in ('soil', 'mud', 'fine_gravel') and self.tint.ok:
            # v3: the tread is the surrounding soil, compacted: the ground's own calibrated tint in a 1-3 m ring either side
            # (what GroundClassV3 draws next to the trail), x1.2 luminance, 25 % less saturated, albedo bounded 0.05-0.18
            # (fine gravel up to 0.24). Green rings (meadow, canopy-coloured tint) fall through to the soil priors below.
            ring = self.ring(line)
            if ring is not None and not (ring[1] > 1.08 * ring[0] and ring[1] > 1.1 * ring[2]):
                y = float(TB.lum(ring))
                if y > 1e-4:
                    m = ring.mean(); c = m + (ring - m) * .75
                    hi = .24 if surface == 'fine_gravel' else .18
                    c = c * float(np.clip(y * 1.2, .05, hi)) / max(float(TB.lum(c)), 1e-4)
                    return np.clip(c, .01, .9), 'local_ground_ring'
        if under_canopy and surface not in ('asphalt', 'concrete', 'paving', 'rock'):
            # Under a closed canopy the photo shows crowns, and the open-ground regional colour is not the forest soil (v1
            # took the hue of the regional bare ground: Melakwa grey talus turned its dirt trails grey). Compacted,
            # humus-stained forest soil: a warm brown prior (albedo ~0.10); the litter itself comes from the ground class
            # through the soft margin / litter openings of the decal.
            forest_soil = {'gravel': (.17, .14, .11), 'fine_gravel': (.18, .15, .11), 'grass': (.09, .085, .05)}.get(surface, (.15, .10, .065))
            return TB.clamp_albedo(np.asarray(forest_soil), surface), 'forest_soil_prior'
        base = self.regional.get('rock' if surface == 'rock' else 'bare')
        if base is not None and surface in ('soil', 'mud') and not (base[0] > base[2] * 1.25 and base[0] > base[1] * 1.04):
            # grey regional ground (talus, salt, paved cores) never paints a dirt tread grey: soil hue, bounded regional luminance
            y = float(np.clip(TB.lum(base) * (.6 if surface == 'mud' else .8), .07, .24))
            c = np.asarray(TB.PRIOR[surface][0], float); c = c * y / float(TB.lum(c))
            return TB.clamp_albedo(c, surface), 'soil_hue_regional_luminance'
        if base is not None and surface not in ('asphalt', 'concrete', 'paving'):
            tone = {'gravel': 1.12, 'fine_gravel': 1.18, 'sand': 1.3, 'mud': .6, 'grass': .8}.get(surface, 1.)
            c = np.asarray(base) * tone * (.78 if under_canopy else 1.)
            if surface == 'grass':
                c = c * np.array([.85, 1.05, .7])
            return TB.clamp_albedo(c, surface), 'regional_tint' + ('_canopy' if under_canopy else '')
        prior = np.asarray(TB.PRIOR[surface][0], float)
        if self.arid and surface in ('soil', 'gravel', 'fine_gravel'):
            prior = prior * np.array([1.45, 1.3, 1.15])
        return TB.clamp_albedo(prior * (.8 if under_canopy else 1.), surface), 'prior'


# ------------------------------------------------------------------------------------------------- trails
def build_trails(ctx):
    layers = defaultdict(lambda: dict(xy=[], uv=[], rgba=[], tris=[], n=0, ways=0, length=0.))
    clearance, tracks, pieces, stats = [], [], defaultdict(list), Counter()
    colour_src = Counter()
    for wi, (wid, tags, refs, geom) in enumerate(ctx.ways):
        if tags.get('highway') not in TB.TRAIL_HIGHWAYS or wid in ctx.road_ids or len(geom) < 2:
            continue
        xy = np.array([ctx.local(a, b) for a, b in geom])
        line = LineString(xy)
        if not line.intersects(ctx.core):
            continue
        urban = ctx.urban(xy[::max(1, len(xy) // 8)])
        spec = TB.trail_spec(tags, dict(urban=urban, arid=ctx.arid, alpine=ctx.alpine))
        if spec is None:
            stats['skipped_' + str(tags.get('highway'))] += 1
            continue
        if spec['paved'] and spec['kind'] != 'steps' and ctx.scene.get('pedestrian_surfaces'):
            stats['skipped_paved_pedestrian_surfaces'] += 1          # drawn by the opt-in pedestrian surfaces stage
            continue
        stats[f"{spec['kind']}:{spec['surface']}"] += 1
        g = line.intersection(ctx.core)
        if spec['kind'] in ('track', 'path'):
            g = g.difference(ctx.roads)
        g = g.difference(ctx.bld)
        for part in lines_of(g):
            if part.length < 1.0:
                continue
            p = np.asarray(part.coords)[:, :2]
            if spec['kind'] == 'boardwalk':
                for k, v in TB.boardwalk_pieces(p, max(1.2, spec['width']), None).items():
                    pieces[k] += v
                layers_len = part.length
                stats['boardwalk_m'] += layers_len
                continue
            if spec['kind'] == 'steps':
                for k, v in TB.steps_pieces(p, spec['width'], ctx.ground, TB.PRIOR[spec['surface']][0], spec['paved']).items():
                    pieces[k] += v
                stats['steps_m'] += part.length
            q, s = TB.resample(p, .75 if spec['width'] < 2.5 else 1.25)
            hw, fe = spec['width'] / 2, spec['feather']
            wander, wf = TB.meander(q, s, spec['width'], wid, spec['highway'] in TB.MEANDER and not spec['paved'] and spec['kind'] == 'path')
            q = q + TB.normals(q) * wander[:, None]
            hws = hw * wf
            V, across, along, T = TB.tread_ribbon(q, s, hws, fe)
            K = len(TB.COLUMNS)
            # never over the carriageway / drawn sidewalks (sidewalks mapped as separate footways without footway=sidewalk)
            on_road = (ctx.qa.g.at(ctx.qa.asphalt.astype(np.float32), q, fill=0.) > .5) | (ctx.qa.g.at(ctx.qa.sidewalk.astype(np.float32), q, fill=0.) > .5)
            keep_seg = ~(on_road[:-1] & on_road[1:])
            if not keep_seg.any():
                stats['skipped_on_road_surfaces'] += 1
                continue
            T = T[np.repeat(keep_seg, 2 * (K - 1))]
            # per-station attributes
            forest = ctx.weight(q, 'forest_floor')
            canopy = forest > .45
            z = ctx.ground(q)
            grade = np.degrees(np.arctan(np.abs(np.gradient(z, s)) if len(s) > 1 else np.zeros(len(s))))
            nrm = TB.normals(q)
            cross = np.degrees(np.arctan(np.abs(ctx.ground(q + nrm * 1.5) - ctx.ground(q - nrm * 1.5)) / 3.))
            slope = np.maximum(grade, cross)
            rocky = np.clip(spec['rocky'] + np.clip((grade - 14.) / 25., 0, .5) * (0. if spec['paved'] else 1.), 0, 1)
            base_wet = {'humid': .55, 'semi_arid': .2, 'arid': .02}.get(ctx.aridity, .4) if not spec['paved'] else .1
            wet = np.clip(base_wet * (1 - np.clip((slope - 2.) / 6., 0, 1)) + (.4 if spec['surface'] == 'mud' else 0.), 0, 1)
            if ctx.alpine and ctx.aridity != 'humid':
                wet *= .5
            # colour: windows of ~8 m along the way, smoothed
            cols = np.zeros((len(q), 3))
            win = 8.
            nw = max(1, int(math.ceil(s[-1] / win)))
            wcol, wsrc = [], []
            for k in range(nw):
                seg = shapely.ops.substring(part, k * win, min((k + 1) * win, part.length)) if nw > 1 else part
                m = (s >= k * win) & (s <= (k + 1) * win)
                c, src = ctx.colour(seg, spec, bool(canopy[m].mean() > .5) if m.any() else False)
                colour_src[src] += 1; wcol.append(c); wsrc.append(src)
            wcol = np.asarray(wcol)
            if len(wcol) >= 3:                                     # running median of 3 windows: no colour jumps along the way
                pad = np.vstack([wcol[:1], wcol, wcol[-1:]])
                wcol = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
            centres = (np.arange(nw) + .5) * win
            for ch in range(3):
                cols[:, ch] = np.interp(s, centres, wcol[:, ch])
            soft = spec['surface'] in ('soil', 'mud', 'fine_gravel', 'gravel', 'grass') and not spec['paved']
            flags = ((forest > .35) & (spec['surface'] in ('soil', 'mud'))) * 1 + (2 if spec['paved'] else 0) + (canopy & soft) * 4
            # relative treads: the decal blends toward the trail colour (soil from the surrounding ground / forest soil)
            # instead of replacing the rendered ground, so the tread stays the same soil, lighter and less saturated
            relative = (spec['surface'] in ('soil', 'mud') and not spec['paved'] and sum(1 for x in wsrc if x != 'imagery') * 2 > len(wsrc))
            flags = flags + (8 if relative else 0)
            rgb = TB.encode_rgb(cols)
            st = np.repeat(np.arange(len(q)), K)
            uv = np.column_stack((across, np.mod(along, 64.), hws[st], np.full(len(V), fe),
                                  np.full(len(V), spec['ruts']), np.full(len(V), spec['strip']), rocky[st], wet[st]))
            rgba = np.column_stack((rgb[st], np.asarray(flags)[st] if np.ndim(flags) else np.full(len(V), flags))).astype(np.uint8)
            key = (TB.scan_for(spec['surface'], ctx.arid), spec['label'], spec['surface'])
            L = layers[key]
            L['xy'].append(V); L['uv'].append(uv); L['rgba'].append(rgba); L['tris'].append(T + L['n']); L['n'] += len(V)
            L['ways'] += 1; L['length'] += part.length; L['relative'] = L.get('relative', 0) + (1 if relative else -1)
            sel = np.r_[np.arange(0, len(q), 2), [len(q) - 1]] if len(q) > 2 else np.arange(len(q))
            sel = np.unique(sel)
            cp = q[sel]
            # rel / tw / fe: soil treads GroundClassV3 draws pixel-exact (TruthTrailsTreadMask): tread half widths per point
            clearance.append(dict(p=[round(float(v), 2) for v in np.asarray(cp).ravel()], hw=round(hw * 1.05 + .1 * fe, 3), strip=round(spec['strip'] * .8, 3),
                                  label=spec['label'], rel=bool(relative), tw=[round(float(v), 3) for v in hws[sel]], fe=round(fe, 3)))
            if spec['kind'] == 'track':
                tracks.append(dict(id=f'osm_way_{wid}', p=[round(float(v), 2) for v in np.asarray(cp).ravel()], width_m=spec['width'],
                                   speed_mps=round(spec['speed_mps'], 2), surface=spec['surface'], tracktype=tags.get('tracktype')))
            stats['m_' + spec['kind']] += part.length
    return layers, clearance, tracks, pieces, stats, colour_src


# ------------------------------------------------------------------------------------------------- barriers
def build_barriers(ctx):
    pieces, stats = defaultdict(list), Counter()
    node_ways = defaultdict(list)
    for wid, tags, refs, geom in ctx.ways:
        for r in refs:
            node_ways[r].append((wid, tags, refs))
    rock = ctx.regional.get('rock')
    stone_c = TB.clamp_albedo(rock, 'rock') if rock is not None else np.array([.22, .21, .19])
    gates_done = set()

    def gate_width(nid, tags):
        w = TB.number(tags.get('width')) or TB.number(tags.get('maxwidth'))
        if w:
            return min(w, 8.)
        hws = [t.get('highway') for _, t, _ in node_ways[nid] if t.get('highway')]
        if any(h in ('track', 'service', 'unclassified', 'residential', 'tertiary') for h in hws):
            return 3.6
        return 1.2 if hws else 3.0

    for wid, tags, refs, geom in ctx.ways:
        b = tags.get('barrier') or ('city_wall' if tags.get('historic') == 'citywalls' else None)
        if b not in BARRIER_WAYS or len(geom) < 2:
            continue
        xy = np.array([ctx.local(a, c) for a, c in geom])
        line = LineString(xy)
        if not line.intersects(ctx.core):
            continue
        urban = ctx.urban(xy[::max(1, len(xy) // 8)])
        c = TB.colour_tag(tags.get('colour'))
        # gaps for gates on this barrier line
        gaps = []
        for r in refs:
            nt = ctx.nodes[r][2]
            if nt.get('barrier') in GATES and r in ctx.xy:
                s = line.project(Point(ctx.xy[r]))
                w = gate_width(r, nt)
                gaps.append((s, w, r, nt))
        g = line
        for s, w, r, nt in gaps:
            a = line.interpolate(max(0., s - w / 2)); e = line.interpolate(min(line.length, s + w / 2))
            g = g.difference(LineString([a, e]).buffer(.05, cap_style='flat'))
        g = g.intersection(ctx.core).difference(ctx.bld) if b not in ('retaining_wall', 'city_wall') else g.intersection(ctx.core)
        if b in ('fence', 'cable_barrier', 'handrail'):
            kind = TB.fence_kind(tags, dict(urban=urban)) if b == 'fence' else ('wire' if b == 'cable_barrier' else 'bars')
            h = TB.number(tags.get('height'), {'chain_link': 1.8, 'boards': 1.8, 'pickets': 1.0, 'rails': 1.2, 'bars': 1.2 if b == 'fence' else 1.0,
                                               'panel': 2.0, 'masonry': 1.6, 'hedge': 1.5}.get(kind, 1.2))
            h = float(min(max(h, .4), 6.))
            stats[f'fence:{kind}'] += 1
            for part in lines_of(g):
                p = np.asarray(part.coords)[:, :2]
                if kind == 'hedge':
                    got = TB.hedge_pieces(p, h, TB.number(tags.get('width'), 1.0), wid)
                elif kind == 'masonry':
                    got = TB.wall_pieces(p, 'brick', h, .25, c or TB.BRICK)
                else:
                    got = TB.fence_pieces(p, kind, h, c, wid)
                for k, v in got.items():
                    pieces[k] += v
                stats['m_fence'] += part.length
        elif b == 'hedge':
            h = float(min(max(TB.number(tags.get('height'), 1.6), .5), 6.))
            w = float(min(max(TB.number(tags.get('width'), 1.0 if h < 2.5 else 1.6), .4), 5.))
            for part in lines_of(g):
                for k, v in TB.hedge_pieces(np.asarray(part.coords)[:, :2], h, w, wid).items():
                    pieces[k] += v
                stats['m_hedge'] += part.length
        elif b in ('guard_rail',):
            for part in lines_of(g):
                for k, v in TB.guard_rail_pieces(np.asarray(part.coords)[:, :2], c).items():
                    pieces[k] += v
                stats['m_guard_rail'] += part.length
        elif b == 'jersey_barrier':
            for part in lines_of(g):
                for k, v in TB.wall_pieces(np.asarray(part.coords)[:, :2], 'concrete', .85, .6, c or TB.CONCRETE).items():
                    pieces[k] += v
                stats['m_wall'] += part.length
        else:
            mat, h, t = TB.wall_spec(tags, dict(urban=urban))
            col = c or (stone_c if mat in ('stone', 'dry_stone') else (TB.BRICK if mat == 'brick' else TB.CONCRETE))
            for part in lines_of(g):
                p = np.asarray(part.coords)[:, :2]
                if b == 'retaining_wall':
                    pts, tan = TB.stations(p, 2.0)
                    if len(pts) < 2:
                        continue
                    n = np.column_stack((-tan[:, 1], tan[:, 0]))
                    gl, gr, gc = ctx.ground(pts + n * 1.2), ctx.ground(pts - n * 1.2), ctx.ground(pts)
                    top = np.maximum(gl, gr) + .15
                    bot = np.minimum(gl, gr) - .3
                    tagged = TB.number(tags.get('height'))
                    if tagged:
                        top = np.maximum(top, bot + .3 + tagged)
                    group = 'wall_stone' if mat == 'stone' else 'wall_concrete'
                    for i in range(len(pts) - 1):
                        z0 = min(bot[i] - gc[i], bot[i + 1] - gc[i + 1])
                        hh = max(top[i] - gc[i], top[i + 1] - gc[i + 1]) - z0
                        if hh > 12:
                            continue                       # DEM artefact (cliff edge / building): no 12 m+ retaining walls
                        pieces[group].append(TB.piece(pts[i], pts[i + 1], z0, hh, t, col))
                    stats['m_retaining_wall'] += part.length
                    continue
                for k, v in TB.wall_pieces(p, mat, h, t, col).items():
                    pieces[k] += v
                stats['m_wall'] += part.length
        # gate leaves in the gaps
        for s, w, r, nt in gaps:
            if r in gates_done or not ctx.core.contains(Point(ctx.xy[r])):
                continue
            gates_done.add(r)
            a = np.asarray(line.interpolate(s).coords[0]); d = np.asarray(line.interpolate(min(line.length, s + .5)).coords[0]) - np.asarray(line.interpolate(max(0, s - .5)).coords[0])
            d /= max(np.linalg.norm(d), 1e-9)
            kind = TB.fence_kind(tags, dict(urban=urban)) if b == 'fence' else 'masonry'
            got = TB.lift_gate_pieces(a, d, w, None) if nt.get('barrier') == 'lift_gate' else TB.gate_pieces(a, d, w, kind if kind != 'boards' else 'boards', None)
            for k, v in got.items():
                pieces[k] += v
            stats['gate:' + nt.get('barrier')] += 1
    # gate / cattle-grid nodes on highways without a mapped barrier line
    for nid, (la, lo, nt) in ctx.nodes.items():
        bn = nt.get('barrier')
        if bn not in GATES or nid in gates_done or nid not in ctx.xy or not ctx.core.contains(Point(ctx.xy[nid])):
            continue
        hw = [(t, rf) for _, t, rf in node_ways[nid] if t.get('highway')]
        if not hw:
            continue
        t, rf = hw[0]
        i = rf.index(nid)
        a = ctx.xy[nid]; nb = ctx.xy.get(rf[min(i + 1, len(rf) - 1)] if i + 1 < len(rf) else rf[i - 1])
        if nb is None:
            continue
        d = (nb - a) if i + 1 < len(rf) else (a - nb)
        d = d / max(np.linalg.norm(d), 1e-9)
        n = np.array([-d[1], d[0]])
        spec = TB.trail_spec(t, dict(urban=False)) or {}
        width = TB.number(nt.get('width')) or max(spec.get('width', 0.) + .6, gate_width(nid, nt))
        if bn == 'cattle_grid':
            got = TB.cattle_grid_pieces(a, d, min(width, 6.))
        elif bn == 'lift_gate':
            got = TB.lift_gate_pieces(a, n, width, None)
        elif bn in ('stile', 'kissing_gate'):
            got = TB.gate_pieces(a, n, 1.1, 'rails', None, h=1.1)
        else:
            got = TB.gate_pieces(a, n, width, 'wire' if not ctx.urban([a]) else 'bars', None)
        for k, v in got.items():
            pieces[k] += v
        gates_done.add(nid)
        stats['node_gate:' + bn] += 1
    return pieces, stats


# ------------------------------------------------------------------------------------------------- furniture
def build_furniture(ctx, trail_lines):
    pieces, stats = defaultdict(list), Counter()
    tree = shapely.STRtree(trail_lines) if trail_lines else None
    crowd_benches = any(k.startswith('crowd') for k in ctx.scene)       # crowd v3 seats its own CC0 benches
    for nid, (la, lo, t) in ctx.nodes.items():
        kind = None
        if t.get('leisure') == 'picnic_table':
            kind = 'picnic'
        elif t.get('amenity') == 'bench' and not crowd_benches:
            kind = 'bench'
        elif t.get('tourism') == 'information' and t.get('information') in ('guidepost', 'route_marker'):
            kind = 'guidepost'
        elif t.get('tourism') == 'information' and t.get('information') in ('board', 'map'):
            kind = 'board'
        elif t.get('man_made') == 'cairn':
            kind = 'cairn'
        if kind is None or nid not in ctx.xy:
            continue
        a = ctx.xy[nid]
        if not ctx.core.contains(Point(a)) or ctx.qa.g.at(ctx.qa.bld_id, a[None, :], fill=0)[0] > 0:
            continue
        yaw = 6.28 * TB.h01('fy', nid)
        if tree is not None:
            j = tree.nearest(Point(a))
            ln = trail_lines[j]
            if ln.distance(Point(a)) < 25:
                s = ln.project(Point(a)); f = np.asarray(ln.interpolate(s).coords[0])
                v = a - f
                if np.linalg.norm(v) > .3:
                    yaw = math.atan2(-v[1], -v[0])          # face the trail
                    if np.linalg.norm(v) < 1.2:
                        a = f + v / np.linalg.norm(v) * 1.2   # keep the trail clear
        if kind == 'picnic':
            got = TB.picnic_table_pieces(a, yaw)
        elif kind == 'bench':
            d = np.array([math.cos(yaw), math.sin(yaw)]); n = np.array([-d[1], d[0]])
            got = {'furniture_bench': [TB.piece(a - n * .85, a + n * .85, .42, .05, .42, TB.WOOD),
                                       TB.piece(a - n * .85 - d * .2, a + n * .85 - d * .2, .55, .3, .04, TB.WOOD)],
                   'furniture_wood': [TB.piece(a + n * s * .75, a + n * s * .75 + d, -.02, .45, .08, TB.WOOD_DARK) for s in (-1, 1)]}
        elif kind in ('guidepost', 'board'):
            got = TB.guidepost_pieces(a, yaw, kind == 'board')
        else:
            got = TB.cairn_pieces(a, nid)
        for k, v in got.items():
            pieces[k] += v
        stats[kind] += 1
    return pieces, stats


# ------------------------------------------------------------------------------------------------- scene key
def prepare(path, network=False, dry_run=False, plot=False):
    t0 = time.time()
    ctx = Ctx(path, network)
    layers, clearance, tracks, tpieces, tstats, colour_src = build_trails(ctx)
    bpieces, bstats = build_barriers(ctx)
    trail_lines = [LineString(np.asarray(c['p']).reshape(-1, 2)) for c in clearance if len(c['p']) >= 4]
    fpieces, fstats = build_furniture(ctx, trail_lines)
    pieces = defaultdict(list)
    for src in (tpieces, bpieces, fpieces):
        for k, v in src.items():
            pieces[k] += v
    # water (lakes / rivers drawn by the water systems): boardwalk decks ride 0.3 m above the water level and their posts
    # reach the deck; every other piece standing in water is dropped
    dropped = Counter()
    level = lambda xy: ctx.qa.g.at(ctx.qa.level, xy, fill=np.nan)
    wet_at = lambda xy: ctx.qa.g.at(ctx.qa.wet.astype(np.float32), xy, fill=0.) > .5
    for g in list(pieces):
        arr = np.asarray(pieces[g], float).reshape(-1, 10)
        if not len(arr):
            continue
        mid = (arr[:, 0:2] + arr[:, 2:4]) / 2 if g != 'post_wood' else arr[:, 0:2]
        wet = wet_at(mid)
        if not wet.any():
            continue
        if g in ('deck', 'post_wood') and 'deck' in pieces:
            lv, gr = level(mid), ctx.ground(mid)
            for i in np.flatnonzero(wet):
                if g == 'deck':
                    arr[i, 4] = max(arr[i, 4], float(lv[i] - gr[i]) + .3)
                elif abs(arr[i, 5] - .72) < 1e-6:          # boardwalk post: from the bed to the deck
                    arr[i, 5] = float(lv[i] - gr[i]) + .3 + .4 + .02
            pieces[g] = [list(map(float, r)) for r in arr]
            continue
        dropped[g] = int(wet.sum())
        pieces[g] = [p for p, w in zip(pieces[g], wet) if not w]
    out_layers = []
    lib = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))['assets']
    rock_cls = ctx.classes.get('rock') or {}
    rock_scan = rock_cls.get('asset') or 'rocks_ground_09'
    for (scan, label, surface), L in sorted(layers.items()):
        if not L['tris']:
            continue
        xy = np.vstack(L['xy']); uv = np.vstack(L['uv']); rgba = np.vstack(L['rgba']); tris = np.vstack(L['tris'])
        name = f'{surface}_{label}'
        rel, sha = (None, None) if dry_run else TB.write_layer(TB.OUT_DIR / f'{ctx.name}_{name}.bin', xy, uv, rgba, tris)
        a = lib.get(scan, {})
        out_layers.append(dict(name=name, file=rel, sha256=sha, label=label, surface=surface, ways=L['ways'], length_m=round(L['length'], 1), relative=L.get('relative', 0) > 0,
                               vertices=len(xy), triangles=len(tris),
                               material=dict(scan=scan, tile_m=float(a.get('tile_m') or 2.), scan_mean=[round(float(x), 5) for x in (a.get('mean_linear_rgb') or (.2, .2, .2))],
                                             rock_scan=rock_scan, rock_tile_m=float(lib.get(rock_scan, {}).get('tile_m') or 2.),
                                             rock_mean=[round(float(x), 5) for x in (lib.get(rock_scan, {}).get('mean_linear_rgb') or (.2, .2, .2))],
                                             rock_albedo=[round(float(x), 4) for x in (TB.clamp_albedo(ctx.regional['rock'], 'rock') if 'rock' in ctx.regional else (.22, .21, .19))],
                                             hue_keep=.15 if surface in ('asphalt', 'concrete', 'paving', 'gravel', 'fine_gravel') else .35, paved=surface in ('asphalt', 'concrete', 'paving'))))
    groups = {}
    libs = TB.scan_libraries()
    for g, arr in sorted(pieces.items()):
        if not arr:
            continue
        spec = dict(TB.BARRIER_GROUPS[g])
        if spec.get('scan'):
            spec['scan'] = TB.resolve_scan(spec['scan'], libs)
        groups[g] = dict(spec, pieces=[x for p in arr for x in p])
    value = {'schema_version': 1, 'generator': 'tools/prepare_trails_barriers_v1.py',
             'generator_sha256': {f: hashlib.sha256((ROOT / 'tools' / f).read_bytes()).hexdigest()[:16] for f in ('trails_barriers_v1.py', 'prepare_trails_barriers_v1.py')},
             'prepared_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
             'source': dict(ctx.osm_source, provider='OpenStreetMap contributors', license='ODbL-1.0'),
             'context': dict(biome=ctx.biome, aridity=ctx.aridity, alpine=bool(ctx.alpine),
                             imagery_m_per_px=round(ctx.imagery.px, 3) if ctx.imagery.ok else None,
                             regional={k: [round(float(x), 4) for x in v] for k, v in ctx.regional.items()}),
             'offset_m': .006, 'layers': out_layers, 'piece_fields': ['ax', 'ay', 'bx', 'by', 'z0', 'h', 't', 'r', 'g', 'b'],
             'groups': groups, 'clearance': clearance, 'tracks': tracks,
             'limitations': ['Widths are OSM width tags or tag-based priors; never measured from imagery',
                             'Ruts, centre strips, roots, exposed rock and puddles are tag / slope / canopy / climate driven procedural detail, not surveyed',
                             'Barrier construction details (post spacing, strands, rails) are design priors per fence_type / wall / material tag',
                             'Field boundaries, kerbs and guard rails exist only where OSM maps them (no imagery line inference)',
                             'Tracks are not yet part of the lane / traffic network (tracks[] carries speed priors for a later hook)']}
    n_pieces = sum(len(v['pieces']) // 10 for v in groups.values())
    report = dict(scene=ctx.name, seconds=round(time.time() - t0, 1), source=ctx.osm_source,
                  trails=dict(tstats), barriers=dict(bstats), furniture=dict(fstats), colour_sources=dict(colour_src),
                  layers=[{k: v for k, v in L.items() if k != 'material'} for L in out_layers],
                  groups={g: len(v['pieces']) // 10 for g, v in groups.items()}, dropped_in_water=dict(dropped),
                  clearance_ways=len(clearance), tracks=len(tracks),
                  shrubs_on_trails=shrubs_on(ctx, clearance))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f'{ctx.name}.json').write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    log(f'{ctx.name}: layers={len(out_layers)} ribbons_m={sum(L["length_m"] for L in out_layers):.0f} pieces={n_pieces} '
        f'groups={len(groups)} {json.dumps(dict(tstats))} {json.dumps(dict(bstats))} {json.dumps(dict(fstats))} {time.time() - t0:.1f}s')
    if plot:
        plot_top(ctx, out_layers, groups, REPORTS / f'{ctx.name}_top.png', dry_run)
    if not dry_run:
        from scene_io_v1 import update_scene_keys
        update_scene_keys(path, {KEY: value})
        log(f'{ctx.name}: wrote {KEY}')
    return report


def shrubs_on(ctx, clearance):
    inst = ((ctx.scene.get('shrubs') or {}).get('instances')) or []
    if not inst or not clearance:
        return 0
    polys = [LineString(np.asarray(c['p']).reshape(-1, 2)).buffer(c['hw']) for c in clearance if len(c['p']) >= 4]
    u = shapely.union_all(polys) if polys else None
    if u is None:
        return 0
    pts = shapely.points(np.asarray([i['position_enu_m'][:2] for i in inst]))
    return int(shapely.contains(u, pts).sum())


def plot_top(ctx, layers, groups, out, dry_run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10), dpi=110)
    t = ctx.scene['terrain']
    if ctx.imagery.ok:
        e = ctx.imagery.ext
        ax.imshow(ctx.imagery.img, extent=(e['west_m'], e['east_m'], e['south_m'], e['north_m']), alpha=.8)
    colours = {'unpaved_road': 'orange', 'path': 'yellow', 'sidewalk': 'white', 'road': 'grey'}
    for L in layers:
        if dry_run or not L['file']:
            continue
        rec, tris = TB.read_layer(L['file'])
        p = np.asarray(rec['p'], float)
        ax.triplot(p[:, 0], p[:, 1], tris.astype(int), lw=.2, color=colours.get(L['label'], 'red'))
    gcol = {'fence_wall': 'red', 'shrub': 'lime', 'guard_rail': 'cyan', 'path': 'magenta', 'sidewalk': 'magenta'}
    for g, v in groups.items():
        a = np.asarray(v['pieces']).reshape(-1, 10)
        ax.plot(np.c_[a[:, 0], a[:, 2], np.full(len(a), np.nan)].ravel(), np.c_[a[:, 1], a[:, 3], np.full(len(a), np.nan)].ravel(),
                lw=.8, color=gcol.get(v['label'], 'blue'))
    ax.set_xlim(t['west_m'], t['east_m']); ax.set_ylim(t['south_m'], t['north_m']); ax.set_title(f'{ctx.name} trails & barriers v1')
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    log(f'plot {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+', type=Path)
    ap.add_argument('--network', action='store_true', help='re-fetch an evicted scene OSM extract (OSM map API, preserved in data/osm_sources)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    for p in a.scenes:
        prepare(p, a.network, a.dry_run, a.plot)


if __name__ == '__main__':
    main()
