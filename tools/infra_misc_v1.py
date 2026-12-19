"""MIT. Infrastructure v1: other large mapped structures and natural features (all from OSM tags + DEM + imagery).

  piers / jetties (man_made=pier, floating=yes), breakwaters / groynes (rubble mounds with armour stone), quays
  dams / weirs (waterway=dam / weir: gravity or embankment section from the water levels on both sides)
  wind turbines (power=generator + generator:source=wind; hub height `height`, `rotor:diameter`)
  masts / communication towers (man_made=mast | tower + tower:type | communications_tower; aviation marking bands above
    60 m), lighthouses (man_made=lighthouse). Chimneys, cooling towers and cranes belong to tools/industrial_v1.py (skipped).
  tunnel portals (tunnel=yes highway / railway ends), aerialways (aerialway=*: pylons, stations, haul ropes, cabins / chairs)
  cliffs (natural=cliff: rock face on the downhill (right) side of the way, height from the DEM drop or `height`)
Footprints already drawn by the building pipeline (ways with building / building:part tags) are left to it.
"""
import math

import numpy as np

from infrastructure_v1 import (ROLE_RGB, albedo_from_imagery, at_s, catenary, cumlen, extrude_polygon, frame_x, hex_colour, num, resample,
                               sweep, unit, yaw_frame)
from infra_power_v1 import lattice_body


def _is_building(t):
    return bool(t.get('building') or t.get('building:part'))


def _poly(w):
    from shapely.geometry import Polygon
    try:
        p = Polygon(w['pts']).buffer(0)
        if p.geom_type != 'Polygon':
            p = max(p.geoms, key=lambda q: q.area)
        return p if p.area > 1 else None
    except Exception:
        return None


def members_from(out, M, o, R, role, cls, gid, rgb=None):
    for a, b, sec in M:
        out.member('beam', role, cls, gid, o + R @ a, o + R @ b, sec, sec, rgb=rgb)


# ------------------------------------------------------------------ piers / breakwaters / quays
def piers(out, F, env, img, log):
    from shapely.geometry import LineString
    n = dict(pier=0, breakwater=0, quay=0)
    for w in F.ways:
        t = w['tags']; mm = t.get('man_made')
        if mm not in ('pier', 'breakwater', 'groyne', 'quay') or _is_building(t):
            continue
        if mm == 'pier':
            floating = t.get('floating') == 'yes'
            poly = _poly(w) if w['closed'] else LineString(w['pts']).buffer((num(t.get('width')) or (3.0 if floating else 4.0)) / 2, cap_style='flat')
            if poly is None or poly.is_empty:
                continue
            if poly.geom_type != 'Polygon':
                poly = max(poly.geoms, key=lambda q: q.area)
            ring = np.asarray(poly.exterior.coords)
            wl = env.water(ring[:, :2]); gz = env.ground(ring[:, :2])
            level = float(np.nanmax(wl)) if np.isfinite(wl).any() else None
            land = float(np.nanmax(gz))
            mat = str(t.get('material') or ('timber' if poly.area < 400 or floating else 'concrete')).lower()
            role = 'timber' if mat in ('wood', 'timber') else 'concrete'
            rgb = ROLE_RGB[role]
            if img is not None and img.ok:
                px = img.pixels(poly.buffer(-.4))
                if len(px) > 20:
                    rgb = albedo_from_imagery(np.median(px, 0), .08, .55)
            gid = out.structure('pier', 'pier', way=w['id'], floating=floating, material=role)
            if level is None:
                deck = land + .3
            else:
                deck = level + (.45 if floating else max(1.6, min(3.0, land - level + .3)))
            thick = .5 if floating else .35
            extrude_polygon(out.layer(role, 'pier', gid), ring, deck - thick, deck, rgb, top=True, bottom=True)
            if not floating and level is not None:
                # piles every ~4 m along the outline and the centre line
                bd = poly.boundary; L = bd.length
                for u in np.arange(1., L, 4.):
                    q = np.asarray(bd.interpolate(u).coords[0])
                    inner = np.asarray(poly.buffer(-.35).boundary.interpolate(poly.buffer(-.35).boundary.project(__import__('shapely').geometry.Point(q))).coords[0]) if poly.buffer(-.35).area > 0 else q
                    bed = float(env.ground(inner[None])[0])
                    if deck - thick - bed > .3:
                        out.inst('cyl_z', role, 'pier', gid, (inner[0], inner[1], bed - .5), None, (.4, .4, deck - thick - bed + .5), rgb)
                # handrail posts on the edges when the deck is high
                if deck - level > 1.2:
                    pts = np.asarray(bd.coords); s = cumlen(pts)
                    from infra_bridges_v1 import along_instances
                    along_instances(out, 'railing_panel', 'galv', gid, np.column_stack([pts[:, :2], np.full(len(pts), deck)]), s, 2.0, None, cls='pier')
            elif floating and level is not None:
                pass
            n['pier'] += 1
        elif mm in ('breakwater', 'groyne'):
            if w['closed']:
                poly = _poly(w)
                if poly is None:
                    continue
                pts = None
            else:
                pts = np.asarray(w['pts'], float)
            gid = out.structure(mm, 'pier', way=w['id'])
            rgb = ROLE_RGB['rock']
            if img is not None and img.ok:
                g = poly if pts is None else LineString(pts).buffer(2.)
                px = img.pixels(g)
                if len(px) > 20:
                    rgb = albedo_from_imagery(np.median(px, 0), .08, .45)
            if pts is None:
                ring = np.asarray(poly.exterior.coords)
                wl = env.water(ring[:, :2]); level = float(np.nanmax(wl)) if np.isfinite(wl).any() else float(np.nanmax(env.ground(ring[:, :2])))
                bed = float(np.nanmin(env.ground(ring[:, :2])))
                extrude_polygon(out.layer('rock', 'pier', gid), ring, bed - 1., level + 2.0, rgb)
                armour(out, gid, ring, level + 2.0, bed, rgb)
            else:
                P, s = resample(pts, 3.)
                tg = unit(np.gradient(P, axis=0)); nr = np.column_stack([-tg[:, 1], tg[:, 0]])
                wl = env.water(P); bed = env.ground(P)
                level = np.where(np.isfinite(wl), wl, bed)
                crest = level + (2.5 if mm == 'breakwater' else 1.0)
                cw = (num(t.get('width')) or (5. if mm == 'breakwater' else 2.5)) / 2
                h = crest - bed
                Pz = np.column_stack([P, crest])
                from infra_bridges_v1 import sweep_var
                prof = [lambda k: (-(cw + 1.5 * h[k] + .5), -h[k] - 1.), lambda k: (-cw, 0.), lambda k: (cw, 0.), lambda k: (cw + 1.5 * h[k] + .5, -h[k] - 1.)]
                sweep_var(out.layer('rock', 'pier', gid), Pz, np.column_stack([nr, np.zeros(len(nr))]), prof, rgb)
                rng = np.random.default_rng(int(w['id']) % 2 ** 31)
                for k in range(0, len(P), 1):
                    for o in (-cw - .6, cw + .6, -cw * .3, cw * .3):
                        sz = rng.uniform(1.0, 2.2) * (1.2 if mm == 'breakwater' else .7)
                        q = P[k] + nr[k] * (o + rng.normal(0, .3))
                        zq = crest[k] - (abs(o) - cw) * 1.2 * (abs(o) > cw) - .2 * sz
                        R = yaw_frame(rng.uniform(0, 2 * math.pi))
                        out.inst('boulder', 'rock', 'pier', gid, (q[0], q[1], zq), R, (sz, sz * rng.uniform(.8, 1.1), sz * rng.uniform(.6, .9)),
                                 tuple(np.clip(np.asarray(rgb) * rng.uniform(.75, 1.2), 0, 1)))
            n['breakwater'] += 1
        else:  # quay: vertical wall along the way from the bed to the land height
            pts = np.asarray(w['pts'], float)
            P, s = resample(pts, 4.)
            tg = unit(np.gradient(P, axis=0)); nr = np.column_stack([-tg[:, 1], tg[:, 0]])
            land = env.ground(P + nr * 3.); bed = env.ground(P - nr * 4.)
            top = np.maximum(land, bed + 1.)
            gid = out.structure('quay', 'pier', way=w['id'])
            Pz = np.column_stack([P, top])
            from infra_bridges_v1 import sweep_var
            dz = top - bed
            sweep_var(out.layer('concrete', 'pier', gid), Pz, np.column_stack([nr, np.zeros(len(nr))]),
                      [lambda k: (-.2, -dz[k] - 1.), lambda k: (-.2, 0.), lambda k: (.6, 0.)], ROLE_RGB['concrete'])
            n['quay'] += 1
    return n


def armour(out, gid, ring, crest, bed, rgb, step=2.5):
    from shapely.geometry import Polygon
    p = Polygon(ring[:, :2]); bd = p.boundary
    rng = np.random.default_rng(len(ring))
    for u in np.arange(0, bd.length, step):
        q = np.asarray(bd.interpolate(u).coords[0]); sz = rng.uniform(1.0, 2.0)
        out.inst('boulder', 'rock', 'pier', gid, (q[0], q[1], crest - .4 * sz), yaw_frame(rng.uniform(0, 6.28)), (sz, sz, sz * .75), rgb)


# ------------------------------------------------------------------ dams / weirs
def dams(out, F, env, img, log):
    from shapely.geometry import LineString
    n = 0
    for w in F.ways:
        t = w['tags']; ww = t.get('waterway')
        if ww not in ('dam', 'weir') or _is_building(t):
            continue
        pts = np.asarray(w['pts'], float)
        if w['closed']:
            poly = _poly(w)
            if poly is None:
                continue
            # centre line of an area dam: the longest axis of its minimum rotated rectangle
            mrr = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
            e = [(np.linalg.norm(mrr[(i + 1) % 4] - mrr[i]), i) for i in range(4)]
            L, i = max(e)
            width = min(x[0] for x in e)
            a = (mrr[i] + mrr[(i + 3) % 4]) / 2; b = (mrr[(i + 1) % 4] + mrr[(i + 2) % 4]) / 2
            pts = np.array([a, b]); area_width = width
        else:
            area_width = None
        P, s = resample(pts, 3.)
        if s[-1] < 4:
            continue
        tg = unit(np.gradient(P, axis=0)); nr = np.column_stack([-tg[:, 1], tg[:, 0]])
        # water on each side: the higher level is upstream
        lv_l = env.water(P + nr * 15.); lv_r = env.water(P - nr * 15.)
        g_l = env.ground(P + nr * 25.); g_r = env.ground(P - nr * 25.)
        up_left = np.nanmean(np.where(np.isfinite(lv_l), lv_l, g_l)) >= np.nanmean(np.where(np.isfinite(lv_r), lv_r, g_r))
        up_lv = np.where(np.isfinite(lv_l), lv_l, np.nan) if up_left else np.where(np.isfinite(lv_r), lv_r, np.nan)
        down_g = g_r if up_left else g_l
        level = float(np.nanmax(up_lv)) if np.isfinite(up_lv).any() else float(np.nanmax(env.ground(P)))
        if ww == 'weir':
            crest = np.full(len(P), level + .05); fb = 0.
        else:
            hint = num(t.get('height'))
            crest = np.full(len(P), max(level + 1.5, float(np.nanmin(down_g)) + (hint or 0.)))
        h = crest - np.minimum(env.ground(P), down_g)
        H = float(np.nanmax(h)) if len(h) else 0.
        mat = str(t.get('material') or t.get('dam:type') or ('concrete' if (area_width is None or area_width < max(8., .8 * H)) else 'earth')).lower()
        gravity = mat in ('concrete', 'masonry', 'stone', 'gravity', 'arch') or ww == 'weir'
        gid = out.structure('dam' if ww == 'dam' else 'weir', 'dam', way=w['id'], material=mat, height_m=round(H, 1), crest_z=round(float(crest[0]), 2))
        sgn = 1 if up_left else -1
        Pz = np.column_stack([P, crest])
        lat3 = np.column_stack([nr * sgn, np.zeros(len(nr))])                 # +lateral = upstream
        from infra_bridges_v1 import sweep_var
        if gravity:
            cw = 4. if ww == 'dam' else 1.0
            prof = [lambda k: (-cw / 2 - .8 * h[k], -h[k] - 2.), lambda k: (-cw / 2, 0.), lambda k: (cw / 2, 0.), lambda k: (cw / 2 + .05 * h[k], -h[k] - 2.)]
            rgb = ROLE_RGB['concrete']
            if img is not None and img.ok:
                px = img.pixels(LineString(P).buffer(cw / 2 + 1.))
                if len(px) > 20:
                    rgb = albedo_from_imagery(np.median(px, 0), .2, .6)
            sweep_var(out.layer('concrete', 'dam', gid), Pz, lat3, prof, rgb)
        else:
            cw = 8.
            prof = [lambda k: (-cw / 2 - 2.2 * h[k], -h[k] - 1.), lambda k: (-cw / 2, 0.), lambda k: (cw / 2, 0.), lambda k: (cw / 2 + 2.8 * h[k], -h[k] - 1.)]
            sweep_var(out.layer('earth', 'dam', gid), Pz, lat3, prof, ROLE_RGB['earth'])
            sweep_var(out.layer('asphalt', 'dam', gid), Pz + [0, 0, .03], lat3, [lambda k: (-cw / 2 + .5, 0.), lambda k: (cw / 2 - .5, 0.)], ROLE_RGB['asphalt'])
        n += 1
    return dict(dams=n)


# ------------------------------------------------------------------ turbines / towers / masts / chimneys / lighthouses / cranes
def turbines(out, F, env, log):
    n = 0
    for nd in F.nodes.values():
        t = nd['tags']
        if t.get('power') != 'generator' or t.get('generator:source') != 'wind':
            continue
        p = nd['xy']; z = float(env.ground(p[None])[0]); wl = env.water(p[None])[0]
        offshore = bool(np.isfinite(wl))
        if offshore:
            z = float(wl)
        hub = num(t.get('height')) or num(t.get('generator:height')) or (110. if offshore else 95.)
        D = num(t.get('rotor:diameter')) or (min(.85 * hub * 2, 160.) if offshore else min(1.25 * hub, 130.))
        gid = out.structure('wind_turbine', 'wind_turbine', node=nd['id'], hub_height_m=hub, rotor_diameter_m=D, offshore=offshore)
        r0 = max(2.0, D / 30.); seg = 10; h = hub - 2.
        for k in range(seg):
            rb = r0 * (.95 ** (k * 10 / seg) ** 1) * (1 - .45 * k / seg)
            out.inst('frustum_z', 'paint', 'wind_turbine', gid, (p[0], p[1], z + h * k / seg - (1. if k == 0 else 0.)), None,
                     (2 * rb, 2 * rb, h / seg + (1. if k == 0 else .02)), (.78, .79, .78))
        if offshore:
            out.inst('cyl_z', 'paint', 'wind_turbine', gid, (p[0], p[1], z - 15.), None, (2 * r0 + 1., 2 * r0 + 1., 25.), (.85, .7, .1))
        # deterministic yaw (prevailing wind unknown): from the node id; rotor azimuth too
        rng = np.random.default_rng(int(nd['id']) % 2 ** 31)
        k = D / 100.
        top = np.array([p[0], p[1], z + hub - 1.9 * k])
        # nacelle / hub / blades are animated natively: yaw into the weather wind, rotor speed from the wind (tip speed
        # ratio 7, cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s), deterministic azimuth phase
        if not hasattr(out, 'turbines'):
            out.turbines = []
        out.turbines.append(dict(top=[float(x) for x in top], k=k, D=D, phase=float(rng.uniform(0, 2 * math.pi)), rgb=(.8, .81, .8), gid=gid))
        n += 1
    return dict(wind_turbines=n)


def banded(z0, H, rgb_a=(.75, .05, .03), rgb_b=(.85, .85, .83), bands=7):
    out = []
    for k in range(bands):
        out.append((z0 + H * k / bands, z0 + H * (k + 1) / bands, rgb_a if k % 2 == 0 else rgb_b))
    return out


def towers_masts(out, F, env, log):
    n = dict(masts=0, towers=0, chimneys=0, lighthouses=0, cranes=0)
    items = []
    for nd in F.nodes.values():
        t = nd['tags']; mm = t.get('man_made')
        if mm in ('mast', 'tower', 'communications_tower', 'chimney', 'lighthouse', 'crane'):
            items.append((nd['xy'], t, nd['id'], None))
    for w in F.ways:
        t = w['tags']; mm = t.get('man_made')
        if mm in ('mast', 'tower', 'communications_tower', 'chimney', 'lighthouse', 'crane') and not _is_building(t) and t.get('tower:type') != 'bridge' \
                and not t.get('bridge:support'):
            poly = _poly(w) if w['closed'] else None
            c = np.asarray(poly.centroid.coords[0]) if poly is not None else np.asarray(w['pts']).mean(0)
            items.append((c, t, w['id'], (poly, w)))
    for xy, t, ident, geom in items:
        mm = t.get('man_made'); tt = t.get('tower:type', '')
        if mm in ('chimney', 'crane') or tt == 'cooling':
            n['left_to_industrial_v1'] = n.get('left_to_industrial_v1', 0) + 1     # owned by tools/industrial_v1.py
            continue
        z = float(env.ground(np.asarray(xy)[None])[0])
        H = num(t.get('height'))
        if mm == 'crane':
            crane(out, xy, t, ident, geom, env); n['cranes'] += 1; continue
        if mm == 'lighthouse':
            H = H or 18.
            gid = out.structure('lighthouse', 'lighthouse', osm=ident, height_m=H)
            rgb = hex_colour(t.get('colour') or t.get('building:colour')) or (.82, .82, .80)
            seg = 6; r0 = max(1.8, H / 9.)
            for k in range(seg):
                c = rgb if not (t.get('seamark:light:colour') == 'red' and k == seg - 2) else (.6, .05, .04)
                out.inst('frustum_z', 'paint', 'lighthouse', gid, (xy[0], xy[1], z + H * k / seg - (.5 if k == 0 else 0)), None,
                         (2 * r0 * (1 - .3 * k / seg), 2 * r0 * (1 - .3 * k / seg), H / seg + (.5 if k == 0 else .02)), c)
            sc = r0 * .7 / 2.0
            out.inst('lantern', 'paint', 'lighthouse', gid, (xy[0], xy[1], z + H), None, (sc, sc, sc), (.15, .15, .14), emis=0.)
            n['lighthouses'] += 1; continue
        if mm == 'chimney':
            H = H or 40.
            gid = out.structure('chimney', 'chimney', osm=ident, height_m=H)
            r0 = max(1.2, H / 25.); seg = 8
            for k in range(seg):
                c = (.45, .35, .28) if H < 100 else ((.7, .1, .06) if (k >= seg - 2 and k % 2 == 0) else (.8, .8, .78))
                out.inst('frustum_z', 'masonry' if H < 100 else 'concrete', 'chimney', gid, (xy[0], xy[1], z + H * k / seg), None,
                         (2 * r0 * (1 - .4 * k / seg), 2 * r0 * (1 - .4 * k / seg), H / seg + .02), c)
            n['chimneys'] += 1; continue
        concrete = t.get('tower:construction') in ('freestanding', 'concrete') or t.get('building:material') == 'concrete' or (mm == 'communications_tower' and (H or 0) > 120)
        guyed = mm == 'mast' or t.get('tower:construction') == 'guyed_lattice'
        H = H or (60. if mm == 'mast' else 30.)
        gid = out.structure(mm, 'tower_mast', osm=ident, height_m=H, tower_type=tt, guyed=guyed)
        mark = H >= 60
        if concrete:
            r0 = max(3., H / 28.); seg = 10
            for k in range(seg):
                out.inst('frustum_z', 'concrete', 'tower_mast', gid, (xy[0], xy[1], z + H * .8 * k / seg), None,
                         (2 * r0 * (1 - .5 * k / seg), 2 * r0 * (1 - .5 * k / seg), H * .8 / seg + .02))
            out.inst('cyl_z', 'concrete', 'tower_mast', gid, (xy[0], xy[1], z + H * .62), None, (5 * r0, 5 * r0, H * .05))
            for k, (za, zb, c) in enumerate(banded(z + H * .8, H * .2, bands=4)):
                out.inst('cyl_z', 'paint', 'tower_mast', gid, (xy[0], xy[1], za), None, (.8, .8, zb - za), c)
        else:
            M = []
            if guyed:
                w_ = 1.2 if H < 100 else 2.0
                pts = lattice_body(M, H, w_ / 2, w_ / 2, panel=w_ * 1.5, leg=.08 + H / 3000, brace=.035)
            else:
                pts = lattice_body(M, H, max(1.5, H / 9.), max(.6, H / 60.), panel=max(2.5, H / 12), leg=.12 + H / 1500, brace=.05)
            o = np.array([xy[0], xy[1], z]); R = yaw_frame(0.)
            if mark:
                for a, b, sec in M:
                    zc = (a[2] + b[2]) / 2
                    c = (.75, .08, .04) if int(zc / (H / 7)) % 2 == 0 else (.85, .85, .83)
                    out.member('beam', 'paint', 'tower_mast', gid, o + a, o + b, sec, sec, rgb=c)
            else:
                members_from(out, M, o, R, 'galv', 'tower_mast', gid)
            if guyed:
                for lvl in (.33, .66, .95):
                    for k in range(3):
                        ang = 2 * math.pi * k / 3 + .3
                        anchor = np.array([xy[0] + math.cos(ang) * H * .65, xy[1] + math.sin(ang) * H * .65])
                        za = float(env.ground(anchor[None])[0])
                        out.member('wire_x', 'cable', 'tower_mast', gid, np.array([anchor[0], anchor[1], za + .3]), np.array([xy[0], xy[1], z + H * lvl]), .03)
            for k in range(6):                         # antenna panels near the top
                ang = 2 * math.pi * k / 6
                q = np.array([xy[0] + math.cos(ang) * 1.3, xy[1] + math.sin(ang) * 1.3, z + H * .92])
                out.inst('box', 'paint', 'tower_mast', gid, q, yaw_frame(ang), (.15, .4, 2.2), (.85, .85, .83))
        if mark:
            out.inst('sphere', 'lens', 'tower_mast', gid, (xy[0], xy[1], z + H + .5), None, (.5, .5, .5), (1., .05, .02), emis=2.)
        n['masts' if guyed else 'towers'] += 1
    return n


def crane(out, xy, t, ident, geom, env):
    ct = str(t.get('crane:type', '')).lower()
    z = float(env.ground(np.asarray(xy)[None])[0])
    H = num(t.get('height'))
    gid = out.structure('crane', 'crane', osm=ident, crane_type=ct or 'tower_crane')
    yellow = hex_colour(t.get('colour')) or (.75, .55, .05)
    if ct in ('gantry_crane', 'portal_crane', 'container_crane', 'sts', 'travel_lift'):
        H = H or 45.
        heading = 0.
        if geom is not None and geom[1] is not None:
            pts = np.asarray(geom[1]['pts']); d = pts[-1] - pts[0]; heading = math.atan2(d[1], d[0]) + math.pi / 2
        R = yaw_frame(heading); o = np.array([xy[0], xy[1], z])
        gauge, depth = 30., 18.
        legs = [np.array([sx * depth / 2, sy * gauge / 2, 0.]) for sx in (1, -1) for sy in (1, -1)]
        for L in legs:
            out.member('beam', 'paint', 'crane', gid, o + R @ L, o + R @ (L * [1, 1, 0] + [0, 0, H * .7]), 1.2, 1.2, rgb=yellow)
        for sy in (1, -1):
            out.member('beam', 'paint', 'crane', gid, o + R @ np.array([depth / 2, sy * gauge / 2, H * .7]), o + R @ np.array([-depth / 2, sy * gauge / 2, H * .7]), 1.2, 1.5, rgb=yellow)
        for sx in (1, -1):
            out.member('beam', 'paint', 'crane', gid, o + R @ np.array([sx * depth / 2, -gauge / 2, H * .7]), o + R @ np.array([sx * depth / 2, gauge / 2, H * .7]), 1.0, 1.4, rgb=yellow)
        boom = 55.
        out.member('beam', 'paint', 'crane', gid, o + R @ np.array([-depth, 0, H * .78]), o + R @ np.array([boom, 0, H * .78]), 2.0, 2.4, rgb=yellow)
        out.inst('box', 'paint', 'crane', gid, o + R @ np.array([-depth * .7, 0, H * .86]), R, (8., 6., 4.), yellow)
        for sx in (1, -1):
            out.member('beam', 'paint', 'crane', gid, o + R @ np.array([0, sx * 3., H * .78]), o + R @ np.array([-3., 0, H]), .6, .6, rgb=yellow)
    else:
        H = H or 50.
        M = []
        lattice_body(M, H, .9, .9, panel=1.8, leg=.12, brace=.05)
        o = np.array([xy[0], xy[1], z]); rng = np.random.default_rng(int(str(ident)[-6:]) if str(ident)[-6:].isdigit() else 7)
        R = yaw_frame(rng.uniform(0, 2 * math.pi))
        members_from(out, M, o, R, 'paint', 'crane', gid, yellow)
        jib = 50.; cj = 15.
        for zz in (H, H + 1.6):
            out.member('beam', 'paint', 'crane', gid, o + R @ np.array([-cj, 0, zz]), o + R @ np.array([jib, 0, zz]), .5, .5, rgb=yellow)
        out.inst('box', 'concrete', 'crane', gid, o + R @ np.array([-cj + 2, 0, H - 1.]), R, (4., 2.5, 2.5))
        out.inst('box', 'paint', 'crane', gid, o + R @ np.array([1.5, 1.6, H - 1.5]), R, (2.2, 2., 2.), yellow)
        out.member('beam', 'paint', 'crane', gid, o + R @ np.array([0, 0, H]), o + R @ np.array([0, 0, H + 7.]), .5, .5, rgb=yellow)
        for x in (jib * .95, -cj):
            out.member('wire_x', 'cable', 'crane', gid, o + R @ np.array([0, 0, H + 7.]), o + R @ np.array([x, 0, H + 1.6]), .04)


# ------------------------------------------------------------------ tunnel portals
def tunnel_portals(out, F, env, bridge_ways, log):
    from collections import Counter
    tunnels = [w for w in F.ways if w['tags'].get('tunnel') in ('yes', 'avalanche_protector') and (w['tags'].get('highway') or w['tags'].get('railway'))
               and (num(w['tags'].get('layer'), -1) or -1) <= 0]
    if not tunnels:
        return dict(tunnel_portals=0)
    deg = Counter()
    non_tunnel_nodes = set()
    for w in F.ways:
        t = w['tags']
        if t.get('tunnel') in (None, 'no') and (t.get('highway') or t.get('railway')):
            non_tunnel_nodes.update(w['nodes'])
    tunnel_nodes = Counter(n for w in tunnels for n in (w['nodes'][0], w['nodes'][-1]))
    n = 0
    for w in tunnels:
        pts = np.asarray(w['pts'], float)
        rail = bool(w['tags'].get('railway'))
        wid = (num(w['tags'].get('width')) or (4.6 * max(1, int(num(w['tags'].get('tracks'), 1) or 1)) if rail else 3.6 * max(2, int(num(w['tags'].get('lanes'), 2) or 2)) + 1.5))
        clear = 7.0 if rail else 5.5
        for end, nid, inward in ((0, w['nodes'][0], pts[1] - pts[0]), (-1, w['nodes'][-1], pts[-2] - pts[-1])):
            if tunnel_nodes[nid] > 1 and nid not in non_tunnel_nodes:
                continue                                         # interior joint between tunnel ways
            p = pts[end]; d = inward / max(np.linalg.norm(inward), 1e-9)
            z = float(env.road_z(p[None])[0])
            gz_in = float(env.ground((p + d * 15.)[None])[0])
            if gz_in - z < clear * .6:
                continue                                         # no hill over the mapped portal (cut-and-cover / DEM gap)
            gid = out.structure('tunnel_portal', 'tunnel_portal', way=w['id'], rail=rail)
            R = frame_x(np.array([*d, 0.]))
            W = wid + 3.; Hh = clear + 2.5
            # headwall (two piers + lintel) and a dark recess filling the bore
            for sgn in (1, -1):
                q = np.array([*p, z]) + R @ np.array([0, sgn * (wid / 2 + .75), Hh / 2 - .5])
                out.inst('box', 'concrete', 'tunnel_portal', gid, q, R, (1.2, 1.5, Hh + 1.), None)
            out.inst('box', 'concrete', 'tunnel_portal', gid, np.array([*p, z]) + R @ np.array([0, 0, clear + 1.25]), R, (1.2, W, 2.5))
            out.inst('box', 'rubber', 'tunnel_portal', gid, np.array([*p, z]) + R @ np.array([6., 0, clear / 2]), R, (12., wid, clear), (.01, .01, .01))
            for sgn in (1, -1):                                  # wing walls splayed outward
                a = np.array([*p, z]) + R @ np.array([0, sgn * (W / 2), 0.])
                b = np.array([*p, z]) + R @ np.array([-8., sgn * (W / 2 + 3.), 0.])
                out.member('beam', 'concrete', 'tunnel_portal', gid, a + [0, 0, Hh * .5], b + [0, 0, 1.], .6, Hh * .9)
            n += 1
    return dict(tunnel_portals=n)


# ------------------------------------------------------------------ aerialways
def aerialways(out, F, env, log):
    n = 0
    for w in F.ways:
        t = w['tags']; at = t.get('aerialway')
        if not at or at in ('station', 'pylon', 'zip_line', 'magic_carpet', 'rope_tow', 'goods', 'canopy'):
            continue
        pts = np.asarray(w['pts'], float)
        if len(pts) < 2:
            continue
        gid = out.structure('aerialway', 'aerialway', way=w['id'], lift=at)
        gz = env.ground(pts)
        clear = {'chair_lift': 6., 'drag_lift': 1.5, 't-bar': 1.5, 'j-bar': 1.5, 'platter': 1.5, 'cable_car': 25., 'gondola': 10., 'mixed_lift': 10.}.get(at, 8.)
        ropes_w = {'cable_car': 12., 'gondola': 5.5, 'chair_lift': 4.5, 'mixed_lift': 5.5}.get(at, 2.)
        tops = []
        for k, p in enumerate(pts):
            terminal = k in (0, len(pts) - 1)
            H = 4. if terminal else clear + 4.
            tops.append(np.array([p[0], p[1], gz[k] + H]))
        # raise pylons until the rope clears the ground
        for _ in range(3):
            for k in range(len(pts) - 1):
                cat = catenary(tops[k], tops[k + 1], .02 * np.linalg.norm(pts[k + 1] - pts[k]), n=16)
                g = env.ground(cat[:, :2]); need = float(np.max(g + clear - cat[:, 2]))
                if need > 0:
                    for j in (k, k + 1):
                        if 0 < j < len(pts) - 1:
                            tops[j][2] += need
        d_all = unit(np.diff(pts, axis=0))
        for k, p in enumerate(pts):
            d = d_all[min(k, len(d_all) - 1)]; R = frame_x(np.array([*d, 0.]))
            if k in (0, len(pts) - 1):
                out.inst('box', 'concrete', 'aerialway', gid, np.array([p[0], p[1], gz[k] + 3.]), R, (14., ropes_w + 6., 7.))
            else:
                out.inst('cyl_z', 'galv', 'aerialway', gid, (p[0], p[1], gz[k] - .5), None, (1.0, 1.0, tops[k][2] - gz[k] + .5))
                out.member('beam', 'galv', 'aerialway', gid, tops[k] + R @ np.array([0, -ropes_w / 2 - .5, 0]), tops[k] + R @ np.array([0, ropes_w / 2 + .5, 0]), .5, .5)
        for side in (1, -1):
            for k in range(len(pts) - 1):
                d = unit(pts[k + 1] - pts[k]); lat = np.array([-d[1], d[0], 0.]) * side * ropes_w / 2
                L = float(np.linalg.norm(pts[k + 1] - pts[k]))
                cat = catenary(tops[k] + lat, tops[k + 1] + lat, .02 * L, n=max(8, int(L / 15)))
                out.polyline_members('wire_x', 'cable', 'aerialway', gid, cat, .05)
                if at in ('gondola', 'chair_lift', 'mixed_lift', 'cable_car'):
                    sc = cumlen(cat); spacing = {'gondola': 60., 'chair_lift': 15., 'mixed_lift': 45., 'cable_car': L / 2}[at]
                    for u in np.arange(spacing / 2, sc[-1], spacing):
                        q = at_s(cat, sc, [u])[0]
                        if at == 'chair_lift':
                            out.member('cyl_x', 'galv', 'aerialway', gid, q, q - [0, 0, 2.2], .05)
                            out.inst('box', 'paint', 'aerialway', gid, q - [0, 0, 2.4], frame_x(np.array([*d, 0.])), (.6, 2.0, .1), (.2, .25, .3))
                        else:
                            out.member('cyl_x', 'galv', 'aerialway', gid, q, q - [0, 0, 2.0], .06)
                            sz = 2.2 if at != 'cable_car' else 5.
                            out.inst('box', 'paint', 'aerialway', gid, q - [0, 0, 2.0 + sz / 2], frame_x(np.array([*d, 0.])), (sz, sz * .9, sz), (.75, .1, .08))
        n += 1
    return dict(aerialways=n)


# ------------------------------------------------------------------ cliffs
def cliffs(out, F, env, img, log):
    n = 0
    for w in F.ways:
        t = w['tags']
        if t.get('natural') != 'cliff':
            continue
        pts = np.asarray(w['pts'], float)
        P, s = resample(pts, 2.)
        if s[-1] < 10:
            continue
        tg = unit(np.gradient(P, axis=0)); right = np.column_stack([tg[:, 1], -tg[:, 0]])
        top = env.ground(P - right * 2.); low = env.ground(P + right * 10.)
        drop = top - low
        hint = num(t.get('height'))
        H = np.where(np.isfinite(drop), np.maximum(drop, 0.), 0.)
        if hint:
            H = np.maximum(H, hint * .8)
        if float(np.nanmedian(H)) < 3.:
            continue
        gid = out.structure('cliff', 'cliff', way=w['id'], median_height_m=round(float(np.nanmedian(H)), 1))
        rgb = ROLE_RGB['rock']
        if img is not None and img.ok:
            from shapely.geometry import LineString
            px = img.pixels(LineString(P + right * 4.).buffer(3.))
            if len(px) > 20:
                rgb = albedo_from_imagery(np.median(px, 0), .08, .5)
        # rock face: from the cliff top line down at ~78 deg with strata noise, ending 1 m below the lower ground
        rng = np.random.default_rng(int(w['id']) % 2 ** 31)
        nz = 6
        rows = []
        for j in range(nz + 1):
            f = j / nz
            jitter = rng.normal(0, .25, len(P)) * (0 < j < nz)
            off = f * H * .22 + jitter * np.minimum(H, 10) * .08 + .2
            z = top - f * (H + 1.)
            rows.append(np.column_stack([P + right * off[:, None], z]))
        V = np.vstack(rows); m = len(P); T = []
        for j in range(nz):
            for i in range(m - 1):
                a = j * m + i; b = a + 1; c = (j + 1) * m + i; d = c + 1
                T += [(a, c, d), (a, d, b)]
        lay = out.layer('rock', 'cliff', gid)
        T = np.asarray(T)
        # orient the face outward (toward the lower side = +right)
        nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        if np.mean(np.einsum('ij,ij->i', nrm[:, :2], np.repeat(right, 1, 0)[np.minimum(T[:, 0] % m, m - 1)])) < 0:
            T = T[:, ::-1]
        UV = np.column_stack([np.tile(s, nz + 1), np.repeat(np.arange(nz + 1) * 1., m) * float(np.nanmedian(H)) / nz])
        lay.add(V, T, UV, rgb)
        n += 1
    return dict(cliffs=n)


def generate(F, env, img, out, scene, bridge_ways, log=print):
    rec = {}
    for name, fn in (('piers', lambda: piers(out, F, env, img, log)), ('dams', lambda: dams(out, F, env, img, log)),
                     ('turbines', lambda: turbines(out, F, env, log)), ('towers', lambda: towers_masts(out, F, env, log)),
                     ('tunnels', lambda: tunnel_portals(out, F, env, bridge_ways, log)), ('aerialways', lambda: aerialways(out, F, env, log)),
                     ('cliffs', lambda: cliffs(out, F, env, img, log))):
        try:
            rec.update(fn())
        except Exception as ex:
            import traceback
            rec[name + '_error'] = f'{type(ex).__name__}: {ex}'
            log(f'misc {name} failed: {traceback.format_exc()}')
    log(f'misc: {rec}')
    return rec
