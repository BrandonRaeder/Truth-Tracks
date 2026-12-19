"""MIT. Infrastructure v1 power lines: OSM power=line ways (+ power=tower / pole / portal nodes) -> parametric support
structures (lattice families, tubular steel poles, wooden H-frames) generated as Nanite member instances, insulator
strings, bundled phase conductors and shield wires as true catenaries.

Family: OSM `design` (donau, one-level, two-level, three-level, barrel, delta, y-frame, h-frame, portal, monopolar,
asymmetric, ...), `structure` (lattice / tubular / solid), `material` (steel / wood / concrete), else rules from voltage,
circuits (`circuits`, `cables`) and region (Americas: double-circuit vertical lattice / tubular poles; elsewhere Donau /
delta lattice). Height: node `height`, else the family nominal height scaled by voltage, raised until the lowest
conductor clears the ground by 6.5 m + 1 cm/kV (navigable-width water: 20 m + 0.03 x water width, <= 60 m) over every
span (sag 3 % of the span at the conductor operating temperature, true catenary). Insulator string length 0.6 m +
5.5 mm/kV; bundles 1/2/3/4 sub-conductors at 230/345/500/735 kV. Minor (distribution) lines are left to the existing
utilities layer.
"""
import math

import numpy as np

from infrastructure_v1 import catenary, cumlen, frame_x, num, voltage_kv, yaw_frame


def circuits_of(tags, kv):
    c = num(tags.get('circuits'))
    if c:
        return max(1, int(c))
    cab = num(tags.get('cables'))
    if cab:
        return max(1, int(round(cab / 3)))
    return 1


def family_of(tags, ntags, kv, circuits, americas):
    d = str(ntags.get('design') or tags.get('design') or '').lower()
    st = str(ntags.get('structure') or tags.get('structure') or '').lower()
    mat = str(ntags.get('material') or tags.get('material') or '').lower()
    if d:
        if 'donau' in d or d.startswith('two-level'):
            return 'donau'
        if d.startswith(('three-level', 'barrel', 'six-level', 'four-level')):
            return 'double_vertical'
        if d.startswith(('one-level',)):
            return 'single_horizontal'
        if d.startswith(('delta', 'y-frame', 'y_frame')):
            return 'delta'
        if d.startswith(('h-frame', 'portal')):
            return 'hframe'
        if d.startswith(('monopolar', 'asymmetric', 'flag')):
            return 'tubular_double' if circuits >= 2 else 'tubular_single'
    if mat == 'wood' or kv < 46:
        return 'hframe'
    if st in ('tubular', 'solid', 'monopolar') or (americas and kv <= 161):
        return 'tubular_double' if circuits >= 2 else 'tubular_single'
    if kv >= 300 and circuits == 1:
        return 'single_horizontal'
    if circuits >= 2:
        return 'double_vertical' if americas else 'donau'
    return 'single_horizontal' if americas else 'delta'


NOMINAL_H = {'hframe': 18., 'tubular_single': 24., 'tubular_double': 30., 'donau': 45., 'double_vertical': 45., 'single_horizontal': 36., 'delta': 38.}


def lattice_body(M, H, base_hw, top_hw, z_waist=None, leg=.22, brace=.09, panel=4.5):
    """Square tapered lattice body: four corner legs, horizontal struts and X-bracing on each face."""
    n = max(3, int(round(H / panel)))
    zs = np.linspace(0, H, n + 1)
    if z_waist:
        hw = np.where(zs <= z_waist, base_hw + (top_hw - base_hw) * (zs / z_waist), top_hw)
    else:
        hw = base_hw + (top_hw - base_hw) * zs / H
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    pts = [[np.array([cx * h, cy * h, z]) for cx, cy in corners] for z, h in zip(zs, hw)]
    for c in range(4):
        for k in range(n):
            M.append((pts[k][c], pts[k + 1][c], leg))
    for k in range(n + 1):
        for c in range(4):
            M.append((pts[k][c], pts[k][(c + 1) % 4], brace))
    for k in range(n):
        for c in range(4):
            a0, a1 = pts[k][c], pts[k][(c + 1) % 4]; b0, b1 = pts[k + 1][c], pts[k + 1][(c + 1) % 4]
            M.append((a0, b1, brace * .8)); M.append((a1, b0, brace * .8))
    return pts


def lattice_arm(M, z, hw_root, tip_y, depth=2.0, chord=.12):
    """Triangular cantilever arm on both faces at height z reaching y = tip_y (signed)."""
    s = 1 if tip_y > 0 else -1
    tip = np.array([0., tip_y, z])
    for cx in (1, -1):
        rb = np.array([cx * hw_root, s * hw_root, z]); rt = np.array([cx * hw_root * .9, s * hw_root * .9, z + depth])
        M.append((rb, tip, chord)); M.append((rt, tip, chord))
        L = abs(tip_y) - hw_root; nseg = max(2, int(L / 2.))
        for k in range(1, nseg):
            f = k / nseg
            pb = rb + (tip - rb) * f; pt = rt + (tip - rt) * f
            M.append((pb, pt, chord * .6))
            if k + 1 < nseg:
                M.append((pb, rt + (tip - rt) * (k + 1) / nseg, chord * .5))
    M.append((np.array([hw_root, s * hw_root, z]), np.array([-hw_root, s * hw_root, z]), chord))
    return tip


def family_geometry(fam, H, kv):
    """Members (a, b, section) + phase / shield attachment points in tower-local coordinates (x along line, y across)."""
    M = []; tubes = []; phases = []; shields = []
    k = H / NOMINAL_H[fam]
    if fam == 'donau':
        lattice_body(M, H, 3.6 * k ** .5, .9, z_waist=H * .62)
        z1, z2 = H * .80, H * .93
        for s in (1, -1):
            lattice_arm(M, z1, .95, s * 10.5 * k ** .3); lattice_arm(M, z2, .9, s * 6.5 * k ** .3)
            phases += [np.array([0, s * 10.0 * k ** .3, z1]), np.array([0, s * 5.0 * k ** .3, z1]), np.array([0, s * 6.0 * k ** .3, z2])]
        M.append((np.array([0, 0, H]), np.array([0, 0, H + 3.]), .2)); shields.append(np.array([0, 0, H + 3.]))
    elif fam == 'double_vertical':
        lattice_body(M, H, 3.8 * k ** .5, 1.3, z_waist=H * .6)
        for j, zf in enumerate((.68, .81, .94)):
            z = H * zf
            for s in (1, -1):
                L = (6.0, 7.0, 6.0)[j] * k ** .3
                lattice_arm(M, z, 1.35, s * L, depth=1.8)
                phases.append(np.array([0, s * L, z]))
        M.append((np.array([0, 0, H]), np.array([0, 0, H + 3.5]), .2)); shields.append(np.array([0, 0, H + 3.5]))
    elif fam == 'single_horizontal':
        # waist tower: legs converge to a waist, two upper legs splay to the cross-bridge carrying three phases
        zw, zb = H * .52, H * .82
        lattice_body(M, zw, 4.0 * k ** .5, 1.6)
        bridge_hw = 13.0 * k ** .3
        for s in (1, -1):
            for cx in (1, -1):
                M.append((np.array([cx * 1.6, s * 1.6, zw]), np.array([cx * .9, s * bridge_hw * .55, zb]), .25))
            M.append((np.array([1.6, s * 1.6, zw]), np.array([-.9, s * bridge_hw * .55, zb]), .1))
        for cx in (1, -1):
            for zz in (zb, zb + 2.5):
                M.append((np.array([cx * .9, -bridge_hw, zz]), np.array([cx * .9, bridge_hw, zz]), .18))
            n = int(bridge_hw * 2 / 2.5)
            for j in range(n):
                y0 = -bridge_hw + j * 2 * bridge_hw / n; y1 = y0 + 2 * bridge_hw / n
                M.append((np.array([cx * .9, y0, zb]), np.array([cx * .9, y1, zb + 2.5]), .08))
        for y in (-bridge_hw * .9, 0., bridge_hw * .9):
            phases.append(np.array([0, y, zb]))
        for s in (1, -1):
            M.append((np.array([0, s * bridge_hw * .7, zb + 2.5]), np.array([0, s * bridge_hw * .62, H]), .2))
            shields.append(np.array([0, s * bridge_hw * .62, H]))
    elif fam == 'delta':
        lattice_body(M, H * .8, 3.2 * k ** .5, 1.0)
        zt = H * .8
        for s in (1, -1):
            M.append((np.array([0, s * 1.0, zt]), np.array([0, s * 7.5 * k ** .3, zt + 4.]), .2))
            M.append((np.array([0, s * 1.0, zt + 1.]), np.array([0, s * 7.5 * k ** .3, zt + 4.]), .14))
            phases.append(np.array([0, s * 6.0 * k ** .3, zt]))
        lattice_arm(M, zt, 1.0, 5.5 * k ** .3, depth=1.5)
        phases.append(np.array([0, 0, zt + 4.5]))
        M.append((np.array([0, 0, zt]), np.array([0, 0, H]), .2)); shields.append(np.array([0, 0, H]))
    elif fam in ('tubular_double', 'tubular_single'):
        r0, r1 = .55 * k ** .5, .28 * k ** .5
        tubes.append((np.array([0, 0, 0]), np.array([0, 0, H]), r0, r1))
        levels = (.66, .81, .96) if fam == 'tubular_double' else (.80, .90, .99)
        for j, zf in enumerate(levels):
            z = H * zf
            sides = (1, -1) if fam == 'tubular_double' else ((1,), (-1,), (1,))[j]
            for s in sides:
                L = 3.4 * k ** .3
                M.append((np.array([0, 0, z]), np.array([0, s * L, z]), .22))
                M.append((np.array([0, 0, z + 1.1]), np.array([0, s * L * .85, z + .1]), .1))
                phases.append(np.array([0, s * L, z]))
        if fam == 'tubular_double':
            M.append((np.array([0, 0, H]), np.array([0, 0, H + 2.]), .14)); shields.append(np.array([0, 0, H + 2.]))
    else:  # hframe (wood)
        sep = 3.6 * k ** .3
        for s in (1, -1):
            tubes.append((np.array([0, s * sep, 0]), np.array([0, s * sep, H]), .18, .14))
        za = H * .9
        M.append((np.array([0, -sep * 1.55, za]), np.array([0, sep * 1.55, za]), .22))
        M.append((np.array([0, -sep, za * .55]), np.array([0, sep, za * .85]), .1)); M.append((np.array([0, sep, za * .55]), np.array([0, -sep, za * .85]), .1))
        for y in (-sep * 1.4, 0., sep * 1.4):
            phases.append(np.array([0, y, za]))
    return M, tubes, phases, shields


def clearance_target(kv):
    return 6.5 + .01 * kv


def generate(F, env, img, out, scene, log=print):
    americas = -170 < scene['origin']['longitude'] < -30
    lines = [w for w in F.ways if w['tags'].get('power') == 'line' and w['tags'].get('location') not in ('underground', 'underwater')
             and w['tags'].get('line') not in ('busbar', 'bay') and len(w['pts']) >= 2]
    if not lines:
        return dict(lines=0)
    # shared towers between lines (same node id) are built once (largest family)
    towers = {}
    spans = []
    for w in lines:
        t = w['tags']; kv = voltage_kv(t) or 69.
        circ = circuits_of(t, kv)
        pts = np.asarray(w['pts'], float)
        ids = list(w['nodes']) if len(w['nodes']) == len(pts) else [f"{w['id']}_{k}" for k in range(len(pts))]
        for k, (nid, p) in enumerate(zip(ids, pts)):
            node = F.nodes.get(nid) or {}
            nt = node.get('tags', {}) if isinstance(node, dict) else {}
            fam = family_of(t, nt, kv, circ, americas)
            prev = pts[k - 1] if k > 0 else None; nxt = pts[k + 1] if k + 1 < len(pts) else None
            dirs = [unit2(p - prev) if prev is not None else None, unit2(nxt - p) if nxt is not None else None]
            dirs = [d for d in dirs if d is not None]
            bis = unit2(sum(dirs)) if len(dirs) and np.linalg.norm(sum(dirs)) > 1e-6 else (dirs[0] if dirs else np.array([1., 0.]))
            deviation = math.degrees(math.acos(np.clip(dirs[0] @ dirs[1], -1, 1))) if len(dirs) == 2 else 90.   # line deflection
            rec = towers.get(nid)
            if rec is None or NOMINAL_H[fam] > NOMINAL_H[rec['fam']]:
                towers[nid] = dict(id=nid, xy=p, fam=fam, kv=kv, heading=math.atan2(bis[1], bis[0]), deviation=deviation, tags=nt,
                                   height=num(nt.get('height')), end=len(dirs) < 2, line=w['id'])
        for k in range(len(pts) - 1):
            spans.append(dict(a=ids[k], b=ids[k + 1], kv=kv, line=w['id'], circuits=circ, tags=t))
    # heights: nominal by family x voltage, raised for ground / water clearance per span
    for tw in towers.values():
        base = NOMINAL_H[tw['fam']] * float(np.clip(.7 + tw['kv'] / 800., .75, 1.45))
        tw['H'] = tw['height'] or base
        tw['z0'] = float(env.ground(tw['xy'][None])[0])
        wl = env.water(tw['xy'][None])[0]
        if np.isfinite(wl):
            tw['z0'] = max(tw['z0'], float(wl) + .5)            # foundation pier above water
    for it in range(3):
        raise_req = {}
        for sp in spans:
            A, B = towers[sp['a']], towers[sp['b']]
            Mg, Tb, Ph, Sh = family_geometry(A['fam'], A['H'], A['kv'])
            low_a = min(p[2] for p in Ph) - insulator_len(A['kv'])
            Mg, Tb, Ph, Sh = family_geometry(B['fam'], B['H'], B['kv'])
            low_b = min(p[2] for p in Ph) - insulator_len(B['kv'])
            pa = np.array([*A['xy'], A['z0'] + low_a]); pb = np.array([*B['xy'], B['z0'] + low_b])
            L = float(np.linalg.norm(pb[:2] - pa[:2]))
            if L < 5:
                continue
            cat = catenary(pa, pb, .03 * L, n=max(8, int(L / 10)))
            gz = env.ground(cat[:, :2]); wz = env.water(cat[:, :2])
            wet = np.isfinite(wz)
            need = np.where(wet, wz + min(60., 20. + .03 * L * wet.mean()), gz + clearance_target(sp['kv']))
            deficit = float(np.max(need - cat[:, 2]))
            if deficit > 0:
                for tid in (sp['a'], sp['b']):
                    raise_req[tid] = max(raise_req.get(tid, 0.), deficit)
            sp['L'] = L; sp['min_clear'] = float(np.min(cat[:, 2] - np.where(wet, wz, gz)))
        if not raise_req:
            break
        for tid, d in raise_req.items():
            tw = towers[tid]
            if tw['height']:
                continue                                         # mapped height wins
            tw['H'] = min(tw['H'] + d * 1.05 + .5, 220.)
    # build towers
    nt = 0
    attach = {}
    for tw in towers.values():
        M, tubes, phases, shields = family_geometry(tw['fam'], tw['H'], tw['kv'])
        gid = out.structure('power_tower', 'power_tower', node=tw['id'], family=tw['fam'], height_m=round(tw['H'], 1), voltage_kv=tw['kv'],
                            line=tw['line'])
        R = yaw_frame(tw['heading'])
        o = np.array([*tw['xy'], tw['z0']])
        wood = tw['fam'] == 'hframe'
        role = 'timber' if wood else 'galv'
        for a, b, sec in M:
            out.member('beam', role if not wood or sec < .2 else 'timber', 'power_tower', gid, o + R @ a, o + R @ b, sec, sec)
        for a, b, r0, r1 in tubes:
            n = 4
            for j in range(n):
                pa = a + (b - a) * j / n; pb = a + (b - a) * (j + 1) / n; r = r0 + (r1 - r0) * (j + .5) / n
                out.member('cyl_x', role, 'power_tower', gid, o + R @ pa, o + R @ pb, 2 * r, 2 * r)
        if not wood and tw['fam'] not in ('tubular_single', 'tubular_double'):    # concrete foundation stubs
            for cx in (1, -1):
                for cy in (1, -1):
                    hw = 3.8 * (tw['H'] / NOMINAL_H[tw['fam']]) ** .5 if tw['fam'] != 'delta' else 3.2
                    q = o + R @ np.array([cx * hw, cy * hw, 0.])
                    out.inst('cyl_z', 'concrete', 'power_tower', gid, (q[0], q[1], q[2] - .8), None, (1.0, 1.0, 1.1))
        Li = insulator_len(tw['kv'])
        tension = tw['end'] or tw['deviation'] > 20 or str(tw['tags'].get('line_management', '')) in ('termination', 'split', 'branch')
        pts = []
        for ph in phases:
            p = o + R @ ph
            if tension:
                out.inst('insulator', 'ceramic', 'power_tower', gid, p, None, (1, 1, Li * .35))
                pts.append(p - [0, 0, Li * .35])
            else:
                out.inst('insulator', 'ceramic', 'power_tower', gid, p, None, (1, 1, Li))
                pts.append(p - [0, 0, Li])
        attach[tw['id']] = dict(phases=pts, shields=[o + R @ s for s in shields], R=R, kv=tw['kv'])
        nt += 1
    # conductors
    nw = 0
    gid_w = out.structure('power_line_wires', 'overhead_wire', lines=[w['id'] for w in lines])
    for sp in spans:
        A, B = attach.get(sp['a']), attach.get(sp['b'])
        if not A or not B:
            continue
        L = float(np.linalg.norm(towers[sp['a']]['xy'] - towers[sp['b']]['xy']))
        if L < 3:
            continue
        nb = 1 if sp['kv'] < 200 else 2 if sp['kv'] < 300 else 3 if sp['kv'] < 600 else 4
        pa, pb = pair_by_lateral(A['phases'], B['phases'], A['R'], B['R'])
        d = np.array([*(towers[sp['b']]['xy'] - towers[sp['a']]['xy']), 0.]); d /= np.linalg.norm(d)
        lat = np.array([-d[1], d[0], 0.])
        offs = bundle_offsets(nb)
        for a, b in zip(pa, pb):
            for oy, oz in offs:
                off = lat * oy + np.array([0, 0, oz])
                cat = catenary(a + off, b + off, .03 * L, n=max(6, min(60, int(L / 12))))
                out.polyline_members('wire_x', 'cable', 'overhead_wire', gid_w, cat, .028, rgb=(.42, .42, .42), metal=.8, rough=.45)
                nw += 1
        for a, b in zip(*pair_by_lateral(A['shields'], B['shields'], A['R'], B['R'])):
            cat = catenary(a, b, .025 * L, n=max(6, min(60, int(L / 12))))
            out.polyline_members('wire_x', 'cable', 'overhead_wire', gid_w, cat, .014, rgb=(.35, .35, .35), metal=.8)
            nw += 1
    clear = [sp.get('min_clear') for sp in spans if sp.get('min_clear') is not None]
    rec = dict(lines=len(lines), towers=nt, spans=len(spans), wires=nw, families={f: sum(1 for t in towers.values() if t['fam'] == f) for f in NOMINAL_H},
               tower_height_m=dict(min=round(min(t['H'] for t in towers.values()), 1), max=round(max(t['H'] for t in towers.values()), 1)),
               min_conductor_clearance_m=round(min(clear), 2) if clear else None, longest_span_m=round(max((sp.get('L', 0) for sp in spans), default=0), 1))
    log(f'power: {rec}')
    return rec


def unit2(v):
    v = np.asarray(v, float); n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def insulator_len(kv):
    return .6 + .0055 * kv


def bundle_offsets(n):
    if n == 1:
        return [(0., 0.)]
    if n == 2:
        return [(-.225, 0.), (.225, 0.)]
    if n == 3:
        return [(-.225, 0.), (.225, 0.), (0., .39)]
    return [(-.225, -.225), (.225, -.225), (-.225, .225), (.225, .225)]


def pair_by_lateral(pa, pb, Ra, Rb):
    """Match attachment points of consecutive towers by their order across the line (and height)."""
    if not pa or not pb:
        return [], []
    n = min(len(pa), len(pb))
    ya = sorted(range(len(pa)), key=lambda i: ((Ra.T @ pa[i])[1], pa[i][2]))
    yb = sorted(range(len(pb)), key=lambda i: ((Rb.T @ pb[i])[1], pb[i][2]))
    if len(pa) != len(pb):
        ya = ya[:n]; yb = yb[:n]
    return [pa[i] for i in ya], [pb[i] for i in yb]
