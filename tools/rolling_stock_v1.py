"""MIT. Rolling stock v1: catalogue of procedural railway vehicles (tools/rolling_stock_geom_v1.py), liveries, and consists
chosen generically from OSM railway tags + region (used by tools/infra_trains_v1.py; native runtime
Source/TruthTracks/TruthInfrastructure.cpp, TIF1 v3 car records).

Nothing here names a place or an operator: `operator` / `network` only contribute generic words ("transit", "freight",
"metro" ...) as a hint to the family, alongside railway / usage / service / electrified / highspeed / maxspeed / gauge,
platforms on the route, and the region (Americas vs elsewhere: car sizes, couplers vs buffers, hood units, double-stack).

Families: commuter (EMU / DMU / bilevel push-pull), intercity (loco + coaches, optional driving trailer), hs (long-nose
end cars + trailers), freight (1-4 locomotives + manifest / unit / intermodal wagons), metro, lrv, tram.

Parts (meshes /Game/RollingStockV1/SM_RS_<name>; car bodies plus attachments):
  car bodies    rs_emu_cab_eu rs_emu_mid_eu rs_emu_cab_na rs_emu_mid_na rs_dmu_cab rs_dmu_mid rs_coach_ic rs_coach_ic_cab
                rs_coach_na rs_bilevel rs_bilevel_cab rs_hs_end rs_hs_mid rs_metro_cab rs_metro_mid rs_lrv_cab rs_lrv_mid
                rs_tram_cab rs_tram_mid rs_loco_electric rs_loco_diesel_eu rs_loco_pax_na rs_loco_hood_na rs_boxcar rs_reefer
                rs_hopper rs_coal rs_gondola rs_tank rs_tank_eu rs_flat rs_flat_bulkhead rs_well rs_autorack
  running gear  rs_bogie_pass rs_bogie_motor rs_bogie_hs rs_truck_freight rs_truck_loco_c rs_truck_loco_b rs_truck_small
                rs_ws_46 rs_ws_46d rs_ws_53 rs_ws_33 (wheelsets spin natively: angle = arc length / radius)
  roof          rs_panto_base rs_panto_lower rs_panto_upper rs_panto_head (single-arm pantograph posed by IK so the
                carbon strips touch the contact wire 5.5 m above the rail on contact_line routes; folded otherwise)
  ends / loads  rs_buffers (non-Americas) rs_container_20 rs_container_40 rs_container_53 rs_load_coal rs_load_scrap
                rs_load_lumber rs_eot
Attachment modes: 0 rigid (car frame), 1 truck (rides the route at its own arc length), 2 wheelset (truck + spin).
"""
import math

import numpy as np

CONTACT_WIRE_M = 5.5            # tools/infra_rail_v1.py: contact wire height above the rail top
GAUGE_STD = 1.435

# ------------------------------------------------------------------ parts
def _parts():
    import rolling_stock_geom_v1 as G
    P = {
        'rs_emu_cab_eu': lambda: G.emu_car(True, L=26.2, style='eu', seed=3),
        'rs_emu_mid_eu': lambda: G.emu_car(False, L=25.0, style='eu', seed=4),
        'rs_emu_cab_na': lambda: G.emu_car(True, L=25.9, W=3.2, H=4.08, zb=1.02, floor=1.25, style='na', door_w=1.27, win_w=1.12, pitch=1.62, nose=.4, seed=5),
        'rs_emu_mid_na': lambda: G.emu_car(False, L=25.9, W=3.2, H=4.08, zb=1.02, floor=1.25, style='na', door_w=1.27, win_w=1.12, pitch=1.62, nose=.4, seed=6),
        'rs_dmu_cab': lambda: G.emu_car(True, L=24.0, style='eu', seed=7, dmu=True, doors=2),
        'rs_dmu_mid': lambda: G.emu_car(False, L=24.0, style='eu', seed=8, dmu=True, doors=2),
        'rs_coach_ic': lambda: G.coach(style='ic', seed=11),
        'rs_coach_ic_cab': lambda: G.coach(style='ic', cab=True, seed=12),
        'rs_coach_na': lambda: G.coach(L=25.9, W=3.2, H=3.95, zb=1.05, style='na', seed=13),
        'rs_bilevel': lambda: G.bilevel(False, seed=9),
        'rs_bilevel_cab': lambda: G.bilevel(True, seed=10),
        'rs_hs_end': lambda: G.hs_car(True, L=25.6, seed=13),
        'rs_hs_mid': lambda: G.hs_car(False, L=25.0, seed=14),
        'rs_metro_cab': lambda: G.metro_car(True, seed=15),
        'rs_metro_mid': lambda: G.metro_car(False, seed=16),
        'rs_lrv_cab': lambda: G.lrv_section(True, L=11.8, seed=17),
        'rs_lrv_mid': lambda: G.lrv_section(False, L=6.2, seed=18),
        'rs_tram_cab': lambda: G.lrv_section(True, L=9.6, W=2.4, H=3.35, seed=19, tram=True),
        'rs_tram_mid': lambda: G.lrv_section(False, L=6.0, W=2.4, H=3.35, seed=20, tram=True),
        'rs_loco_electric': lambda: G.loco_carbody(19.6, electric=True, seed=5),
        'rs_loco_diesel_eu': lambda: G.loco_carbody(21.4, W=2.95, H=4.2, electric=False, nose=1.3, seed=6),
        'rs_loco_pax_na': lambda: G.loco_carbody(21.0, W=3.1, H=4.3, electric=False, nose=1.8, cabs=1, seed=8, na=True),
        'rs_loco_hood_na': lambda: G.loco_hood_na(seed=7),
        'rs_boxcar': lambda: G.boxcar(seed=21),
        'rs_reefer': lambda: G.boxcar(L=19.2, H=4.75, seed=22, reefer=True),
        'rs_hopper': lambda: G.covered_hopper(seed=23),
        'rs_coal': lambda: G.gondola(L=16.2, seed=24, open_hopper=True),
        'rs_gondola': lambda: G.gondola(L=16.6, seed=25),
        'rs_tank': lambda: G.tank_car(18.0, 1.5, seed=27),
        'rs_tank_eu': lambda: G.tank_car(15.6, 1.4, seed=28, eu=True),
        'rs_flat': lambda: G.flatcar(19.6, seed=29),
        'rs_flat_bulkhead': lambda: G.flatcar(18.6, seed=30, bulkhead=True),
        'rs_well': lambda: G.flatcar(21.3, W=2.7, seed=31, well=True),
        'rs_autorack': lambda: G.autorack(seed=32),
        # running gear
        'rs_bogie_pass': lambda: (G.k_bogie_pass(2.5, .46), None),
        'rs_bogie_motor': lambda: (G.k_bogie_pass(2.6, .46, motor=True), None),
        'rs_bogie_hs': lambda: (G.k_bogie_pass(2.75, .46, yaw_dampers=True), None),
        'rs_truck_freight': lambda: (G.k_truck_freight(1.73, .457), None),
        'rs_truck_loco_c': lambda: (G.k_truck_loco(3, 2.0, .53), None),
        'rs_truck_loco_b': lambda: (G.k_truck_loco(2, 2.8, .55), None),
        'rs_truck_small': lambda: (G.k_truck_small(1.8, .33), None),
        'rs_ws_46': lambda: (G.k_wheelset(.46, discs=0), None),
        'rs_ws_46d': lambda: (G.k_wheelset(.46, discs=3), None),
        'rs_ws_53': lambda: (G.k_wheelset(.53, discs=0), None),
        'rs_ws_33': lambda: (G.k_wheelset(.33, discs=0), None),
        'rs_panto_base': lambda: (G.k_panto_base(), None),
        'rs_panto_lower': lambda: (G.k_panto_lower(), None),
        'rs_panto_upper': lambda: (G.k_panto_upper(), None),
        'rs_panto_head': lambda: (G.k_panto_head(), None),
        'rs_buffers': lambda: (G.k_buffers(), None),
        'rs_coupler_na': lambda: (G.k_coupler_na(), None),
        'rs_container_20': lambda: (G.k_container(6.06), None),
        'rs_container_40': lambda: (G.k_container(12.19), None),
        'rs_container_53': lambda: (G.k_container(16.15, 2.6, 2.9), None),
        'rs_load_coal': lambda: (G.k_load('coal', 14.6, 2.95), None),
        'rs_load_scrap': lambda: (G.k_load('scrap', 15.0, 2.9), None),
        'rs_load_lumber': lambda: (G.k_load('lumber', 16.0, 2.6), None),
        'rs_eot': lambda: (G.k_eot(), None),
    }
    return P


_CACHE = {}


def build(name):
    """(mesh, meta) for a part; meta is None for attachments."""
    if name not in _CACHE:
        _CACHE[name] = _parts()[name]()
    return _CACHE[name]


def part_names():
    return list(_parts())


META_KEYS = ('bogie_half', 'pitch', 'hl', 'roof', 'floor', 'panto_x', 'zw', 'zs')

# running gear per body: (truck part, wheelset part, wheel radius, axle offsets from the truck centre, z of truck origin)
GEAR = {
    'pass': ('rs_bogie_pass', 'rs_ws_46d', .46, (-1.25, 1.25)),
    'motor': ('rs_bogie_motor', 'rs_ws_46', .46, (-1.3, 1.3)),
    'hs': ('rs_bogie_hs', 'rs_ws_46d', .46, (-1.375, 1.375)),
    'freight': ('rs_truck_freight', 'rs_ws_46', .457, (-.865, .865)),
    'loco_c': ('rs_truck_loco_c', 'rs_ws_53', .53, (-2.0, 0., 2.0)),
    'loco_b': ('rs_truck_loco_b', 'rs_ws_53', .53, (-1.4, 1.4)),
    'small': ('rs_truck_small', 'rs_ws_33', .33, (-.9, .9)),
}

# body -> (gear front, gear rear, pantograph count on contact_line, americas-only?)
BODY = {
    'rs_emu_cab_eu': ('motor', 'pass'), 'rs_emu_mid_eu': ('pass', 'motor'), 'rs_emu_cab_na': ('motor', 'motor'), 'rs_emu_mid_na': ('motor', 'motor'),
    'rs_dmu_cab': ('motor', 'pass'), 'rs_dmu_mid': ('pass', 'motor'), 'rs_coach_ic': ('pass', 'pass'), 'rs_coach_ic_cab': ('pass', 'pass'),
    'rs_coach_na': ('pass', 'pass'), 'rs_bilevel': ('pass', 'pass'), 'rs_bilevel_cab': ('pass', 'pass'), 'rs_hs_end': ('hs', 'hs'), 'rs_hs_mid': ('hs', 'hs'),
    'rs_metro_cab': ('motor', 'motor'), 'rs_metro_mid': ('motor', 'motor'), 'rs_lrv_cab': ('small', 'small'), 'rs_lrv_mid': ('small', None),
    'rs_tram_cab': ('small', 'small'), 'rs_tram_mid': ('small', None), 'rs_loco_electric': ('loco_b', 'loco_b'), 'rs_loco_diesel_eu': ('loco_c', 'loco_c'),
    'rs_loco_pax_na': ('loco_b', 'loco_b'), 'rs_loco_hood_na': ('loco_c', 'loco_c'), 'rs_boxcar': ('freight', 'freight'), 'rs_reefer': ('freight', 'freight'),
    'rs_hopper': ('freight', 'freight'), 'rs_coal': ('freight', 'freight'), 'rs_gondola': ('freight', 'freight'), 'rs_tank': ('freight', 'freight'),
    'rs_tank_eu': ('freight', 'freight'), 'rs_flat': ('freight', 'freight'), 'rs_flat_bulkhead': ('freight', 'freight'), 'rs_well': ('freight', 'freight'),
    'rs_autorack': ('freight', 'freight'),
}
PASSENGER = {k for k in BODY if not k.startswith(('rs_boxcar', 'rs_reefer', 'rs_hopper', 'rs_coal', 'rs_gondola', 'rs_tank', 'rs_flat', 'rs_well', 'rs_autorack'))}
CABS = {'rs_emu_cab_eu', 'rs_emu_cab_na', 'rs_dmu_cab', 'rs_coach_ic_cab', 'rs_bilevel_cab', 'rs_hs_end', 'rs_metro_cab', 'rs_lrv_cab', 'rs_tram_cab',
        'rs_loco_electric', 'rs_loco_diesel_eu', 'rs_loco_pax_na', 'rs_loco_hood_na'}
TWO_CABS = {'rs_loco_electric', 'rs_loco_diesel_eu', 'rs_loco_hood_na'}       # head / tail lamps at both ends
FREIGHT = {'rs_boxcar', 'rs_reefer', 'rs_hopper', 'rs_coal', 'rs_gondola', 'rs_tank', 'rs_tank_eu', 'rs_flat', 'rs_flat_bulkhead', 'rs_well', 'rs_autorack'}
END_GEAR = {**{k: (1, -1) for k in FREIGHT}, 'rs_coach_ic': (1, -1), 'rs_coach_na': (1, -1), 'rs_bilevel': (1, -1), 'rs_bilevel_cab': (-1,),
            'rs_coach_ic_cab': (-1,), 'rs_loco_electric': (1, -1), 'rs_loco_diesel_eu': (1, -1), 'rs_loco_pax_na': (1, -1)}


def meta(name):
    return build(name)[1]


# ------------------------------------------------------------------ liveries (linear albedo); patterns evaluated in M_RS_Master
# pattern: 0 plain, 1 stripe band, 2 dark window band + stripe, 3 two-tone (lower = secondary), 4 stainless + stripes,
#          5 swoosh (stripe rising to the cab ends), 6 wide lower band + pinstripe
WHITE = (.68, .69, .68); LGREY = (.42, .44, .45); DGREY = (.09, .1, .11); SILVER = (.55, .56, .57)
RED = (.5, .03, .03); BLUE = (.02, .1, .38); NAVY = (.02, .035, .12); GREEN = (.03, .25, .08); YELLOW = (.75, .5, .02); ORANGE = (.75, .2, .02)
PURPLE = (.18, .04, .3); TEAL = (.0, .3, .3); MAROON = (.2, .02, .03); LBLUE = (.15, .35, .6); LIME = (.3, .55, .05); BLACK = (.025, .025, .028)
BEIGE = (.5, .43, .32); BROWN = (.16, .07, .035); OXIDE = (.24, .07, .04)

LIVERY = {
    'commuter_eu': [(WHITE, RED, DGREY, 2), (WHITE, BLUE, YELLOW, 2), (WHITE, GREEN, LIME, 5), (RED, WHITE, DGREY, 3), (BLUE, WHITE, YELLOW, 1),
                    (YELLOW, DGREY, WHITE, 3), (LGREY, ORANGE, WHITE, 5), (WHITE, PURPLE, DGREY, 5), (GREEN, WHITE, LIME, 1), (SILVER, RED, DGREY, 4)],
    'commuter_na': [(SILVER, PURPLE, ORANGE, 4), (SILVER, BLUE, RED, 4), (SILVER, RED, NAVY, 4), (SILVER, ORANGE, BLUE, 4), (WHITE, BLUE, RED, 1),
                    (LGREY, MAROON, ORANGE, 1), (SILVER, GREEN, YELLOW, 4), (WHITE, NAVY, LBLUE, 6)],
    'intercity': [(WHITE, RED, DGREY, 1), (NAVY, WHITE, RED, 1), (WHITE, BLUE, DGREY, 2), (LGREY, BLUE, WHITE, 6), (RED, LGREY, WHITE, 3),
                  (GREEN, BEIGE, WHITE, 3), (SILVER, NAVY, RED, 4), (WHITE, GREEN, DGREY, 2)],
    'intercity_na': [(SILVER, NAVY, RED, 4), (SILVER, BLUE, RED, 4), (LGREY, NAVY, RED, 6), (SILVER, RED, BLUE, 4)],
    'hs': [(WHITE, RED, DGREY, 5), (WHITE, BLUE, DGREY, 5), (SILVER, NAVY, RED, 5), (WHITE, GREEN, DGREY, 5), (LGREY, BLUE, WHITE, 5), (RED, WHITE, DGREY, 1)],
    'metro': [(SILVER, RED, DGREY, 4), (SILVER, BLUE, DGREY, 4), (WHITE, ORANGE, DGREY, 2), (SILVER, GREEN, DGREY, 4), (WHITE, BLUE, DGREY, 2),
              (RED, LGREY, DGREY, 3), (LGREY, YELLOW, DGREY, 1)],
    'lrv': [(WHITE, RED, DGREY, 2), (RED, WHITE, DGREY, 3), (GREEN, WHITE, LIME, 3), (WHITE, BLUE, YELLOW, 2), (YELLOW, DGREY, WHITE, 3),
            (SILVER, TEAL, DGREY, 2), (BLUE, WHITE, LBLUE, 3), (ORANGE, DGREY, WHITE, 3), (WHITE, GREEN, LIME, 5)],
    'loco_na': [(ORANGE, BLACK, WHITE, 3), (YELLOW, LGREY, RED, 3), (BLUE, YELLOW, WHITE, 3), (BLACK, WHITE, ORANGE, 6), (RED, SILVER, YELLOW, 3),
                (GREEN, YELLOW, WHITE, 6), (MAROON, YELLOW, WHITE, 6), (LGREY, BLUE, RED, 3), (DGREY, ORANGE, YELLOW, 6)],
    'loco_eu': [(RED, LGREY, DGREY, 1), (BLUE, WHITE, DGREY, 1), (GREEN, YELLOW, DGREY, 3), (YELLOW, DGREY, RED, 3), (LGREY, RED, DGREY, 5),
                (SILVER, BLUE, DGREY, 5), (BLACK, WHITE, RED, 1), (ORANGE, DGREY, WHITE, 3)],
    'loco_pax_na': [(SILVER, NAVY, RED, 4), (LGREY, NAVY, RED, 6), (WHITE, BLUE, RED, 6), (DGREY, SILVER, RED, 6)],
    'boxcar': [OXIDE, BROWN, (.08, .16, .1), (.06, .1, .2), (.55, .45, .12), (.38, .38, .36), (.25, .05, .03), (.45, .45, .44)],
    'reefer': [(.62, .62, .6), (.55, .54, .5), (.6, .45, .08)],
    'hopper': [(.45, .45, .44), (.52, .5, .46), (.38, .4, .42), (.55, .53, .48), (.08, .15, .3), (.3, .3, .29), (.5, .45, .35)],
    'coal': [BLACK, (.15, .05, .03), (.3, .29, .27), (.35, .1, .05)],
    'gondola': [BLACK, (.12, .05, .03), (.2, .1, .05), (.06, .12, .07)],
    'tank': [BLACK, BLACK, (.6, .6, .58), (.4, .41, .41), (.05, .05, .055)],
    'flat': [(.18, .07, .04), BLACK, (.25, .25, .24), (.45, .4, .1)],
    'autorack': [(.5, .5, .48), (.45, .44, .42), (.28, .06, .04), (.12, .2, .32)],
    'container': [(.45, .06, .03), (.05, .16, .4), (.04, .2, .08), (.55, .54, .5), (.5, .25, .02), (.65, .45, .02), (.03, .05, .15), (.25, .03, .04),
                  (.0, .25, .27), (.3, .31, .32), (.12, .1, .09), (.55, .1, .02), (.3, .33, .4), (.6, .58, .5)],
}

# per-instance custom data (20 floats) of a car body (M_RS_Master):
#  0-2 primary, 3-5 secondary, 6-8 accent, 9 pattern, 10 grime, 11 head lamps, 12 tail lamps, 13 seed, 14-15 stripe z0/z1,
#  16-17 window band z0/z1, 18 half length, 19 flags (1 stainless, 2 cab warning panel, 4 contrasting doors, 8 roof in primary)
NCD = 20
HEAD_NITS = 22000.
TAIL_NITS = 2500.


def body_cd(name, livery, rng, grime, head=0., tail=0.):
    mt = meta(name)
    prim, sec_, acc, pat = livery
    flags = 0
    if pat == 4:
        flags |= 1
    if name not in ('rs_loco_hood_na', 'rs_loco_pax_na', 'rs_emu_cab_na', 'rs_bilevel_cab') and name in CABS and not livery[0] == YELLOW:
        flags |= 2 if rng.random() < .55 else 0
    if rng.random() < .35 and name in PASSENGER and not name.startswith('rs_loco'):
        flags |= 4
    if rng.random() < .3:
        flags |= 8
    zs = mt['zs']; zw = mt['zw']
    j = lambda c: tuple(float(np.clip(x * (1 + .06 * rng.standard_normal()), 0, 1)) for x in c)
    return [*j(prim), *j(sec_), *j(acc), float(pat), float(grime), float(head), float(tail), float(rng.random() * 100),
            float(zs[0]), float(zs[1]), float(zw[0]), float(zw[1]), float(mt['hl']), float(flags)]


def plain_cd(rgb, rng, grime, emis=0., hl=0.):
    """Custom data of freight bodies / attachments: colour, grime, seed, half length; emis = tail-lamp radiance (EOT)."""
    c = [float(np.clip(x * (1 + .08 * rng.standard_normal()), 0, 1)) for x in rgb]
    out = c + [0.] * (NCD - 3)
    out[10] = float(grime); out[13] = float(rng.random() * 100); out[12] = float(emis); out[18] = float(hl)
    return out


# ------------------------------------------------------------------ attachments
def quat_pitch(theta):
    """ENU-local quaternion (x, y, z, w) rotating +x toward +z by theta (rotation about +y by -theta)."""
    return (0., math.sin(-theta / 2), 0., math.cos(-theta / 2))


def attachments(name, rng, elec, region_na, gauge, last=False, cd_gear=None, load=None, flipped=False):
    """Running gear, pantographs, buffers, loads of one car (design frame: +x = A end)."""
    mt = meta(name); out = []
    gs = gauge / GAUGE_STD
    ff, rr = BODY[name]
    bh = mt['bogie_half']
    for x_c, g in ((bh, ff), (-bh, rr)):
        if g is None:
            continue
        truck, ws, r, axles = GEAR[g]
        out.append(dict(part=truck, mode=1, p=(x_c, 0., 0.), q=(0, 0, 0, 1), s=(1., gs, 1.), r=r, cd=cd_gear))
        for ax in axles:
            out.append(dict(part=ws, mode=2, p=(x_c + ax, 0., r), q=(0, 0, 0, 1), s=(1., gs, 1.), r=r, cd=cd_gear))
    if name == 'rs_emu_cab_na':          # married pairs: the pantograph is on the car whose cab leads the pair
        mt = dict(mt, panto_x=[] if flipped else [-mt['hl'] * .45])
    if elec == 'contact_line' and mt['panto_x']:
        for k, xp in enumerate(mt['panto_x']):
            up = k == 0 or name == 'rs_hs_end'
            if name == 'rs_loco_electric':
                up = k == (0 if flipped else 1)             # the trailing pantograph is raised (common practice)
            out += pantograph(xp, mt['roof'] - .05, up)
    # end gear: side buffers + screw coupling outside the Americas, AAR knuckles in the Americas (bodies whose cab /
    # gangway ends carry their own couplers are listed in END_GEAR with the ends that need one)
    ends = END_GEAR.get(name, ())
    for sgn in ends:
        part = 'rs_coupler_na' if region_na else 'rs_buffers'
        out.append(dict(part=part, mode=0, p=(sgn * mt['pitch'] / 2, 0., 0.), q=(0, 0, 0, 1) if sgn > 0 else (0, 0, 1, 0),
                        s=(1., 1., 1.), r=0., cd=None))
    if load:
        out += load
    if last:
        out.append(dict(part='rs_eot', mode=0, p=(-mt['hl'] - .1, 0., 1.0), q=(0, 0, 1, 0), s=(1, 1, 1), r=0., cd='eot'))
    return out


def pantograph(xp, z_roof, up, wire=CONTACT_WIRE_M):
    import rolling_stock_geom_v1 as G
    target = (wire - .006) if up else (z_roof + .45 + .55)
    P = G.panto_pose(z_roof, target)
    base = dict(part='rs_panto_base', mode=0, p=(xp, 0., z_roof), q=(0, 0, 0, 1), s=(1, 1, 1), r=0., cd=None)
    lower = dict(part='rs_panto_lower', mode=0, p=(xp + P['pivot'][0], 0., P['pivot'][1]), q=quat_pitch(P['lower']), s=(1, 1, 1), r=0., cd=None)
    upper = dict(part='rs_panto_upper', mode=0, p=(xp + P['knee'][0], 0., P['knee'][1]), q=quat_pitch(P['upper']), s=(1, 1, 1), r=0., cd=None)
    head = dict(part='rs_panto_head', mode=0, p=(xp + P['head'][0], 0., P['head'][1]), q=(0, 0, 0, 1), s=(1, 1, 1), r=0., cd=None)
    return [base, lower, upper, head]


def containers_for(name, rng, region_na):
    """Container / load attachments (car design frame) and their colours."""
    pal = LIVERY['container']
    col = lambda: pal[int(rng.integers(0, len(pal)))]
    out = []
    if name == 'rs_well':
        lower = 'rs_container_53' if rng.random() < .35 else 'rs_container_40'
        out.append((lower, (0., 0., .57), col()))
        if rng.random() < .85:
            upper = 'rs_container_53' if (lower == 'rs_container_53' or rng.random() < .3) else 'rs_container_40'
            out.append((upper, (0., 0., .57 + 2.9), col()))
    elif name == 'rs_flat':
        r = rng.random()
        if r < .45:
            out += [('rs_container_40', (-3.2, 0., 1.36), col()), ('rs_container_20', (6.4, 0., 1.36), col())]
        elif r < .75:
            out += [('rs_container_20', (-6.3, 0., 1.36), col()), ('rs_container_20', (0., 0., 1.36), col()), ('rs_container_20', (6.3, 0., 1.36), col())]
        elif r < .9:
            out += [('rs_container_40', (.0, 0., 1.36), col())]
    elif name == 'rs_flat_bulkhead':
        out.append(('rs_load_lumber', (0., 0., 1.36), (.62, .58, .48) if rng.random() < .6 else (.55, .45, .3)))
    elif name == 'rs_coal' and rng.random() < .8:
        out.append(('rs_load_coal', (0., 0., 3.55), (.02, .02, .022)))
    elif name == 'rs_gondola' and rng.random() < .6:
        out.append(('rs_load_scrap', (0., 0., 1.35), (.2, .14, .1)))
    res = []
    for part, p, c in out:
        res.append(dict(part=part, mode=0, p=p, q=(0, 0, 0, 1) if rng.random() < .5 else (0, 0, 1, 0), s=(1, 1, 1), r=0., cd=('rgb', c)))
    return res


# ------------------------------------------------------------------ consists
FREIGHT_WORDS = ('freight', 'cargo', 'railroad', 'rail road', 'logistics', 'industrial', 'mining', 'terminal')
PAX_WORDS = ('transit', 'commuter', 'metro', 'regional', 'passenger', 's-bahn', 'suburban', 'tram', 'light rail', 'rapid')


def _hint(tags):
    s = ' '.join(str(tags.get(k, '')) for k in ('operator', 'network', 'service', 'railway:traffic_mode', 'usage')).lower()
    return ('freight' if any(w in s for w in FREIGHT_WORDS) else None), ('pax' if any(w in s for w in PAX_WORDS) else None)


def speed_kmh(tags):
    ms = str(tags.get('maxspeed', '') or '')
    try:
        v = float(ms.split()[0].replace('mph', ''))
    except (ValueError, IndexError):
        return None
    return v * 1.609 if 'mph' in ms else v


def route_profile(route, americas, has_platforms):
    trs = route['tracks']
    tr = max(trs, key=lambda t: t.s[-1])
    tags = dict(tr.tags)
    elec = None
    for t in trs:
        if t.elec:
            elec = t.elec if elec in (None, t.elec) else elec
    hs = any(t.tags.get('highspeed') == 'yes' for t in trs) or max((speed_kmh(t.tags) or 0) for t in trs) >= 199
    fh, ph = _hint(tags)
    gauge = float(np.median([t.gauge for t in trs]))
    return dict(kind=tr.kind, tram=bool(tr.tram), usage=tags.get('usage', ''), elec=elec, hs=hs, freight_hint=fh, pax_hint=ph,
                traffic=tags.get('railway:traffic_mode', ''), platforms=has_platforms, americas=americas, gauge=gauge,
                vmax_tag=max((speed_kmh(t.tags) or 0) for t in trs) / 3.6 or None)


def family_weights(pr):
    if pr['kind'] == 'tram' or pr['tram']:
        return {'tram': 1.}
    if pr['kind'] == 'light_rail':
        return {'lrv': 1.}
    if pr['kind'] == 'subway':
        return {'metro': 1.}
    if pr['usage'] in ('industrial', 'freight') or pr['traffic'] == 'freight' or (pr['freight_hint'] and not pr['pax_hint'] and not pr['platforms']):
        return {'freight': 1.}
    if pr['traffic'] == 'passenger':
        return {'commuter': .6, 'intercity': .4} if not pr['hs'] else {'hs': .45, 'intercity': .3, 'commuter': .25}
    if pr['hs']:
        w = {'hs': .4, 'intercity': .3}
        w['commuter'] = .3 if (pr['platforms'] or pr['pax_hint']) else 0.
        if not pr['elec']:
            w['freight'] = .2
        return w
    if pr['platforms'] or pr['pax_hint']:
        w = {'commuter': .7, 'intercity': .3} if pr['usage'] != 'branch' else {'commuter': .92, 'intercity': .08}
        if pr['usage'] in ('main', '') and not pr['elec']:
            w['freight'] = .25
        elif pr['usage'] == 'main':
            w['freight'] = .1 if pr['americas'] else .15
        return w
    if pr['americas']:
        return {'freight': .8, 'intercity': .2} if not pr['elec'] else {'freight': .3, 'intercity': .4, 'commuter': .3}
    return {'freight': .5, 'intercity': .25, 'commuter': .25}


def _pick(rng, w):
    keys = [k for k, v in w.items() if v > 0]; p = np.array([w[k] for k in keys], float); p /= p.sum()
    return keys[int(rng.choice(len(keys), p=p))]


def _liv(rng, key):
    pal = LIVERY[key]; return pal[int(rng.integers(0, len(pal)))]


def consist(pr, rng):
    """Consist for one train: dict(kind, cars=[dict(part, flipped, livery, role)], vmax, acc, dec, stops)."""
    fam = _pick(rng, family_weights(pr))
    na = pr['americas']; elec = pr['elec']; cl = elec == 'contact_line'
    cars = []

    def add(part, liv, flipped=False, role='car'):
        cars.append(dict(part=part, flipped=flipped, livery=liv, role=role))

    if fam == 'tram':
        liv = _liv(rng, 'lrv'); n = int(rng.integers(3, 6))
        add('rs_tram_cab', liv)
        for k in range(n - 2):
            add('rs_tram_mid', liv)
        add('rs_tram_cab', liv, True)
        return dict(kind='tram', cars=cars, vmax=14., acc=1.2, dec=1.3, stops=True)
    if fam == 'lrv':
        liv = _liv(rng, 'lrv'); units = 1 if rng.random() < .55 else 2
        for u in range(units):
            add('rs_lrv_cab', liv); add('rs_lrv_mid', liv); add('rs_lrv_cab', liv, True)
        return dict(kind='lrv', cars=cars, vmax=22., acc=1.2, dec=1.2, stops=True)
    if fam == 'metro':
        liv = _liv(rng, 'metro'); n = int(rng.choice([4, 6, 6, 8]))
        add('rs_metro_cab', liv)
        for k in range(n - 2):
            add('rs_metro_mid', liv, bool(k % 2))
        add('rs_metro_cab', liv, True)
        return dict(kind='metro', cars=cars, vmax=25., acc=1.1, dec=1.1, stops=True)
    if fam == 'freight':
        return freight_consist(pr, rng)
    if fam == 'hs':
        liv = _liv(rng, 'hs'); n = int(rng.integers(6, 11))
        add('rs_hs_end', liv)
        for k in range(n - 2):
            add('rs_hs_mid', liv)
        add('rs_hs_end', liv, True)
        return dict(kind='hs', cars=cars, vmax=min(83., pr['vmax_tag'] or 70.), acc=.55, dec=.6, stops=rng.random() < .25)
    if fam == 'intercity':
        if na:
            loco = 'rs_loco_electric' if cl else 'rs_loco_pax_na'
            liv = _liv(rng, 'intercity_na'); lliv = liv if rng.random() < .6 else _liv(rng, 'loco_pax_na')
            add(loco, lliv, role='loco')
            if not cl and rng.random() < .4:
                add(loco, lliv, True, role='loco')
            for k in range(int(rng.integers(5, 10))):
                add('rs_coach_na', liv, bool(rng.random() < .5))
            return dict(kind='intercity', cars=cars, vmax=min(56., pr['vmax_tag'] or 50.), acc=.45, dec=.6, stops=rng.random() < .5)
        if cl and rng.random() < .35:
            liv = _liv(rng, 'intercity'); n = int(rng.integers(5, 9))
            add('rs_emu_cab_eu', liv)
            for k in range(n - 2):
                add('rs_emu_mid_eu', liv)
            add('rs_emu_cab_eu', liv, True)
            return dict(kind='intercity', cars=cars, vmax=min(55., pr['vmax_tag'] or 50.), acc=.7, dec=.8, stops=rng.random() < .5)
        liv = _liv(rng, 'intercity'); lliv = liv if rng.random() < .5 else _liv(rng, 'loco_eu')
        push = rng.random() < .5
        add('rs_loco_electric' if cl else 'rs_loco_diesel_eu', lliv, role='loco')
        for k in range(int(rng.integers(5, 10))):
            add('rs_coach_ic', liv, bool(rng.random() < .5))
        if push:
            add('rs_coach_ic_cab', liv, True)
        return dict(kind='intercity', cars=cars, vmax=min(55., pr['vmax_tag'] or 45.), acc=.5, dec=.65, stops=rng.random() < .5)
    # commuter
    if na:
        if cl and rng.random() < .6:
            liv = _liv(rng, 'commuter_na'); n = 2 * int(rng.integers(3, 6))
            for k in range(n):                       # married pairs: a cab at each outer end of every pair
                add('rs_emu_cab_na', liv, flipped=(k % 2 == 1))
            return dict(kind='emu', cars=cars, vmax=min(44., pr['vmax_tag'] or 40.), acc=1.0, dec=.9, stops=True)
        liv = _liv(rng, 'commuter_na'); lliv = _liv(rng, 'loco_pax_na') if rng.random() < .5 else (liv[0], liv[1], liv[2], 6)
        n = int(rng.integers(4, 9)); loco = 'rs_loco_electric' if cl else 'rs_loco_pax_na'
        cab_first = rng.random() < .5
        if cab_first:
            add('rs_bilevel_cab', liv)
            for k in range(n - 1):
                add('rs_bilevel', liv, bool(rng.random() < .5))
            add(loco, lliv, True, role='loco')
        else:
            add(loco, lliv, role='loco')
            for k in range(n - 1):
                add('rs_bilevel', liv, bool(rng.random() < .5))
            add('rs_bilevel_cab', liv, True)
        return dict(kind='push_pull', cars=cars, vmax=min(40., pr['vmax_tag'] or 36.), acc=.55, dec=.7, stops=True)
    liv = _liv(rng, 'commuter_eu')
    if cl or elec == 'rail':
        units = 1 if rng.random() < .6 else 2
        for u in range(units):
            n = int(rng.integers(3, 6))
            add('rs_emu_cab_eu', liv)
            for k in range(n - 2):
                add('rs_emu_mid_eu', liv, bool(k % 2))
            add('rs_emu_cab_eu', liv, True)
        return dict(kind='emu', cars=cars, vmax=min(44., pr['vmax_tag'] or 40.), acc=1.0, dec=.9, stops=True)
    n = int(rng.integers(2, 4))
    add('rs_dmu_cab', liv)
    for k in range(n - 2):
        add('rs_dmu_mid', liv)
    add('rs_dmu_cab', liv, True)
    return dict(kind='dmu', cars=cars, vmax=min(38., pr['vmax_tag'] or 33.), acc=.8, dec=.8, stops=True)


def freight_consist(pr, rng):
    na = pr['americas']; cl = pr['elec'] == 'contact_line'
    cars = []

    def add(part, liv, flipped=False, role='car'):
        cars.append(dict(part=part, flipped=flipped, livery=liv, role=role))

    if na:
        lliv = _liv(rng, 'loco_na'); nl = int(rng.choice([1, 2, 2, 3, 3, 4]))
        for k in range(nl):
            add('rs_loco_hood_na', lliv if rng.random() < .7 else _liv(rng, 'loco_na'), flipped=bool(k > 0 and rng.random() < .35), role='loco')
        kind = rng.choice(['manifest', 'manifest', 'unit_coal', 'unit_grain', 'unit_tank', 'intermodal', 'intermodal', 'autos'])
        n = int(rng.integers(35, 95))
        if kind == 'manifest':
            pool = (['rs_boxcar'] * 4 + ['rs_tank'] * 3 + ['rs_hopper'] * 3 + ['rs_gondola'] * 2 + ['rs_flat_bulkhead', 'rs_reefer', 'rs_autorack', 'rs_coal'])
        elif kind == 'unit_coal':
            pool = ['rs_coal']
        elif kind == 'unit_grain':
            pool = ['rs_hopper']
        elif kind == 'unit_tank':
            pool = ['rs_tank']
        elif kind == 'autos':
            pool = ['rs_autorack'] * 4 + ['rs_boxcar']; n = int(rng.integers(20, 45))
        else:
            pool = ['rs_well'] * 5 + ['rs_flat']; n = int(rng.integers(25, 60))
        fleet = {}
        for k in range(n):
            part = pool[int(rng.integers(0, len(pool)))]
            key = {'rs_boxcar': 'boxcar', 'rs_reefer': 'reefer', 'rs_hopper': 'hopper', 'rs_coal': 'coal', 'rs_gondola': 'gondola', 'rs_tank': 'tank',
                   'rs_flat': 'flat', 'rs_flat_bulkhead': 'flat', 'rs_well': 'flat', 'rs_autorack': 'autorack'}[part]
            if kind.startswith('unit') and key in fleet and rng.random() < .8:
                c = fleet[key]
            else:
                c = _liv(rng, key); fleet[key] = c
            add(part, (c, c, c, 0), bool(rng.random() < .5))
        if nl >= 3 and rng.random() < .3:      # distributed power at the rear
            add('rs_loco_hood_na', lliv, True, role='loco')
        return dict(kind='freight', cars=cars, vmax=min(27., pr['vmax_tag'] or 25.), acc=.12, dec=.3, stops=False)
    lliv = _liv(rng, 'loco_eu')
    add('rs_loco_electric' if cl else 'rs_loco_diesel_eu', lliv, role='loco')
    if rng.random() < .2:
        add('rs_loco_electric' if cl else 'rs_loco_diesel_eu', lliv, role='loco')
    kind = rng.choice(['mixed', 'mixed', 'tank', 'container', 'container', 'hopper'])
    pool = {'mixed': ['rs_boxcar', 'rs_tank_eu', 'rs_hopper', 'rs_gondola', 'rs_flat'], 'tank': ['rs_tank_eu'], 'container': ['rs_flat'],
            'hopper': ['rs_hopper', 'rs_coal']}[kind]
    n = int(rng.integers(16, 34)); fleet = {}
    for k in range(n):
        part = pool[int(rng.integers(0, len(pool)))]
        key = {'rs_boxcar': 'boxcar', 'rs_tank_eu': 'tank', 'rs_hopper': 'hopper', 'rs_gondola': 'gondola', 'rs_flat': 'flat', 'rs_coal': 'coal'}[part]
        c = fleet.get(key) if (kind != 'mixed' and key in fleet) else _liv(rng, key)
        fleet[key] = c
        add(part, (c, c, c, 0), bool(rng.random() < .5))
    return dict(kind='freight', cars=cars, vmax=min(28., pr['vmax_tag'] or 25.), acc=.15, dec=.35, stops=False)


def realise(c, pr, rng):
    """Car records for the simulation / TIF1 v3: part, pitch length, bogie half spacing, flags, body custom data, attachments."""
    out = []; n = len(c['cars'])
    elec = pr['elec']; na = pr['americas']; gauge = pr['gauge'] or GAUGE_STD
    fam_grime = {'freight': (.2, .95), 'tram': (.1, .4), 'lrv': (.1, .4), 'metro': (.2, .55), 'hs': (.05, .3)}.get(c['kind'], (.15, .55))
    for i, car in enumerate(c['cars']):
        name = car['part']; mt = meta(name)
        lead, tail = i == 0, i == n - 1
        # lamps: the leading end of the train shows head lamps, the trailing end tail lamps (cab cars / locos only)
        head = tl = 0.
        if name in CABS:
            facing_front = not car['flipped']
            if lead and facing_front:
                head = HEAD_NITS
            if tail and (car['flipped'] or name in TWO_CABS):
                tl = TAIL_NITS
            if lead and car['flipped'] and name in TWO_CABS:
                head = HEAD_NITS
        g = float(rng.uniform(*fam_grime))
        if car['role'] == 'loco' and c['kind'] == 'freight':
            g = float(rng.uniform(.35, .8))
        cd = body_cd(name, car['livery'], rng, g, head, tl) if name in PASSENGER else plain_cd(car['livery'][0], rng, g, hl=mt['hl'])
        gear_cd = plain_cd((.05, .045, .04), rng, min(1., g + .3))
        load = containers_for(name, rng, na) if name in ('rs_well', 'rs_flat', 'rs_flat_bulkhead', 'rs_coal', 'rs_gondola') else None
        att = attachments(name, rng, elec, na, gauge, last=(tail and c['kind'] == 'freight'), cd_gear=gear_cd, load=load, flipped=car['flipped'])
        for a in att:
            if a['cd'] is None:
                a['cd'] = plain_cd((.3, .3, .31), rng, g)
            elif a['cd'] == 'eot':
                a['cd'] = plain_cd((.7, .5, .02), rng, .3, emis=TAIL_NITS)
            elif isinstance(a['cd'], tuple) and a['cd'][0] == 'rgb':
                a['cd'] = plain_cd(a['cd'][1], rng, float(rng.uniform(.2, .8)))
        out.append(dict(part=name, pitch=float(mt['pitch']), bogie_half=float(mt['bogie_half']), flipped=bool(car['flipped']), cd=cd, att=att,
                        rgb=tuple(cd[:3])))
    return out
