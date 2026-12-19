"""MIT. Buildings v4 (pure functions): regional storey inference, dome/onion/spire roof meshes, old-fabric facades.

Everything is generic and data-driven (owner's rule: nothing location-specific). Inputs are OSM tags, the scene's own
mapped heights/levels (core + context ring), the architectural region (tools/building_library_v2.region_for_scene:
Natural Earth country + elevation), footprint size/shape, shared walls and local building coverage. Decisions are
deterministic per building id (sha256 channels). These are plausible priors, never surveyed values.

    StoreyModel(scene, region, context_records).infer(building, coverage, count, touching) -> dict | None
    dome_roof(ring, eaves_m, kind, rise_m) -> (vertices, triangles)    curved roof mesh for roof_detail
    old_fabric(building, region, urban_core) -> bool                   facades that get irregular old-town layouts
    relayout(building, region, ...) -> stats                           irregular windows, shutters, balconies, arches
"""
from __future__ import annotations

import colorsys
import hashlib
import math
import re

VERSION = 'buildings_v4'


def unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def pick(identity, channel, weights):
    total = sum(weights.values()) or 1.0
    x = unit(identity, channel) * total
    for k, w in weights.items():
        x -= w
        if x < 0:
            return k
    return list(weights)[-1]


def num(v):
    m = re.fullmatch(r'\s*(-?\d+(?:\.\d+)?)\s*(m)?\s*', str(v)) if v is not None else None
    return float(m[1]) if m else None


def low(tags, key):
    return str((tags or {}).get(key, '')).strip().lower()


# ------------------------------------------------------------------------------------------------ storeys / heights
# Per region: typical storey counts (low, mode, high) of ordinary untagged / residential / mixed buildings in three
# settings (rural-suburban, urban, dense core = building coverage within 100 m), typical storey height (m) and the extra
# height of a commercial / historic ground floor. Regional priors (like the roof-angle table of regional buildings v1),
# not per-place constants. Dense historic cores in Europe and MENA are 3-6 storeys; North-American and Australian
# suburbs 1-2; East-Asian cores are mid-rise.
STOREYS = {
    'mediterranean_europe': dict(rural=(1, 2, 3), urban=(2, 3, 5), core=(3, 4, 6), storey=3.25, ground=0.6),
    'western_europe': dict(rural=(1, 2, 3), urban=(2, 3, 5), core=(3, 4, 6), storey=3.05, ground=0.5),
    'nordic_arctic': dict(rural=(1, 2, 2), urban=(2, 2, 4), core=(2, 4, 6), storey=2.95, ground=0.4),
    'north_america_suburban': dict(rural=(1, 1, 2), urban=(1, 2, 3), core=(2, 3, 5), storey=3.1, ground=0.6),
    'north_america_downtown': dict(rural=(1, 2, 2), urban=(1, 2, 4), core=(2, 4, 8), storey=3.4, ground=0.8),
    'latin_america': dict(rural=(1, 1, 2), urban=(1, 2, 3), core=(2, 3, 5), storey=3.0, ground=0.5),
    'middle_east_north_africa': dict(rural=(1, 2, 2), urban=(2, 3, 4), core=(2, 4, 6), storey=3.1, ground=0.4),
    'middle_east_gulf': dict(rural=(1, 1, 2), urban=(1, 2, 4), core=(2, 4, 8), storey=3.3, ground=0.6),
    'sub_saharan_africa': dict(rural=(1, 1, 1), urban=(1, 1, 3), core=(1, 3, 5), storey=3.0, ground=0.4),
    'south_asia': dict(rural=(1, 2, 2), urban=(2, 3, 4), core=(2, 4, 6), storey=3.0, ground=0.4),
    'southeast_asia': dict(rural=(1, 1, 2), urban=(1, 2, 4), core=(2, 4, 6), storey=3.1, ground=0.6),
    'himalaya_high_asia': dict(rural=(1, 2, 3), urban=(2, 3, 4), core=(2, 3, 5), storey=2.8, ground=0.3),
    'east_asia': dict(rural=(1, 2, 3), urban=(2, 4, 7), core=(3, 6, 12), storey=3.0, ground=0.6),
    'japan': dict(rural=(1, 2, 2), urban=(2, 2, 4), core=(2, 4, 8), storey=3.0, ground=0.5),
    'australia_oceania': dict(rural=(1, 1, 2), urban=(1, 1, 3), core=(2, 3, 6), storey=3.0, ground=0.5),
    'global': dict(rural=(1, 1, 2), urban=(1, 2, 4), core=(2, 3, 5), storey=3.0, ground=0.5),
}
CANOPY = {'roof', 'carport', 'parking', 'grandstand', 'canopy', 'fuel_station', 'bridge', 'ruins', 'construction', 'steps'}
SHEDS = {'shed', 'garage', 'garages', 'carport', 'hut', 'cabin', 'kiosk', 'toilets', 'service', 'transformer_tower',
         'greenhouse', 'allotment_house', 'boathouse', 'sty', 'cowshed', 'stable', 'barn', 'farm_auxiliary'}
INDUSTRIAL = {'industrial', 'warehouse', 'factory', 'manufacture', 'hangar', 'depot', 'storage_tank'}
RESIDENTIAL = {'house', 'detached', 'semidetached_house', 'terrace', 'residential', 'apartments', 'bungalow', 'villa',
               'dormitory', 'farm', 'yes', ''}
URBAN_LO, URBAN_HI = 0.12, 0.33   # building coverage within 100 m: rural -> urban -> core
LEVEL_M = 3.1


def mapped_storeys(tags, height_m=None):
    """Storey count from mapped building:levels (+ roof:levels ignored) or a mapped height; None when unmapped."""
    lv = num((tags or {}).get('building:levels'))
    if lv is not None and 1 <= lv <= 150:
        return float(lv)
    h = num((tags or {}).get('height')) if height_m is None else height_m
    if h is not None and 2 <= h <= 600:
        return max(1.0, h / LEVEL_M)
    return None


def _ordinary(tags):
    """Mapped buildings that are representative of the ordinary stock (no landmarks, sheds, industry, canopies)."""
    b = low(tags, 'building')
    if b in CANOPY | SHEDS | INDUSTRIAL or 'man_made' in (tags or {}) or 'building:part' in (tags or {}):
        return False
    if b in ('church', 'cathedral', 'chapel', 'basilica', 'mosque', 'temple', 'tower', 'castle', 'stadium', 'hospital'):
        return False
    return True


class StoreyModel:
    """Neighbour evidence: mapped storeys of ordinary buildings in the scene core and the context ring."""

    def __init__(self, region, records):
        import numpy as np
        import shapely
        self.region = region if region in STOREYS else 'global'
        self.table = STOREYS[self.region]
        self.records = [r for r in records if r['storeys'] is not None]
        xy = np.array([r['xy'] for r in self.records], float).reshape(-1, 2)
        self.xy = xy
        self.storeys = np.array([r['storeys'] for r in self.records], float)
        self.tree = shapely.STRtree(shapely.points(xy)) if len(xy) else None
        self.scene_median = float(np.median(self.storeys)) if len(self.storeys) else None

    def neighbours(self, xy, radius=350.0, exclude_self=False):
        import numpy as np
        import shapely
        from shapely.geometry import Point
        if self.tree is None:
            return np.zeros(0), np.zeros(0)
        idx = self.tree.query(Point(xy).buffer(radius))
        if not len(idx):
            return np.zeros(0), np.zeros(0)
        d = np.hypot(*(self.xy[idx] - np.asarray(xy)).T)
        keep = (d <= radius) & ((d > 0.01) if exclude_self else True)   # exclude_self: leave-one-out checks
        return self.storeys[idx][keep], d[keep]

    def setting(self, coverage):
        """0 = rural/suburban, 1 = urban, 2 = dense core (continuous)."""
        if coverage <= URBAN_LO:
            return 0.0
        if coverage <= URBAN_HI:
            return (coverage - URBAN_LO) / (URBAN_HI - URBAN_LO)
        return min(2.0, 1.0 + (coverage - URBAN_HI) / 0.2)

    def prior(self, s):
        """(lo, mode, hi) interpolated between the regional settings."""
        keys = ('rural', 'urban', 'core')
        i = min(1, int(s)); f = s - i
        a, b = self.table[keys[i]], self.table[keys[i + 1]]
        return tuple(a[k] + (b[k] - a[k]) * f for k in range(3))

    def infer(self, building, coverage, count, touching, exclude_self=False):
        """Storeys + storey height for an unmapped building; None when the building keeps its current height."""
        import numpy as np
        from shapely.geometry import Polygon
        tags = building.get('tags') or {}
        bid = building['id']
        b = low(tags, 'building')
        poly = Polygon([p[:2] for p in building['footprint']]).buffer(0)
        area = poly.area
        if b in CANOPY:
            return None
        ev = dict(coverage_100m=round(coverage, 3), buildings_100m=count, footprint_m2=round(area, 1), touching=touching)
        base = self.table['storey']
        if b in SHEDS or (area < 25 and touching == 0 and coverage < URBAN_HI):
            return dict(storeys=1, storey_m=round(2.6 + 0.6 * unit(bid, 'shed_h'), 2), ground_extra_m=0.0, source='shed', evidence=ev)
        if b in INDUSTRIAL or (area > 2500 and b in ('yes', '') and coverage < URBAN_HI):
            h = 5.5 + 3.5 * unit(bid, 'hall_h')
            return dict(storeys=1, storey_m=round(h, 2), ground_extra_m=0.0, source='industrial_hall', evidence=ev)
        s = self.setting(coverage)
        lo, mode, hi = self.prior(s)
        src = ['regional_prior']
        # shared walls: attached row / block fabric reads one storey taller than detached stock in the same setting
        if touching >= 2 and s >= 0.5:
            mode += 0.3; src.append('attached')
        # footprint: small detached footprints are houses; large footprints in urban settings are blocks
        if area < 70 and touching == 0:
            mode -= 0.6
        elif area > 600 and s >= 0.8:
            mode += 0.3 + 0.4 * min(1.0, (area - 600) / 1500); src.append('large_block')
        if b in ('house', 'detached', 'bungalow', 'semidetached_house', 'villa', 'farm'):
            mode = min(mode, 2.0); hi = min(hi, 3.0)
        elif b in ('apartments', 'dormitory', 'residential') and b != 'residential':
            mode = max(mode, 3.0); lo = max(lo, 2.0)
        # local mapped evidence (Bayesian-style shrinkage toward the neighbours' median storeys)
        st, d = self.neighbours(poly.centroid.coords[0], 300.0, exclude_self)
        if len(st):
            w = np.exp(-d / 90.0)
            order = np.argsort(st); cw = np.cumsum(w[order])
            local = float(st[order][np.searchsorted(cw, 0.5 * cw[-1])])   # weighted median (robust to a few tall palazzi)
            n_eff = float(np.sum(w))
            weight = n_eff / (n_eff + 6.0)
            mode = (1 - weight) * mode + weight * local
            hi = max(hi, min(local + 1.5, hi + 2)); lo = min(lo, max(1, local - 1.5))
            src.append(f'neighbours_{len(st)}')
            ev['neighbour_storeys'] = round(local, 2); ev['neighbour_weight'] = round(weight, 3)
        elif self.scene_median is not None and len(self.storeys) >= 15:
            weight = len(self.storeys) / (len(self.storeys) + 60.0)
            mode = (1 - weight) * mode + weight * self.scene_median; src.append('scene_levels')
        # deterministic spread around the mode (triangular), then clip to the regional bounds
        u, v = unit(bid, 'storeys_a'), unit(bid, 'storeys_b')
        jitter = (u + v - 1.0) * 1.1
        storeys = int(round(min(hi, max(lo, mode + jitter))))
        storeys = max(1, storeys)
        storey_m = base * (0.94 + 0.12 * unit(bid, 'storey_h'))
        ground = self.table['ground'] * (s / 2.0) if storeys >= 2 else 0.0
        ev.update(prior=[round(lo, 2), round(mode, 2), round(hi, 2)], setting=round(s, 2))
        return dict(storeys=storeys, storey_m=round(storey_m, 3), ground_extra_m=round(ground, 3), source='+'.join(src), evidence=ev)


# ------------------------------------------------------------------------------------------------ curved roofs
def dome_profile(kind, t):
    """Radius fraction r(t) and height fraction z(t) for t in [0, 1] (0 = eaves ring, 1 = apex)."""
    if kind == 'onion':  # neck slightly inside the drum, bulb ~15 % over it at a quarter height, concave tip
        if t <= 0.55:
            return 0.86 + 0.29 * math.sin(math.pi * t / 0.55), t
        return 0.86 * ((1 - t) / 0.45) ** 1.8, t
    if kind == 'spire':
        return 1.0 - t, t
    a = t * math.pi / 2  # masonry dome: slightly raised over a hemisphere
    return math.cos(a) ** 0.85, math.sin(a)


def dome_roof(ring, eaves_m, kind='dome', rise_m=None, rings=10, segments=40):
    """Curved roof over a convex-ish wall ring: rings of the ring polygon shrunk toward its centroid along a profile.

    Returns (vertices [[x,y,z]], triangles [i...]) in the roof_detail convention (z above the building base). The eaves
    loop reuses the wall-ring vertices so the roof closes on the walls exactly; inner loops are resampled radially."""
    from shapely.geometry import Polygon
    pts = [(float(p[0]), float(p[1])) for p in ring]
    poly = Polygon(pts)
    cx, cy = poly.centroid.x, poly.centroid.y
    # radial resampling of the outline (keeps the shape of square/octagonal drums)
    seg = max(segments, len(pts))
    outline = []
    for k in range(seg):
        ang = 2 * math.pi * k / seg
        dx, dy = math.cos(ang), math.sin(ang)
        best = None
        for i in range(len(pts)):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            s = ((x0 - cx) * ey - (y0 - cy) * ex) / den
            u = ((x0 - cx) * dy - (y0 - cy) * dx) / den
            if s > 0 and -1e-9 <= u <= 1 + 1e-9 and (best is None or s < best):
                best = s
        if best is None:
            return None
        outline.append((cx + dx * best, cy + dy * best))
    rmean = sum(math.hypot(x - cx, y - cy) for x, y in outline) / len(outline)
    rise = rise_m if rise_m else (rmean * (1.0 if kind == 'dome' else 1.9 if kind == 'onion' else 3.2))
    verts, tris = [], []
    loops = []
    for j in range(rings):
        t = j / rings
        r, z = dome_profile(kind, t)
        loop = []
        for x, y in outline:
            verts.append([round(cx + (x - cx) * r, 4), round(cy + (y - cy) * r, 4), round(eaves_m + rise * z, 4)])
            loop.append(len(verts) - 1)
        loops.append(loop)
    verts.append([round(cx, 4), round(cy, 4), round(eaves_m + rise * dome_profile(kind, 1.0)[1], 4)])
    apex = len(verts) - 1
    ccw = poly.exterior.is_ccw
    for j in range(rings - 1):
        a, b = loops[j], loops[j + 1]
        for k in range(seg):
            k2 = (k + 1) % seg
            if ccw:
                tris += [a[k], a[k2], b[k2], a[k], b[k2], b[k]]
            else:
                tris += [a[k], b[k2], a[k2], a[k], b[k], b[k2]]
    last = loops[-1]
    for k in range(seg):
        k2 = (k + 1) % seg
        tris += [last[k], last[k2], apex] if ccw else [last[k], apex, last[k2]]
    # outward winding (right-handed ENU normal away from the dome axis; roofs in scenes are CCW seen from above)
    for i in range(0, len(tris), 3):
        a, b, c = (verts[tris[i + k]] for k in range(3))
        n = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
             (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
             (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        o = ((a[0] + b[0] + c[0]) / 3 - cx, (a[1] + b[1] + c[1]) / 3 - cy, 0.05 * rmean)
        if n[0] * o[0] + n[1] * o[1] + n[2] * o[2] < 0:
            tris[i + 1], tris[i + 2] = tris[i + 2], tris[i + 1]
    # close the eaves: the wall ring (true footprint corners) to the resampled outline (flat collar at eaves height)
    from shapely.geometry import Point
    collar = Polygon(pts).difference(Polygon(outline).buffer(0))
    if collar.area > 0.05:
        from shapely.ops import triangulate
        for tri in triangulate(collar):
            if not collar.buffer(1e-6).contains(tri.centroid):
                continue
            c = list(tri.exterior.coords)[:3]
            idx = []
            for x, y in c:
                verts.append([round(x, 4), round(y, 4), round(eaves_m, 4)]); idx.append(len(verts) - 1)
            area2 = (c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1])
            tris += idx if (area2 > 0) == ccw else [idx[0], idx[2], idx[1]]
    return verts, tris, round(rise, 3)


# ------------------------------------------------------------------------------------------------ old-fabric facades
# Regional facade conventions for pre-modern / old-town stock (probabilities per building; window sizes in metres).
# shutter: share of buildings with exterior shutters; balcony: share with balconies; arch: share with arched ground-floor
# openings; irregular: share whose windows drift between floors (accreted, rebuilt facades).
FACADE_STYLES = {
    'mediterranean_europe': dict(shutter=.78, balcony=.38, arch=.5, irregular=.45, bay=(3.0, 3.9), win=(0.92, 1.18), sill=(0.85, 1.0)),
    'western_europe': dict(shutter=.4, balcony=.3, arch=.2, irregular=.3, bay=(2.7, 3.5), win=(1.0, 1.3), sill=(0.8, 0.95)),
    'nordic_arctic': dict(shutter=.03, balcony=.15, arch=.06, irregular=.25, bay=(2.5, 3.2), win=(1.0, 1.3), sill=(0.8, 0.95)),
    'latin_america': dict(shutter=.3, balcony=.45, arch=.45, irregular=.5, bay=(3.0, 4.2), win=(1.0, 1.3), sill=(0.6, 0.9)),
    'middle_east_north_africa': dict(shutter=.25, balcony=.3, arch=.5, irregular=.55, bay=(2.8, 3.8), win=(0.8, 1.1), sill=(0.9, 1.2)),
    'middle_east_gulf': dict(shutter=.1, balcony=.25, arch=.45, irregular=.4, bay=(3.0, 4.0), win=(0.9, 1.2), sill=(0.9, 1.2)),
    'south_asia': dict(shutter=.2, balcony=.5, arch=.3, irregular=.6, bay=(2.6, 3.4), win=(0.9, 1.2), sill=(0.6, 0.9)),
    'himalaya_high_asia': dict(shutter=.1, balcony=.3, arch=.08, irregular=.5, bay=(2.4, 3.2), win=(0.8, 1.1), sill=(0.7, 0.9)),
    'southeast_asia': dict(shutter=.25, balcony=.4, arch=.15, irregular=.5, bay=(2.8, 3.8), win=(1.0, 1.3), sill=(0.6, 0.9)),
    'global': dict(shutter=.1, balcony=.25, arch=.1, irregular=.35, bay=(2.8, 3.6), win=(1.0, 1.25), sill=(0.8, 0.95)),
}
# exterior shutter paints (linear RGB): Mediterranean greens/browns/grey-blues, northern whites/greys, ...
SHUTTERS = {
    'mediterranean_europe': {(0.035, 0.075, 0.04): .32, (0.09, 0.05, 0.025): .22, (0.07, 0.1, 0.11): .14, (0.11, 0.12, 0.06): .12,
                             (0.42, 0.4, 0.35): .1, (0.025, 0.03, 0.035): .1},
    'western_europe': {(0.5, 0.5, 0.47): .3, (0.1, 0.12, 0.13): .2, (0.05, 0.08, 0.06): .2, (0.12, 0.16, 0.2): .15, (0.09, 0.05, 0.03): .15},
    'latin_america': {(0.05, 0.1, 0.07): .25, (0.1, 0.05, 0.03): .35, (0.08, 0.13, 0.2): .2, (0.4, 0.38, 0.33): .2},
    'global': {(0.09, 0.05, 0.03): .4, (0.05, 0.08, 0.06): .3, (0.4, 0.4, 0.37): .3},
}
OLD_TYPOLOGIES = {'house', 'lowrise_residential', 'lowrise_commercial', 'midrise_residential', 'midrise_commercial', 'civic'}
# regions whose dense cores are historic fabric by default; elsewhere explicit evidence (historic/heritage/start_date) is needed
OLD_CORE_REGIONS = {'mediterranean_europe', 'western_europe', 'nordic_arctic', 'latin_america', 'middle_east_north_africa',
                    'south_asia', 'himalaya_high_asia'}
MASONRY = {'stucco', 'stone', 'brick', 'adobe', 'wood_siding', 'tile_cladding'}


def style_for(region):
    return FACADE_STYLES.get(region) or FACADE_STYLES['global']


def start_year(tags):
    m = re.match(r'\s*~?(\d{3,4})', str((tags or {}).get('start_date', '')))
    return int(m[1]) if m else None


def old_fabric(building, region):
    """(bool, evidence): pre-modern / old-town facade conventions apply (irregular punched windows, shutters...)."""
    f = building.get('facade_detail') or {}
    tags = building.get('tags') or {}
    typ = (f.get('typology_v1') or {}).get('typology')
    lm = (f.get('landmark_v1') or {}).get('kind')
    role = (f.get('material_v2') or {}).get('role')
    if f.get('system') == 'curtain_wall' or role in ('glass_curtain',):
        return False, None
    if role not in MASONRY and role not in ('concrete', 'metal_corrugated'):
        return False, None
    if not (typ in OLD_TYPOLOGIES or lm == 'historic'):
        return False, None
    year = start_year(tags)
    if year is not None:
        return (year < 1945), f'start_date={year}'
    if lm == 'historic' or any(k in tags for k in ('historic', 'heritage', 'listed_status')):
        return True, 'historic/heritage tags'
    rv = (building.get('roof_detail') or {}).get('regional_v1') or {}
    if rv.get('urban_core') and region in OLD_CORE_REGIONS:
        return True, 'dense core of a historic-fabric region'
    return False, None


def _frame(ring, i):
    a, b = ring[i], ring[(i + 1) % len(ring)]
    dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
    return a, (dx / L, dy / L), (dy / L, -dx / L), L


def _box(a, t, n, x, out, z, size, yaw, rgb, rough=0.7, metal=0.0, louvre=0.0, role='ornament'):
    """Bottom-centre anchored box module at along-wall x (m), outward offset out (m), height z above the base."""
    return dict(position_m=[round(a[0] + t[0] * x + n[0] * out, 3), round(a[1] + t[1] * x + n[1] * out, 3), round(z, 3)],
                yaw_degrees=round(yaw, 3), roll_degrees=0.0, scale=[round(s, 3) for s in size], rgb=[round(c, 4) for c in rgb],
                roughness=rough, metallic=metal, louvre=louvre, role=role)


def _clip_window(o, L, top, floor_top):
    o['x0'] = max(0.35, o['x0']); o['x1'] = min(L - 0.35, o['x1'])
    o['z1'] = min(o['z1'], floor_top - 0.28, top - 0.3)
    if o.get('arch_rise_m'):
        o['arch_rise_m'] = min(o['arch_rise_m'], (o['x1'] - o['x0']) / 2, max(0.0, o['z1'] - o['z0'] - 1.6))
        if o['arch_rise_m'] < 0.15:
            o.pop('arch_rise_m')
    return o if o['x1'] - o['x0'] >= 0.45 and o['z1'] - o['z0'] >= 0.6 else None


def relayout(building, region, street_faces):
    """Irregular old-fabric layout: per-axis windows that vary per floor, piano-nobile / attic sizes, French doors with
    balconies, shutters, stone sills, arched doors / shop openings on street faces. Returns (modules, stats)."""
    f = building['facade_detail']; bid = building['id']
    ring = building['roof_detail']['wall_ring']
    st = style_for(region)
    floors = int(f.get('floors') or 1); fh = float(f.get('floor_height_m') or 3.2)
    typ = (f.get('typology_v1') or {}).get('typology')
    # old masonry storeys are taller than modern ones (palazzi / civic ~4.4 m, ordinary old houses ~3.5 m): unless the
    # storey count is mapped (building:levels) or inferred by step 3c, re-derive it from the wall height
    lm = (f.get('landmark_v1') or {}).get('kind')
    if not str(f.get('floors_source', '')).startswith('osm_building_levels') and not building.get('height_inference_v4'):
        eaves = floors * fh
        target = 4.4 if (lm == 'historic' or typ == 'civic') else 3.5
        floors = max(1, int(round(eaves / target))); fh = eaves / floors
        f['floors'], f['floor_height_m'] = floors, fh
        g = (f.get('typology_v1') or {}).get('glazing')
        if g:
            g['reflective_min_z_m'] = round(0.85 * fh, 3)
    commercial = typ in ('lowrise_commercial', 'midrise_commercial', 'civic')
    bay = st['bay'][0] + (st['bay'][1] - st['bay'][0]) * unit(bid, 'bay')
    ww = st['win'][0] + (st['win'][1] - st['win'][0]) * unit(bid, 'win')
    sill = st['sill'][0] + (st['sill'][1] - st['sill'][0]) * unit(bid, 'sill')
    irregular = unit(bid, 'irregular') < st['irregular']
    shutters = unit(bid, 'shutters') < st['shutter'] and fh >= 2.6
    shutter_rgb = pick(bid, 'shutter_rgb', SHUTTERS.get(region) or SHUTTERS['global'])
    balcony = 'none'
    if unit(bid, 'balcony') < st['balcony'] and floors >= 2:
        balcony = pick(bid, 'balcony_mode', {'nobile_centre': .55, 'nobile_all': .3, 'centre_column': .15})
    arch = unit(bid, 'arch') < st['arch']
    attic = floors >= 4 and unit(bid, 'attic') < 0.5
    sill_rgb = [c * (0.9 + 0.2 * unit(bid, 'sill_rgb')) for c in (0.42, 0.4, 0.36)]
    masonry_sills = (f.get('material_v2') or {}).get('role') in ('stucco', 'stone', 'brick', 'adobe')
    iron = (0.025, 0.025, 0.027)
    mods = []; stats = dict(windows=0, shutters=0, balconies=0, arches=0, doors=0)
    entry = f.get('entry_edge')
    for i, e in enumerate(f['edges']):
        a, t, n, L = _frame(ring, i)
        yaw = math.degrees(math.atan2(t[1], t[0]))
        top = min(e['top_a_m'], e['top_b_m'])
        keep = [o for o in e['openings'] if o.get('storefront')]
        if L < 1.8 or top < 2.4:
            e['openings'] = keep; continue
        n_ax = max(1, int(round((L - 0.8) / bay)))
        sp = L / n_ax
        axes = []
        for j in range(n_ax):
            c = (j + 0.5) * sp + (unit(bid, f'ax{i}.{j}') - 0.5) * 0.22 * sp
            blind = n_ax >= 3 and unit(bid, f'blind{i}.{j}') < 0.07
            axes.append((c, blind))
        new = list(keep)
        street = i in street_faces or i == entry
        has_store = bool(keep)
        centre_axis = min(range(n_ax), key=lambda j: abs(axes[j][0] - L / 2))
        for k in range(floors):
            base = k * fh; ftop = base + fh
            if base + 1.2 > top:
                break
            row = []
            for j, (c0, blind) in enumerate(axes):
                if blind:
                    continue
                c = c0 + ((unit(bid, f'jit{i}.{j}.{k}') - 0.5) * 0.5 if irregular else 0.0)
                if k == 0:
                    if has_store:
                        continue
                    if street and j == centre_axis:          # main door (arched portal where the region builds them)
                        w = 1.15 + 0.4 * unit(bid, f'door{i}'); h = min(fh - 0.3, 2.45 + 0.6 * unit(bid, f'doorh{i}'))
                        o = dict(x0=c - w / 2, x1=c + w / 2, z0=0.0, z1=h, kind='door')
                        if arch:
                            o['arch_rise_m'] = round(w / 2, 3)
                        row.append(o); continue
                    if street and commercial and unit(bid, f'shop{i}.{j}') < 0.75:   # shop opening (thin glass + room)
                        w = min(sp - 0.6, 1.5 + 0.8 * unit(bid, f'shopw{i}.{j}')); h = min(fh - 0.35, 2.4 + 0.5 * unit(bid, 'shoph'))
                        o = dict(x0=c - w / 2, x1=c + w / 2, z0=0.12, z1=h, kind='window')
                        if arch:
                            o['arch_rise_m'] = round(w / 2, 3)
                        row.append(o); continue
                    if unit(bid, f'gw{i}.{j}') < (0.75 if street else 0.5):          # small ground-floor window
                        w = ww * 0.85; z0 = 1.1 + 0.2 * unit(bid, 'gsill'); h = min(1.25, fh - z0 - 0.4)
                        row.append(dict(x0=c - w / 2, x1=c + w / 2, z0=z0, z1=z0 + h, kind='window'))
                    continue
                if irregular and unit(bid, f'skip{i}.{j}.{k}') < 0.06:
                    continue
                w, h = ww, min(fh - 1.15, 1.6 + 0.15 * unit(bid, 'winh'))
                if k == 1 and floors >= 3:
                    w, h = ww * 1.06, min(fh - 0.95, 2.05 + 0.2 * unit(bid, 'nobile'))
                if attic and k == floors - 1:
                    w, h = ww * 0.85, min(fh - 1.3, 1.05)
                if irregular:
                    w *= 0.9 + 0.2 * unit(bid, f'w{i}.{j}.{k}')
                # piano nobile row, its centre axis only, or nobile row + a centre column of balconies on the upper floors
                door = (k == 1 and balcony in ('nobile_all', 'centre_column')) or (balcony == 'nobile_centre' and k == 1 and j == centre_axis) or (
                    balcony == 'centre_column' and j == centre_axis)
                if door and not (attic and k == floors - 1) and street:
                    o = dict(x0=c - w / 2, x1=c + w / 2, z0=base + 0.1, z1=base + min(fh - 0.3, 2.35), kind='window', balcony=True)
                else:
                    z0 = base + sill + (unit(bid, f'zs{i}.{j}.{k}') - 0.5) * 0.16 * irregular
                    o = dict(x0=c - w / 2, x1=c + w / 2, z0=z0, z1=z0 + h, kind='window')
                row.append(o)
            placed = []
            for o in sorted(row, key=lambda o: o['x0']):
                o = _clip_window(o, L, top, ftop)
                if o is None or (placed and o['x0'] < placed[-1]['x1'] + 0.35):
                    continue
                placed.append(o)
            new += placed
        # facade ornaments per opening (after overlap resolution), row by row
        rows = {}
        for o in new:
            if not o.get('storefront'):
                rows.setdefault(int((o['z0'] + 0.001) // fh), []).append(o)
        for k, row in rows.items():
            row.sort(key=lambda o: o['x0'])
            prev_right = 0.1
            for idx, o in enumerate(row):
                w = o['x1'] - o['x0']; c = (o['x0'] + o['x1']) / 2; h = o['z1'] - o['z0']
                nxt = row[idx + 1] if idx + 1 < len(row) else None
                if o['kind'] == 'door' or o['z0'] < 0.5:
                    stats['doors'] += o['kind'] == 'door'; stats['arches'] += bool(o.get('arch_rise_m'))
                    prev_right = o['x1']; continue
                stats['windows'] += 1
                if not o.get('balcony') and masonry_sills:
                    mods.append(_box(a, t, n, c, 0.05, o['z0'] - 0.07, (w + 0.18, 0.1, 0.07), yaw, sill_rgb, 0.85, role='sill'))
                if o.get('balcony'):
                    stats['balconies'] += 1
                    bw = w + 0.7 + 0.5 * unit(bid, 'balw'); depth = 0.55 + 0.35 * unit(bid, 'bald'); zb = o['z0'] - 0.1
                    lim = min(c - prev_right - 0.15, (nxt['x0'] - c - 0.15) if nxt else L - 0.15 - c, c - 0.15, L - 0.15 - c)
                    bw = max(w + 0.2, min(bw, 2 * lim))
                    mods.append(_box(a, t, n, c, depth / 2, zb - 0.06, (bw, depth, 0.16), yaw, sill_rgb, 0.8, role='balcony'))
                    rail_z = zb + 0.1
                    mods.append(_box(a, t, n, c, depth - 0.03, rail_z + 0.92, (bw, 0.04, 0.04), yaw, iron, 0.45, 0.6, role='rail'))
                    mods.append(_box(a, t, n, c, depth - 0.03, rail_z + 0.04, (bw, 0.03, 0.03), yaw, iron, 0.45, 0.6, role='rail'))
                    nb = max(2, int(bw / 0.13))
                    for q in range(nb + 1):
                        x = c - bw / 2 + 0.02 + (bw - 0.04) * q / nb
                        mods.append(_box(a, t, n, x, depth - 0.03, rail_z, (0.018, 0.018, 0.94), yaw, iron, 0.45, 0.6, role='baluster'))
                    ns = max(2, int(depth / 0.13))
                    for side in (-1, 1):
                        x = c + side * (bw / 2 - 0.02)
                        for q in range(1, ns):
                            mods.append(_box(a, t, n, x, depth * q / ns, rail_z, (0.018, 0.018, 0.94), yaw, iron, 0.45, 0.6, role='baluster'))
                        mods.append(_box(a, t, n, x, depth / 2, rail_z + 0.92, (0.04, depth, 0.04), yaw, iron, 0.45, 0.6, role='rail'))
                    prev_right = c + bw / 2; continue
                if shutters and k >= 1:
                    leaf = w / 2
                    nxt_left = (nxt['x0'] - (nxt['x1'] - nxt['x0']) / 2 - 0.1) if nxt else L - 0.12
                    fits = o['x0'] - leaf - 0.06 >= max(0.12, prev_right + 0.05) and o['x1'] + leaf + 0.06 <= min(L - 0.12, nxt_left)
                    if unit(bid, f'closed{i}.{k}.{idx}') < 0.16:
                        mods.append(_box(a, t, n, c, 0.05, o['z0'], (w + 0.04, 0.035, h + 0.02), yaw, shutter_rgb, 0.75, 0, 1.0, role='shutter'))
                        stats['shutters'] += 1
                    elif fits:
                        for x in (o['x0'] - leaf / 2 - 0.03, o['x1'] + leaf / 2 + 0.03):
                            mods.append(_box(a, t, n, x, 0.035, o['z0'], (leaf, 0.035, h), yaw, shutter_rgb, 0.75, 0, 1.0, role='shutter'))
                        stats['shutters'] += 1
                        prev_right = o['x1'] + leaf + 0.06; continue
                prev_right = o['x1']
        for o in new:
            o.pop('balcony', None)
            for k in ('x0', 'x1', 'z0', 'z1'):
                o[k] = round(o[k], 4)
        e['openings'] = sorted(new, key=lambda o: (o['z0'], o['x0']))
    return mods, stats


def arch_landmark(building):
    """Arched heads on tall landmark openings (belfry, nave windows, portals): semicircular masonry arches."""
    f = building['facade_detail']; n = 0
    for e in f['edges']:
        for o in e['openings']:
            w = o['x1'] - o['x0']; h = o['z1'] - o['z0']
            if o['kind'] in ('window', 'door') and h > w * 1.2 and h - w / 2 >= 0.8:
                o['arch_rise_m'] = round(w / 2, 3); n += 1
    return n


def plaster_mul(library, building, region, strength=0.85):
    """Regional painted-render colour for stucco/adobe walls: ColorMul that maps the scan's mean colour onto a regional
    palette colour (mapped building:colour wins). The scan keeps its detail; only the colour changes. None if not render."""
    import building_library_v2 as lib2
    f = building['facade_detail']; mv = f.get('material_v2') or {}
    role = mv.get('role')
    if role not in ('stucco', 'adobe'):
        return None
    asset = library['assets'].get(mv.get('asset')) or {}
    mean = asset.get('mean_linear_rgb')
    if not mean:
        return None
    tags = building.get('tags') or {}
    colour = str(tags.get('building:colour', ''))
    if re.fullmatch(r'#[0-9a-fA-F]{6}', colour):
        target, src = lib2.srgb_to_linear(colour), 'osm_building_colour'
    else:
        reg, pal = region, None
        while reg:
            pal = (library['tints'].get(reg) or {}).get(f'wall:{role}')
            if pal or reg == 'global':
                break
            reg = library['fallback']['region'].get(reg, 'global')
        if not pal:
            return None
        hexc = pal[int(unit(building['id'], 'plaster') * len(pal)) % len(pal)]
        r, g, b = (int(hexc[k:k + 2], 16) / 255 for k in (1, 3, 5))
        hh, ll, ss = colorsys.rgb_to_hls(r, g, b)    # per-building jitter: weathering / repaint variety
        hh = (hh + (unit(building['id'], 'pl_h') - 0.5) * 0.03) % 1.0
        ll = min(0.93, max(0.25, ll * (0.88 + 0.14 * unit(building['id'], 'pl_l'))))
        ss = min(1.0, ss * (0.75 + 0.45 * unit(building['id'], 'pl_s')))
        rgb = colorsys.hls_to_rgb(hh, ll, ss)
        target = lib2.srgb_to_linear('#%02x%02x%02x' % tuple(int(round(min(1, max(0, v)) * 255)) for v in rgb))
        src = f'regional_palette:{reg}'
    base = mv.get('mul') or [1.0, 1.0, 1.0]
    mul = [min(4.0, max(0.2, (1 - strength) * m0 + strength * tc / max(mc, 1e-3))) for m0, tc, mc in zip(base, target, mean)]
    return dict(mul=[round(m, 5) for m in mul], target_linear=[round(c, 4) for c in target], source=src)
