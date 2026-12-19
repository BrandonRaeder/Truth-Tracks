"""MIT. Street-level ground detail v1: regional kerb / paving / gutter / road-edge priors, OSM surface mapping, layer I/O.

Pure data + small helpers shared by tools/prepare_street_ground_v1.py (geometry), tools/author_street_ground_v1.py (UE
materials), the consumers that need the rendered sidewalk top (tools/scene_qa_v1.py, tools/prepare_street_furniture_v1.py,
tools/prepare_crowd_v1.py) and tests. Regional priors are documented per country / UN subregion (Natural Earth admin-0 via
tools/street_furniture_v1.region_style), never per place. OSM tags always win over priors.

Layer binary (data/street_ground_v1/*.bin, little endian): b'TSG1', uint32 vertex count, uint32 triangle count, then per
vertex x, y, z (ENU m, z = absolute rendered height), u, v (m), u1, v1 (float32), r, g, b, a (uint8; rgb = sqrt of the linear
albedo, a = opacity for masked edge layers), then uint32 triangle indices (counter-clockwise seen from the visible side).
"""
import hashlib
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'street_ground_v1'
OUT_DIR = ROOT / 'data' / 'street_ground_v1'
SIDEWALK_OFFSET_M = .18      # road_surfaces.sidewalk is drawn at baked z + 18 cm (TruthRoads.cpp) when this layer is absent
ASPHALT_OFFSET_M = .04       # road_surfaces.asphalt is drawn at baked z + 4 cm
MAGIC = b'TSG1'
VERTEX = struct.Struct('<7f4B')

# ------------------------------------------------------------------------------------------------- surface classes
# scan = Poly Haven / ambientCG CC0 set already imported by the surface library v3 (/Game/Materials/SurfacesV3/T_<scan>_*);
# pattern 0 = scan only, 1 = slabs (joints every ju along x ju across), 2 = stones in a row (joints every ju along only);
# albedo = linear prior used when the imagery cannot resolve the surface; lum = plausible imagery luminance range.
CLASSES = {
    'concrete_slab': dict(scan='concrete_floor_03', tile=2.5, pattern=1, ju=1.5, jv=1.5, jw=.012, var=.05, albedo=(.33, .32, .30), lum=(.16, .45), rough=1.0),
    'concrete_flag': dict(scan='concrete_floor_03', tile=2.5, pattern=1, ju=.9, jv=.6, jw=.008, var=.07, albedo=(.30, .30, .29), lum=(.14, .42), rough=1.0),
    'pavers': dict(scan='interlocking_concrete_pavers', tile=1.8, pattern=0, albedo=(.24, .23, .22), lum=(.10, .38), rough=1.0),
    'tiles': dict(scan='concrete_tiles_02', tile=1.825, pattern=0, albedo=(.30, .29, .27), lum=(.12, .42), rough=.95),
    'brick': dict(scan='herringbone_brick_02', tile=1.84, pattern=0, albedo=(.26, .15, .10), lum=(.08, .30), rough=1.0),
    'sett': dict(scan='cobblestone_pavement', tile=2.5, pattern=0, albedo=(.20, .19, .18), lum=(.07, .32), rough=1.0),
    'stone_slab': dict(scan='concrete_floor_01', tile=2.0, pattern=1, ju=1.0, jv=.5, jw=.006, var=.12, albedo=(.27, .25, .22), lum=(.12, .40), rough=.95),
    'asphalt_walk': dict(scan='clean_asphalt', tile=2.1, pattern=0, albedo=(.11, .11, .11), lum=(.05, .18), rough=1.0),
    'gravel': dict(scan='gravel_stones', tile=2.0, pattern=0, albedo=(.22, .21, .19), lum=(.09, .36), rough=1.0),
    'dirt': dict(scan='gravelly_sand', tile=2.48, pattern=0, albedo=(.22, .17, .12), lum=(.07, .36), rough=1.0),
    'concrete_road': dict(scan='concrete_floor_03', tile=2.5, pattern=1, ju=4.5, jv=3.6, jw=.010, var=.05, albedo=(.30, .29, .27), lum=(.14, .42), rough=1.0),
    'kerb_concrete': dict(scan='concrete_floor_03', tile=2.5, pattern=2, ju=3.0, jw=.006, var=.05, albedo=(.36, .35, .33), lum=(.15, .5), rough=.9),
    'kerb_block': dict(scan='concrete_floor_03', tile=2.5, pattern=2, ju=1.0, jw=.006, var=.06, albedo=(.36, .35, .33), lum=(.15, .5), rough=.9),
    'kerb_granite': dict(scan='concrete_floor_01', tile=2.0, pattern=2, ju=1.0, jw=.004, var=.08, albedo=(.25, .25, .245), lum=(.1, .45), rough=.85),
    'gutter_concrete': dict(scan='concrete_floor_03', tile=2.5, pattern=2, ju=3.0, jw=.008, var=.04, albedo=(.29, .285, .27), lum=(.12, .45), rough=1.0),
    'gutter_sett': dict(scan='cobblestone_pavement', tile=2.0, pattern=0, albedo=(.19, .18, .17), lum=(.07, .32), rough=1.0),
    'shoulder': dict(scan='gravel_stones', tile=2.0, pattern=0, albedo=(.20, .19, .17), lum=(.07, .36), rough=1.0, masked=True),
    'verge': dict(scan='gravelly_sand', tile=2.48, pattern=0, albedo=(.18, .16, .12), lum=(.05, .40), rough=1.0, masked=True),
}
# surface_classes_v3 ground class whose imagery calibration (tint gain) applies to each street class
GROUND_CLASS = {'concrete_slab': 'concrete', 'concrete_flag': 'concrete', 'concrete_road': 'concrete', 'kerb_concrete': 'concrete',
                'kerb_block': 'concrete', 'kerb_granite': 'paving', 'gutter_concrete': 'concrete', 'pavers': 'paving', 'tiles': 'paving',
                'brick': 'paving', 'sett': 'paving', 'stone_slab': 'paving', 'gutter_sett': 'paving', 'asphalt_walk': 'asphalt',
                'gravel': 'gravel', 'shoulder': 'gravel', 'dirt': 'soil', 'verge': 'soil'}
CARRIAGEWAY = ('concrete_road', 'pavers', 'sett', 'brick', 'gravel', 'dirt')
UNPAVED = ('gravel', 'dirt')
PAINT = {'black_white': ((.02, .02, .02), (.72, .72, .69)), 'black_yellow': ((.02, .02, .02), (.62, .45, .03)),
         'yellow': ((.62, .45, .03), (.62, .45, .03)), 'red_white': ((.35, .02, .02), (.72, .72, .69))}

# OSM surface=* (https://wiki.openstreetmap.org/wiki/Key:surface) -> carriageway class (None = keep asphalt)
ROAD_SURFACE = {
    'concrete': 'concrete_road', 'concrete:plates': 'concrete_road', 'concrete:lanes': 'concrete_road', 'cement': 'concrete_road',
    'paving_stones': 'pavers', 'paving_stones:lanes': 'pavers', 'interlock': 'pavers', 'grass_paver': 'pavers',
    'sett': 'sett', 'unhewn_cobblestone': 'sett', 'cobblestone': 'sett', 'cobblestone:flattened': 'sett', 'stone': 'sett',
    'bricks': 'brick', 'brick': 'brick', 'clay': 'brick',
    'gravel': 'gravel', 'fine_gravel': 'gravel', 'compacted': 'gravel', 'pebblestone': 'gravel', 'rock': 'gravel', 'chipseal': None,
    'unpaved': 'dirt', 'dirt': 'dirt', 'earth': 'dirt', 'ground': 'dirt', 'mud': 'dirt', 'sand': 'dirt', 'grass': 'dirt', 'soil': 'dirt',
}
OLD_FABRIC_SURFACES = ('sett', 'unhewn_cobblestone', 'cobblestone', 'cobblestone:flattened', 'stone', 'paving_stones', 'bricks')


def footway_class(surface, prof):
    """OSM footway / sidewalk surface -> sidewalk paving class (region decides the look of generic 'concrete' etc.)."""
    s = (surface or '').strip().lower()
    if not s:
        return None
    if s in ('asphalt', 'chipseal'):
        return 'asphalt_walk'
    if s in ('concrete', 'concrete:plates', 'cement'):
        return prof['sidewalk_concrete']
    if s in ('paving_stones', 'paving_stones:30', 'interlock', 'paved'):
        return prof['sidewalk_pavers'] if s != 'paved' else None
    if s in ('sett', 'unhewn_cobblestone', 'cobblestone', 'cobblestone:flattened', 'pebblestone'):
        return 'sett'
    if s in ('stone', 'marble', 'granite', 'flagstone'):
        return 'stone_slab'
    if s in ('bricks', 'brick', 'clay'):
        return 'brick'
    if s in ('tiles', 'ceramic', 'terrazzo'):
        return 'tiles'
    if s in ('gravel', 'fine_gravel', 'compacted', 'rock'):
        return 'gravel'
    if s in ('dirt', 'earth', 'ground', 'unpaved', 'sand', 'mud', 'grass'):
        return 'dirt'
    return None


def rank_group(highway):
    h = (highway or '').replace('_link', '')
    if h in ('motorway', 'trunk', 'primary', 'secondary'):
        return 'major'
    if h in ('tertiary', 'unclassified'):
        return 'minor'
    if h in ('living_street', 'pedestrian'):
        return 'living'
    return 'local'


ROAD_RANK = {'motorway': 9, 'trunk': 8, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'unclassified': 4, 'residential': 3,
             'living_street': 2, 'service': 1}

# ------------------------------------------------------------------------------------------------- regional priors
# Kerb reveal (face height above the gutter) by street group, kerb stone, gutter, default sidewalk paving and kerb paint.
# Sources (design-guide ranges, not surveys): US/CA curb-and-gutter 6 in (150 mm) on a 18-24 in pan (AASHTO Green Book);
# UK kerb upstand 100-125 mm (Manual for Streets); DE Bordstein 10-12 cm with granite / concrete kerbs and Rinne (RASt 06);
# FR bordure 14-15 cm with caniveau; IT/ES/PT 15 cm stone kerbs; JP 15 cm kerb blocks with L-shaped gutters (Road Structure
# Ordinance); CN 15-20 cm granite kerbs (CJJ 37); high (18 cm) kerbs common in the Gulf, South Asia, Africa and Latin America,
# where kerb faces near junctions / medians are often painted in alternating stripes.
GULF = ('OM', 'AE', 'SA', 'QA', 'KW', 'BH')
CENTRAL_EUROPE = ('DE', 'AT', 'CH', 'NL', 'BE', 'LU', 'DK', 'SE', 'NO', 'FI', 'PL', 'CZ', 'SK', 'HU', 'SI', 'LI', 'EE', 'LV', 'LT', 'IS')
IBERIA = ('ES', 'PT')
SOUTH_EUROPE_STONE = ('IT', 'GR', 'HR', 'MT', 'SM', 'VA', 'MC', 'CY', 'AL', 'ME')


def profile(style):
    cc = style.get('country') or ''
    sub = style.get('subregion') or ''
    cont = style.get('continent') or ''
    p = dict(region='default', reveal=dict(major=.16, minor=.15, local=.15, living=.06), kerb='kerb_concrete', kerb_w=.15,
             gutter=None, gutter_w=0., gutter_groups=('major', 'minor', 'local'),
             sidewalk=dict(major='concrete_slab', minor='concrete_slab', local='concrete_slab', living='pavers'),
             sidewalk_concrete='concrete_slab', sidewalk_pavers='pavers', old_sidewalk='sett', old_gutter=None,
             paint=None, paint_share=0., shoulder_scale=1.0)
    if cc in ('US', 'CA', 'PR'):
        p.update(region='north_america', gutter='gutter_concrete', gutter_w=.45, kerb='kerb_concrete')
    elif cc in ('AU', 'NZ'):
        p.update(region='australasia', gutter='gutter_concrete', gutter_w=.3, reveal=dict(major=.15, minor=.15, local=.15, living=.06))
    elif cc in ('GB', 'IE'):
        p.update(region='british_isles', reveal=dict(major=.125, minor=.125, local=.11, living=.06), kerb='kerb_block',
                 sidewalk=dict(major='concrete_flag', minor='concrete_flag', local='concrete_flag', living='pavers'),
                 sidewalk_concrete='concrete_flag', old_sidewalk='stone_slab')
    elif cc in CENTRAL_EUROPE or sub in ('Western Europe', 'Northern Europe', 'Eastern Europe'):
        p.update(region='central_europe', reveal=dict(major=.14, minor=.12, local=.10, living=.05), kerb='kerb_granite',
                 sidewalk=dict(major='pavers', minor='pavers', local='pavers', living='pavers'), sidewalk_concrete='concrete_flag',
                 gutter='gutter_sett', gutter_w=.3, gutter_groups=('minor', 'local'), old_sidewalk='sett', old_gutter='gutter_sett')
        if cc == 'FR':
            p.update(region='france', reveal=dict(major=.15, minor=.14, local=.14, living=.05),
                     sidewalk=dict(major='asphalt_walk', minor='asphalt_walk', local='asphalt_walk', living='pavers'),
                     gutter='gutter_concrete', gutter_w=.3, gutter_groups=('major', 'minor', 'local'), old_sidewalk='stone_slab')
    elif cc in IBERIA:
        p.update(region='iberia', reveal=dict(major=.15, minor=.15, local=.14, living=.05), kerb='kerb_granite',
                 sidewalk=dict(major='tiles', minor='tiles', local='tiles', living='sett'), old_sidewalk='sett')
    elif cc in SOUTH_EUROPE_STONE or sub == 'Southern Europe':
        p.update(region='southern_europe', reveal=dict(major=.15, minor=.15, local=.14, living=.05), kerb='kerb_granite',
                 sidewalk=dict(major='asphalt_walk', minor='asphalt_walk', local='asphalt_walk', living='stone_slab'), old_sidewalk='stone_slab')
    elif cc == 'JP':
        p.update(region='japan', reveal=dict(major=.15, minor=.15, local=.15, living=.05), kerb='kerb_block',
                 sidewalk=dict(major='tiles', minor='tiles', local='asphalt_walk', living='asphalt_walk'), sidewalk_pavers='tiles',
                 gutter='gutter_concrete', gutter_w=.35, gutter_groups=('major', 'minor', 'local'))
    elif cc in ('CN', 'TW', 'HK', 'MO', 'KR', 'KP', 'MN') or sub == 'Eastern Asia':
        p.update(region='east_asia', reveal=dict(major=.18, minor=.15, local=.15, living=.06), kerb='kerb_granite',
                 sidewalk=dict(major='tiles', minor='tiles', local='pavers', living='pavers'), sidewalk_pavers='tiles')
    elif sub == 'South-Eastern Asia':
        p.update(region='southeast_asia', reveal=dict(major=.18, minor=.18, local=.15, living=.06),
                 sidewalk=dict(major='tiles', minor='tiles', local='tiles', living='pavers'), sidewalk_pavers='tiles',
                 paint='black_white', paint_share=.3)
    elif sub == 'Southern Asia':
        p.update(region='south_asia', reveal=dict(major=.18, minor=.18, local=.15, living=.06),
                 sidewalk=dict(major='pavers', minor='pavers', local='pavers', living='pavers'), paint='black_yellow', paint_share=.5)
    elif cc in GULF or sub in ('Western Asia', 'Central Asia') or (cont == 'Africa' and sub == 'Northern Africa'):
        p.update(region='middle_east', reveal=dict(major=.18, minor=.18, local=.15, living=.06),
                 sidewalk=dict(major='pavers', minor='pavers', local='pavers', living='pavers'),
                 paint='black_white' if cc in GULF else 'black_yellow', paint_share=.7 if cc in GULF else .4, shoulder_scale=1.3)
    elif cont == 'Africa':
        p.update(region='africa', reveal=dict(major=.18, minor=.18, local=.15, living=.06),
                 sidewalk=dict(major='pavers', minor='pavers', local='concrete_slab', living='pavers'),
                 paint='black_yellow' if sub == 'Eastern Africa' else 'black_white', paint_share=.35, shoulder_scale=1.3)
    elif cont in ('South America',) or sub in ('Central America', 'Caribbean'):
        p.update(region='latin_america', reveal=dict(major=.18, minor=.18, local=.15, living=.06),
                 sidewalk=dict(major='concrete_slab', minor='tiles', local='concrete_slab', living='pavers'), paint='yellow', paint_share=.25)
    for k, v in p['reveal'].items():
        p['reveal'][k] = float(min(.18, max(.10 if k != 'living' else .04, v)))
    p['source'] = ('tools/street_ground_v1.profile: country / UN subregion design-guide priors (kerb reveal, kerb stone, gutter, '
                   'sidewalk paving, kerb paint); OSM surface / kerb tags override')
    return p


def reveal_for(prof, tags):
    """Kerb reveal (m) of one road from its class; OSM kerb:height on the way (sidewalk:*:kerb:height) overrides."""
    for k in ('sidewalk:both:kerb:height', 'sidewalk:kerb:height', 'kerb:height'):
        v = (tags or {}).get(k)
        if v:
            try:
                h = float(str(v).replace('cm', '').replace('m', '').strip())
                h = h / 100 if h > 1 else h
                if 0 <= h <= .3:
                    return h
            except ValueError:
                pass
    return prof['reveal'][rank_group((tags or {}).get('highway'))]


def shoulder_width(highway, rural, prof):
    """Asphalt-to-verge transition width (m): sealed / gravel shoulder on rural roads, a narrow dust edge in towns."""
    h = (highway or '').replace('_link', '')
    if not rural:
        return .35
    w = {'motorway': 2.0, 'trunk': 1.5, 'primary': 1.2, 'secondary': 1.0, 'tertiary': .8, 'unclassified': .6,
         'residential': .5, 'service': .4, 'track': .5}.get(h, .5)
    return w * prof.get('shoulder_scale', 1.)


# ------------------------------------------------------------------------------------------------- colour helpers
def srgb_to_linear(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def lum(c):
    c = np.asarray(c, np.float64)
    return .2126 * c[..., 0] + .7152 * c[..., 1] + .0722 * c[..., 2]


def clamp_albedo(rgb, cls):
    """Keep the imagery hue, clamp luminance into the class's plausible range."""
    rgb = np.asarray(rgb, np.float64)
    lo, hi = CLASSES[cls]['lum']
    y = float(lum(rgb))
    if y <= 1e-6:
        return np.asarray(CLASSES[cls]['albedo'], float)
    s = min(max(y, lo), hi) / y
    out = rgb * s
    # saturation guard: paved surfaces are weakly coloured (imagery haze / chroma noise)
    m = out.mean()
    return np.clip(m + (out - m) * .8, .01, .9)


# ------------------------------------------------------------------------------------------------- layer I/O
def write_layer(path, xyz, uv, uv1, rgba, tris):
    """Write a TSG1 layer; returns (relative path, sha256)."""
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3); uv = np.asarray(uv, np.float32).reshape(-1, 2)
    uv1 = np.asarray(uv1, np.float32).reshape(-1, 2); rgba = np.asarray(rgba, np.uint8).reshape(-1, 4)
    tris = np.asarray(tris, np.uint32).reshape(-1, 3)
    n = len(xyz)
    assert len(uv) == n and len(uv1) == n and len(rgba) == n and (not len(tris) or tris.max() < n)
    rec = np.zeros(n, dtype=[('p', '<f4', 3), ('uv', '<f4', 2), ('uv1', '<f4', 2), ('c', 'u1', 4)])
    rec['p'] = xyz; rec['uv'] = uv; rec['uv1'] = uv1; rec['c'] = rgba
    payload = MAGIC + struct.pack('<II', n, len(tris)) + rec.tobytes() + tris.astype('<u4').tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    path = Path(path)
    path = path.with_name(f'{path.stem}_{digest[:12]}{path.suffix}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        tmp = path.with_suffix('.tmp'); tmp.write_bytes(payload); tmp.replace(path)
    return path.relative_to(ROOT).as_posix(), digest


def read_layer(rel, sha=None):
    payload = (ROOT / rel).read_bytes()
    if sha and hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f'{rel}: sha256 mismatch')
    if payload[:4] != MAGIC:
        raise ValueError(f'{rel}: not a TSG1 layer')
    n, t = struct.unpack('<II', payload[4:12])
    rec = np.frombuffer(payload, dtype=[('p', '<f4', 3), ('uv', '<f4', 2), ('uv1', '<f4', 2), ('c', 'u1', 4)], count=n, offset=12)
    tris = np.frombuffer(payload, '<u4', count=3 * t, offset=12 + n * 32).reshape(-1, 3)
    return rec, tris


def encode_rgb(albedo):
    a = np.clip(np.asarray(albedo, np.float64), 0, 1)
    return np.round(np.sqrt(a) * 255).astype(np.uint8)


def sidewalk_top_triangles(scene, kinds=('sidewalk',)):
    """(N, 3, 3) triangles of the rendered sidewalk top (absolute z) from street_ground_v1, else None.

    Consumers (scene QA, street furniture, crowd height raster) use this so heights match what is drawn: with the layer
    present road_surfaces.sidewalk / curbs are not drawn (TruthRoads.cpp); without it the sidewalk top is baked z + 0.18."""
    sg = scene.get(VERSION)
    if not isinstance(sg, dict) or not sg.get('layers'):
        return None
    out = []
    for L in sg['layers']:
        if L.get('kind') not in kinds:
            continue
        rec, tris = read_layer(L['file'], L.get('sha256'))
        if len(tris):
            out.append(np.asarray(rec['p'], np.float64)[tris.astype(np.int64)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def legacy_sidewalk_top_triangles(scene):
    """road_surfaces.sidewalk triangles lifted to the drawn top (baked z + 0.18)."""
    sw = (scene.get('road_surfaces') or {}).get('sidewalk') or {}
    v = np.asarray(sw.get('vertices') or [], np.float64).reshape(-1, 3)
    f = np.asarray(sw.get('triangles') or [], np.int64).reshape(-1, 3)
    if not len(f):
        return np.zeros((0, 3, 3))
    t = v[f].copy(); t[:, :, 2] += SIDEWALK_OFFSET_M
    return t


def drawn_sidewalk_triangles(scene):
    """Rendered sidewalk top triangles, whichever layer draws them."""
    t = sidewalk_top_triangles(scene)
    return legacy_sidewalk_top_triangles(scene) if t is None else t


def h01(*key):
    return int.from_bytes(hashlib.sha256(('/'.join(map(str, (VERSION,) + key))).encode()).digest()[:8], 'big') / 2 ** 64
