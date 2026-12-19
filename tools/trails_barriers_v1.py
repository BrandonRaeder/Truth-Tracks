"""MIT. Trails & barriers v1: OSM-driven unpaved ways (tracks, paths, footways, bridleways, cycleways, steps, boardwalks),
linear barriers (fences, walls, retaining / city walls, hedges, guard rails, gates, cattle grids) and trail furniture
(picnic tables, guideposts, boards, cairns). Pure data + geometry; tools/prepare_trails_barriers_v1.py writes the scene key.

Type comes from OSM tags (https://wiki.openstreetmap.org/wiki/Key:highway, Key:tracktype, Key:surface, Key:smoothness,
Key:sac_scale, Key:trail_visibility, Key:barrier, Key:fence_type, Key:wall), colour from the scene imagery (lit-pixel
median through the ground's own class calibration, as street_ground_v1) with a regional fallback taken from the scene's
own calibrated tint where the imagery cannot resolve the way (narrow / under canopy), CC0 scans supply detail only.
Nothing is location specific: every prior is a function of tags, biome / aridity, slope, canopy and building cover.

Ribbon layer binary (data/trails_barriers_v1/*.bin, little endian): b'TTR1', uint32 vertices, uint32 triangles, per vertex
float32 x, y (ENU m; the native side drapes on the rendered terrain), uv0 (across m, along m mod 64), uv1 (half width m,
edge feather m), uv2 (ruts 0-1, centre-strip half width m), uv3 (exposed rock 0-1, wetness 0-1), uint8 rgba (rgb = sqrt
linear albedo, a = flags: 1 roots/forest, 2 paved/sharp edge), then uint32 indices (counter-clockwise in ENU).
"""
import hashlib
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'trails_barriers_v1'
OUT_DIR = ROOT / 'data' / VERSION
MAGIC = b'TTR1'
SOURCES = ROOT / 'data' / 'osm_sources'
REFETCH = SOURCES / 'refetch_v1.json'


def h01(*key):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, (VERSION,) + key)).encode()).digest()[:8], 'big') / 2 ** 64


def srgb_to_linear(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def lum(c):
    c = np.asarray(c, np.float64)
    return .2126 * c[..., 0] + .7152 * c[..., 1] + .0722 * c[..., 2]


def number(value, default=None):
    """OSM length / count: '1.5', '1.5 m', '5 ft', "4'6\"", '2;3' (first) -> float metres."""
    if value is None:
        return default
    s = str(value).split(';')[0].strip().lower().replace(',', '.')
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|cm|ft|')?\s*(?:(\d+(?:\.\d+)?)\s*(?:\"|in))?", s)
    if not m:
        return default
    v = float(m[1])
    if m[2] == 'cm':
        v /= 100
    elif m[2] in ('ft', "'"):
        v = v * .3048 + (float(m[3]) * .0254 if m[3] else 0.)
    return v if math.isfinite(v) and v > 0 else default


COLOURS = {'white': (.70, .70, .68), 'black': (.03, .03, .03), 'grey': (.25, .25, .25), 'gray': (.25, .25, .25),
           'green': (.05, .16, .06), 'dark_green': (.02, .07, .03), 'brown': (.13, .07, .04), 'red': (.35, .04, .03),
           'yellow': (.65, .48, .05), 'blue': (.03, .08, .30), 'silver': (.45, .45, .45), 'beige': (.45, .38, .27)}


def colour_tag(value):
    if not value:
        return None
    s = str(value).strip().lower()
    if re.fullmatch(r'#[0-9a-f]{6}', s):
        return tuple(float(x) for x in srgb_to_linear([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)]))
    return COLOURS.get(s.replace(' ', '_'))


# ------------------------------------------------------------------------------------------------- OSM source
def osm_extract(scene, network=False):
    """(payload bytes, source record) of the scene's full OSM map extract.

    1. the preserved / raw extract with source.raw_sha256; 2. a re-fetch of the same map-API request preserved earlier
    (data/osm_sources/refetch_v1.json; the HTTP cache is LRU-evicted, see CROWDS_V6); 3. with network=True, re-fetch the
    scene's own source.request_url (OSM map API, current data) and preserve it in data/osm_sources/<sha256>.xml."""
    src = scene.get('source') or {}
    want = src.get('raw_sha256')
    cands = [src.get(k) for k in ('preserved_file', 'raw_file') if src.get(k)]
    if want:
        cands += [SOURCES / f'{want}.xml', SOURCES / f'{want}.json', ROOT / 'data/cache/http/blobs' / want]
    for c in cands:
        p = Path(c) if Path(c).is_absolute() else ROOT / c
        if p.is_file():
            b = p.read_bytes()
            if not want or hashlib.sha256(b).hexdigest() == want:
                rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
                return b, {'kind': 'scene_osm_extract', 'file': rel, 'sha256': hashlib.sha256(b).hexdigest()}
    index = json.loads(REFETCH.read_text(encoding='utf-8')) if REFETCH.is_file() else {}
    url = src.get('request_url')
    rec = index.get(want or url or '')
    if rec and (ROOT / rec['file']).is_file():
        b = (ROOT / rec['file']).read_bytes()
        if hashlib.sha256(b).hexdigest() == rec['sha256']:
            return b, dict(rec, kind='refetched_map_extract', original_sha256=want)
    if not network or not url or not url.startswith('https://api.openstreetmap.org/api/0.6/map?'):
        raise SystemExit(f"{scene.get('name')}: scene OSM extract not on disk (evicted) and no re-fetch; run with --network")
    import datetime
    from download_cache import fetch_bytes      # direct fetch: never evicts other blobs from the shared HTTP cache
    b, meta = fetch_bytes(url, 64 * 1024 ** 2)
    if b.lstrip()[:1] != b'<' or b'<osm' not in b[:2000]:
        raise SystemExit(f"{scene.get('name')}: re-fetch did not return OSM XML")
    sha = hashlib.sha256(b).hexdigest()
    out = SOURCES / f'{sha}.xml'
    SOURCES.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.write_bytes(b)
    rec = {'file': out.relative_to(ROOT).as_posix(), 'sha256': sha, 'request_url': url, 'bytes': len(b),
           'fetched_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
           'note': 'current OSM data re-fetched with the scene source request (original extract evicted from the HTTP cache)'}
    index[want or url] = rec
    REFETCH.write_text(json.dumps(index, indent=1, sort_keys=True), encoding='utf-8')
    return b, dict(rec, kind='refetched_map_extract', original_sha256=want)


def parse_osm(payload):
    """OSM XML / Overpass JSON -> (nodes {id: (lat, lon, tags)}, ways [(id, tags, [node ids], [(lat, lon)])])."""
    nodes, ways = {}, []
    if payload.lstrip().startswith(b'<'):
        root = ET.fromstring(payload)
        for n in root.iter('node'):
            nodes[n.get('id')] = (float(n.get('lat')), float(n.get('lon')), {t.get('k'): t.get('v') for t in n.findall('tag')})
        for w in root.iter('way'):
            refs = [nd.get('ref') for nd in w.findall('nd') if nd.get('ref') in nodes]
            ways.append((w.get('id'), {t.get('k'): t.get('v') for t in w.findall('tag')}, refs, [nodes[r][:2] for r in refs]))
    else:
        for e in json.loads(payload).get('elements', []):
            if e.get('type') == 'node':
                nodes[str(e['id'])] = (e['lat'], e['lon'], e.get('tags', {}))
        for e in json.loads(payload).get('elements', []):
            if e.get('type') == 'way' and e.get('geometry'):
                refs = [str(r) for r in e.get('nodes', [])]
                ways.append((str(e['id']), e.get('tags', {}), refs, [(g['lat'], g['lon']) for g in e['geometry']]))
    return nodes, ways


# ------------------------------------------------------------------------------------------------- trail classification
TRAIL_HIGHWAYS = ('track', 'path', 'footway', 'bridleway', 'cycleway', 'steps')
PAVED = {'asphalt': 'asphalt', 'paved': 'asphalt', 'chipseal': 'asphalt', 'tartan': 'asphalt', 'concrete': 'concrete',
         'concrete:plates': 'concrete', 'concrete:lanes': 'concrete', 'cement': 'concrete', 'paving_stones': 'paving',
         'sett': 'paving', 'cobblestone': 'paving', 'unhewn_cobblestone': 'paving', 'bricks': 'paving', 'brick': 'paving',
         'stone': 'paving', 'metal': 'concrete', 'rubber': 'asphalt'}
UNPAVED = {'unpaved': 'soil', 'dirt': 'soil', 'earth': 'soil', 'ground': 'soil', 'soil': 'soil', 'clay': 'soil', 'woodchips': 'soil',
           'mud': 'mud', 'compacted': 'gravel', 'gravel': 'gravel', 'fine_gravel': 'fine_gravel', 'pebblestone': 'gravel',
           'shells': 'fine_gravel', 'rock': 'rock', 'sand': 'sand', 'grass': 'grass', 'grass_paver': 'grass', 'snow': 'soil',
           'wood': 'wood'}
# CC0 scans already imported by the surface library v3 (/Game/Materials/SurfacesV3/T_<scan>_*): trail centre detail only
SCANS = {'soil': 'brown_mud_dry', 'soil_arid': 'dry_ground_01', 'mud': 'brown_mud_03', 'gravel': 'rocky_trail',
         'fine_gravel': 'gravelly_sand', 'sand': 'dense_sand', 'grass': 'grass_ground', 'rock': 'rocks_ground_09',
         'asphalt': 'asphalt_02', 'concrete': 'concrete_floor_01', 'paving': 'concrete_tiles_02', 'wood': 'brown_mud_dry'}
# linear albedo priors (used only when neither imagery nor the regional tint can colour the way) and plausible luminance
PRIOR = {'soil': ((.17, .13, .09), (.06, .32)), 'mud': ((.09, .07, .05), (.04, .18)), 'gravel': ((.24, .22, .19), (.10, .40)),
         'fine_gravel': ((.27, .24, .19), (.10, .42)), 'sand': ((.36, .30, .21), (.15, .55)), 'grass': ((.12, .13, .06), (.04, .25)),
         'rock': ((.22, .21, .19), (.08, .40)), 'asphalt': ((.10, .10, .10), (.05, .20)), 'concrete': ((.30, .29, .27), (.14, .45)),
         'paving': ((.25, .23, .21), (.10, .40)), 'wood': ((.17, .13, .09), (.06, .32))}
# surface_classes_v3 class whose imagery calibration (tint gain) and regional colour apply to each trail surface
GROUND = {'soil': 'soil', 'mud': 'soil', 'gravel': 'gravel', 'fine_gravel': 'gravel', 'sand': 'sand', 'grass': 'dry_grass',
          'rock': 'rock', 'asphalt': 'asphalt', 'concrete': 'concrete', 'paving': 'paving', 'wood': 'soil'}
VISIBILITY_W = {'excellent': 1.1, 'good': .85, 'intermediate': .65, 'bad': .5, 'horrible': .4, 'no': .3}
SAC = {'hiking': 0, 'mountain_hiking': 1, 'demanding_mountain_hiking': 2, 'alpine_hiking': 3, 'demanding_alpine_hiking': 4,
       'difficult_alpine_hiking': 5}
ROUGH_SMOOTH = {'excellent': 0., 'good': 0., 'intermediate': .25, 'bad': .55, 'very_bad': .75, 'horrible': .9,
                'very_horrible': 1., 'impassable': 1.}
TRACK_SPEED = {'grade1': 13.4, 'grade2': 11.2, 'grade3': 8.9, 'grade4': 6.7, 'grade5': 4.5}


def trail_spec(tags, ctx):
    """dict(kind, surface, paved, width, feather, ruts, strip, rocky, label, speed_mps) for a way to draw, else None.

    ctx: dict(urban: bool (building cover), arid: bool, alpine: bool). Ways with tunnel / indoor / area / non-boardwalk
    bridges (INFRASTRUCTURE_V1) and sidewalks / crossings drawn by the road systems are skipped."""
    hw = tags.get('highway')
    if hw not in TRAIL_HIGHWAYS or tags.get('area') == 'yes' or tags.get('indoor') == 'yes':
        return None
    if tags.get('tunnel') not in (None, 'no') or tags.get('covered') == 'yes' or tags.get('footway') in ('sidewalk', 'crossing'):
        return None
    if tags.get('cycleway') == 'crossing' or tags.get('path') == 'crossing':
        return None
    if tags.get('level') not in (None, '0') or tags.get('layer') not in (None, '0', '-0'):
        if not tags.get('bridge'):
            return None
    s = str(tags.get('surface', '')).split(';')[0].strip().lower()
    bridge = tags.get('bridge') not in (None, 'no')
    boardwalk = tags.get('bridge') == 'boardwalk' or tags.get('boardwalk') == 'yes' or (s == 'wood' and hw != 'steps')
    if bridge and not boardwalk:
        return None                                               # bridges belong to INFRASTRUCTURE_V1
    grade = tags.get('tracktype')
    if s in PAVED:
        surface, paved = PAVED[s], True
    elif s in UNPAVED:
        surface, paved = UNPAVED[s], False
    elif hw == 'track':
        surface = {'grade1': 'gravel', 'grade2': 'gravel', 'grade3': 'soil', 'grade4': 'soil', 'grade5': 'grass'}.get(grade, 'soil')
        paved = False
    elif hw in ('footway', 'cycleway') and ctx.get('urban'):
        surface, paved = ('asphalt' if hw == 'cycleway' else 'concrete'), True
    elif hw == 'steps':
        surface, paved = ('concrete' if ctx.get('urban') else 'rock'), ctx.get('urban', False)
    else:
        surface, paved = ('rock' if ctx.get('alpine') and tags.get('sac_scale') in ('alpine_hiking', 'demanding_alpine_hiking', 'difficult_alpine_hiking')
                          else 'soil'), False
    if surface == 'soil' and ctx.get('arid'):
        surface = 'soil'                                          # scan choice handles arid soil
    sac = SAC.get(tags.get('sac_scale'), 0)
    w = number(tags.get('width')) or number(tags.get('est_width'))
    if not w:
        if hw == 'track':
            w = {'grade1': 3.6, 'grade2': 3.3, 'grade3': 3.0, 'grade4': 2.8, 'grade5': 2.6}.get(grade, 3.0)
        elif hw == 'path':
            w = VISIBILITY_W.get(tags.get('trail_visibility'), .75 if tags.get('bicycle') in ('designated', 'yes') else .65)
            w *= (1., .95, .85, .75, .65, .6)[sac]
        elif hw == 'bridleway':
            w = 1.6
        elif hw == 'cycleway':
            w = 2.2 if paved else 1.8
        elif hw == 'steps':
            w = 1.6 if paved else 1.0
        else:
            w = 1.8 if paved else 1.2
    w = float(min(max(w, .3), 8.))
    smooth = ROUGH_SMOOTH.get(tags.get('smoothness'))
    ruts = 0.
    strip = 0.
    if hw == 'track' and not paved:
        ruts = {'grade1': .1, 'grade2': .3, 'grade3': .6, 'grade4': .8, 'grade5': .7}.get(grade, .55)
        if smooth is not None:
            ruts = max(ruts, smooth)
        if surface in ('grass', 'soil') and grade in (None, 'grade3', 'grade4', 'grade5') and not ctx.get('arid'):
            strip = {'grade3': .3, 'grade4': .4, 'grade5': .45}.get(grade, .3)
        if surface == 'grass':
            strip = max(strip, .45)
    rocky = 0.
    if not paved:
        rocky = min(1., .18 * sac + (.6 if surface == 'rock' else 0.) + (.15 if smooth is not None and smooth >= .75 else 0.))
    # v2: unpaved treads fade into the ground over 0.3-1 m (soft decal margin), paved edges stay crisp
    feather = .04 if paved else float(np.clip(.6 * w, .3, 1.))
    if boardwalk:
        kind = 'boardwalk'
    elif hw == 'steps':
        kind = 'steps'
    else:
        kind = 'track' if hw == 'track' else 'path'
    label = 'unpaved_road' if hw == 'track' and not paved else ('road' if hw == 'track' else ('sidewalk' if paved else 'path'))
    return dict(kind=kind, highway=hw, surface=surface, paved=paved, width=round(w, 3), feather=round(feather, 3),
                ruts=round(ruts, 3), strip=round(strip, 3), rocky=round(rocky, 3), label=label, sac=sac,
                speed_mps=TRACK_SPEED.get(grade, 8.0) * (1 - .5 * (smooth or 0.)) if hw == 'track' else None)


def scan_for(surface, arid):
    if surface == 'soil' and arid:
        return SCANS['soil_arid']
    return SCANS[surface]


# ------------------------------------------------------------------------------------------------- barrier classification
FENCE = {  # fence_type -> construction (https://wiki.openstreetmap.org/wiki/Key:fence_type)
    'chain_link': 'chain_link', 'wire': 'wire', 'barbed_wire': 'barbed', 'electric': 'electric', 'pole': 'wire',
    'wood': 'boards', 'board': 'boards', 'privacy': 'boards', 'palisade': 'boards', 'hedge': 'hedge',
    'split_rail': 'rails', 'rail': 'rails', 'post_and_rail': 'rails', 'wood_rail': 'rails', 'paling': 'pickets', 'pickets': 'pickets',
    'picket': 'pickets', 'metal': 'bars', 'metal_bars': 'bars', 'railing': 'bars', 'bars': 'bars', 'concrete': 'panel',
    'panel': 'panel', 'mesh': 'chain_link', 'net': 'chain_link', 'slatted': 'boards', 'brick': 'masonry', 'stone': 'masonry'}
WOOD = (.20, .16, .12)
WOOD_DARK = (.10, .075, .055)
GALV = (.36, .36, .35)
STEEL_DARK = (.05, .05, .05)
CONCRETE = (.34, .33, .31)
BRICK = (.28, .11, .07)


def fence_kind(tags, ctx):
    t = str(tags.get('fence_type', '')).lower()
    if t in FENCE:
        return FENCE[t]
    m = str(tags.get('material', '')).lower()
    if m in ('wood',):
        return 'boards' if ctx.get('urban') else 'rails'
    if m in ('metal', 'steel'):
        return 'bars'
    if m in ('concrete',):
        return 'panel'
    return 'chain_link' if ctx.get('urban') else 'wire'


def wall_spec(tags, ctx):
    """(material, height, thickness, colour) for barrier=wall / city_wall / retaining_wall."""
    b = tags.get('barrier') or ('city_wall' if tags.get('historic') == 'citywalls' else None)
    w = str(tags.get('wall', '')).lower()
    m = str(tags.get('material', '')).lower()
    if b == 'city_wall':
        mat, h, t = 'stone', 7.0, 2.0
    elif b == 'retaining_wall':
        mat, h, t = ('stone' if m == 'stone' or w in ('dry_stone', 'stone') else 'concrete'), 1.5, .35
    elif w in ('dry_stone',):
        mat, h, t = 'dry_stone', 1.0, .6
    elif w in ('brick',) or m == 'brick':
        mat, h, t = 'brick', 1.6, .25
    elif w in ('stone', 'flint', 'gabion') or m == 'stone':
        mat, h, t = 'stone', 1.4, .45
    elif w in ('jersey_barrier',):
        mat, h, t = 'concrete', .85, .6
    elif w in ('concrete', 'noise_barrier') or m == 'concrete':
        mat, h, t = 'concrete', (3.5 if w == 'noise_barrier' else 1.6), .25
    else:
        mat, h, t = ('brick' if ctx.get('urban') else 'dry_stone'), (1.6 if ctx.get('urban') else 1.0), (.25 if ctx.get('urban') else .55)
    h = number(tags.get('height'), h)
    t = number(tags.get('width'), t)
    return mat, float(min(max(h, .3), 25.)), float(min(max(t, .1), 6.))


# ------------------------------------------------------------------------------------------------- geometry helpers
def resample(xy, step):
    """Polyline resampled to <= step spacing keeping every original vertex; returns (points (N, 2), along distance (N,))."""
    xy = np.asarray(xy, float)
    out = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        d = float(np.hypot(*(b - a)))
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    p = np.asarray(out)
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-4]
    p = p[keep]
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return p, s


def normals(p):
    """Unit left normals of a polyline (central differences, smoothed corners)."""
    t = np.zeros_like(p)
    if len(p) < 2:
        return t
    t[1:-1] = p[2:] - p[:-2]
    t[0] = p[1] - p[0]; t[-1] = p[-1] - p[-2]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.column_stack((-t[:, 1], t[:, 0]))


def ribbon(p, s, offsets):
    """Cross-section strip: vertices (N*K, 2), across (N*K,), along (N*K,), CCW triangles (M, 3)."""
    n = normals(p)
    K = len(offsets)
    V = (p[:, None, :] + n[:, None, :] * np.asarray(offsets)[None, :, None]).reshape(-1, 2)
    across = np.tile(np.asarray(offsets, float), len(p))
    along = np.repeat(s, K)
    tris = []
    for i in range(len(p) - 1):
        for k in range(K - 1):
            a, b = i * K + k, i * K + k + 1          # offsets increase to the left: k+1 is left of k
            c, d = a + K, b + K
            tris += [(a, c, b), (b, c, d)]             # counter-clockwise in ENU (forward = +s, left = +offset)
    return V, across, along, np.asarray(tris, np.int64).reshape(-1, 3)


def write_layer(path, xy, uv, rgba, tris):
    """TTR1 layer -> (relative path, sha256). uv: (N, 8) float32 (uv0..uv3)."""
    xy = np.asarray(xy, np.float32).reshape(-1, 2); uv = np.asarray(uv, np.float32).reshape(-1, 8)
    rgba = np.asarray(rgba, np.uint8).reshape(-1, 4); tris = np.asarray(tris, np.uint32).reshape(-1, 3)
    n = len(xy)
    assert len(uv) == n and len(rgba) == n and (not len(tris) or int(tris.max()) < n)
    assert np.isfinite(xy).all() and np.isfinite(uv).all()
    rec = np.zeros(n, dtype=[('p', '<f4', 2), ('uv', '<f4', 8), ('c', 'u1', 4)])
    rec['p'] = xy; rec['uv'] = uv; rec['c'] = rgba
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
        raise ValueError(f'{rel}: not a TTR1 layer')
    n, t = struct.unpack('<II', payload[4:12])
    rec = np.frombuffer(payload, dtype=[('p', '<f4', 2), ('uv', '<f4', 8), ('c', 'u1', 4)], count=n, offset=12)
    tris = np.frombuffer(payload, '<u4', count=3 * t, offset=12 + n * 44).reshape(-1, 3)
    return rec, tris


def encode_rgb(albedo):
    return np.round(np.sqrt(np.clip(np.asarray(albedo, np.float64), 0, 1)) * 255).astype(np.uint8)


def clamp_albedo(rgb, surface):
    rgb = np.asarray(rgb, np.float64)
    lo, hi = PRIOR[surface][1]
    y = float(lum(rgb))
    if y <= 1e-6:
        return np.asarray(PRIOR[surface][0], float)
    out = rgb * (min(max(y, lo), hi) / y)
    m = out.mean()
    return np.clip(m + (out - m) * .9, .01, .9)


# ------------------------------------------------------------------------------------------------- barrier pieces
# piece = [ax, ay, bx, by, z0, h, t, r, g, b]: groups say how pieces become instances (see TruthTrailsBarriers.cpp)
#   'box'  : length |AB|, thickness t, height h, bottom z0 above the terrain at each end (follows the slope)
#   'post' : vertical prism at A (yaw toward B), t x t x h, bottom z0 above the terrain at A
#   'rod'  : cylinder from A to B, axis z0 above the terrain at each end, diameter t
#   'shrub': hedge plant at A (yaw toward B): t = width, h = height
def piece(a, b, z0, h, t, c):
    return [round(float(a[0]), 3), round(float(a[1]), 3), round(float(b[0]), 3), round(float(b[1]), 3),
            round(float(z0), 3), round(float(h), 3), round(float(t), 4), round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]


def stations(p, spacing):
    """Points every ~spacing along polyline p (always both ends) -> (points (M, 2), unit tangents (M, 2))."""
    q, s = resample(p, .25)
    L = s[-1]
    if L < .05:
        return np.zeros((0, 2)), np.zeros((0, 2))
    n = max(1, int(round(L / spacing)))
    at = np.linspace(0, L, n + 1)
    x = np.interp(at, s, q[:, 0]); y = np.interp(at, s, q[:, 1])
    pts = np.column_stack((x, y))
    e = np.interp(np.clip(at + .2, 0, L), s, q[:, 0]) - np.interp(np.clip(at - .2, 0, L), s, q[:, 0])
    f = np.interp(np.clip(at + .2, 0, L), s, q[:, 1]) - np.interp(np.clip(at - .2, 0, L), s, q[:, 1])
    t = np.column_stack((e, f)); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return pts, t


def fence_pieces(p, kind, h, colour, seed):
    """Pieces per group name for one fence polyline (posts, rails, wires, panels)."""
    out = {}
    add = lambda g, x: out.setdefault(g, []).append(x)
    spacing = {'chain_link': 3.0, 'wire': 3.6, 'barbed': 3.6, 'electric': 6.0, 'boards': 2.4, 'rails': 3.0, 'pickets': 2.4,
               'bars': 2.5, 'panel': 2.5, 'masonry': 2.5}.get(kind, 3.0)
    pts, tan = stations(p, spacing)
    if len(pts) < 2:
        return out
    post_c = colour or (GALV if kind in ('chain_link', 'bars', 'panel') else WOOD)
    post_t = {'chain_link': .05, 'bars': .06, 'panel': .1, 'wire': .1, 'barbed': .1, 'electric': .05, 'boards': .1, 'rails': .12,
              'pickets': .09, 'masonry': .3}.get(kind, .08)
    post_g = 'post_metal' if kind in ('chain_link', 'bars', 'electric') else ('post_concrete' if kind in ('panel', 'masonry') else 'post_wood')
    rural_wood = kind in ('wire', 'barbed') and h01('steelpost', seed) < .35          # mixed timber / steel T-posts
    for i, (a, t) in enumerate(zip(pts, tan)):
        g = 'post_metal' if rural_wood and i % 3 else post_g
        add(g, piece(a, a + t, -.25, h + .25 + (.05 if kind in ('chain_link', 'bars') else 0.), post_t if g != 'post_metal' or kind != 'wire' else .04,
                     STEEL_DARK if (rural_wood and i % 3) else post_c))
    for a, b in zip(pts[:-1], pts[1:]):
        if kind == 'chain_link':
            add('mesh_chainlink', piece(a, b, .03, h - .03, .012, colour or GALV))
            add('rail_metal', piece(a, b, h, .04, .04, colour or GALV))
        elif kind in ('wire', 'barbed', 'electric'):
            heights = (.35, .65, .95, 1.2) if kind != 'electric' else (.5, .95)
            for z in heights:
                if z <= h + .05:
                    add('wire', piece(a, b, z, .006, .006 if kind != 'barbed' else .009, (.25, .24, .22) if kind != 'electric' else (.45, .45, .43)))
        elif kind == 'boards':
            add('boards', piece(a, b, .04, h - .04, .03, colour or WOOD))
        elif kind == 'rails':
            for z in ((.45, .95) if h <= 1.2 else (.4, .85, 1.3)):
                add('rail_wood', piece(a, b, z, .1, .1, colour or WOOD))
        elif kind == 'pickets':
            add('pickets', piece(a, b, .08, h - .08, .025, colour or ((.62, .61, .58) if h01('white', seed) < .5 else WOOD)))
            add('rail_wood', piece(a, b, .25, .06, .06, colour or WOOD)); add('rail_wood', piece(a, b, h - .2, .06, .06, colour or WOOD))
        elif kind == 'bars':
            add('bars_metal', piece(a, b, .1, h - .1, .03, colour or STEEL_DARK))
            add('rail_metal', piece(a, b, h - .02, .04, .04, colour or STEEL_DARK)); add('rail_metal', piece(a, b, .1, .04, .04, colour or STEEL_DARK))
        elif kind == 'panel':
            add('wall_concrete', piece(a, b, -.1, h + .1, .08, colour or CONCRETE))
        elif kind == 'masonry':
            add('wall_brick', piece(a, b, -.15, h + .15, .25, colour or BRICK))
    return out


def wall_pieces(p, mat, h, t, colour, z_bottom=None):
    """Wall boxes (~2 m pieces); z_bottom: optional per-station bottom offsets (retaining walls)."""
    pts, _ = stations(p, 2.0)
    g = {'dry_stone': 'wall_drystone', 'stone': 'wall_stone', 'brick': 'wall_brick', 'concrete': 'wall_concrete'}[mat]
    out = []
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        z0 = -.2 if z_bottom is None else min(z_bottom[i], z_bottom[i + 1])
        out.append(piece(a, b, z0, h - z0 if z_bottom is None else h, t, colour))
    return {g: out}


def hedge_pieces(p, h, w, seed):
    pts, tan = stations(p, .55)
    return {'hedge': [piece(a, a + t, 0., h * (.9 + .2 * h01('hh', seed, i)), w * (.85 + .3 * h01('hw', seed, i)), (h01('hv', seed, i), 0, 0))
                      for i, (a, t) in enumerate(zip(pts, tan))]}


def guard_rail_pieces(p, colour):
    pts, tan = stations(p, 2.0)
    out = {'guard_post': [piece(a, a + t, -.4, 1.15, .12, colour or GALV) for a, t in zip(pts, tan)],
           'guard_beam': [piece(a, b, .45, .31, .08, colour or GALV) for a, b in zip(pts[:-1], pts[1:])]}
    return out


def gate_pieces(a, d, width, kind, colour, h=1.2):
    """A closed gate across a gap of width centred at a, d = unit direction of the gap (along the barrier line)."""
    a = np.asarray(a, float); d = np.asarray(d, float)
    p0 = a - d * width / 2; p1 = a + d * width / 2
    out = {}
    metal = kind in ('chain_link', 'bars', 'panel', 'wire', 'barbed', 'electric', 'masonry', 'guard', None)
    pg = 'post_metal' if metal else 'post_wood'
    c = colour or (GALV if metal else WOOD)
    for q in (p0, p1):
        out.setdefault(pg, []).append(piece(q, q + d, -.3, h + .4, .1 if metal else .15, c))
    leaf = 'bars_metal' if metal else 'boards'
    out.setdefault(leaf, []).append(piece(p0 + d * .06, p1 - d * .06, .12, h - .1, .03, c))
    out.setdefault('rail_metal' if metal else 'rail_wood', []).append(piece(p0 + d * .06, p1 - d * .06, h - .02, .05, .05, c))
    return out


def lift_gate_pieces(a, d, width, colour):
    a = np.asarray(a, float); d = np.asarray(d, float)
    p0 = a - d * width / 2
    return {'post_metal': [piece(p0 - d * .3, p0, -.2, 1.2, .25, (.55, .55, .52))],
            'boom': [piece(p0, p0 + d * width, 1.0, .08, .08, colour or (.62, .60, .56))]}


def cattle_grid_pieces(a, d, width):
    """Steel bars across the carriageway (d = along the way), 2.4 m long grid flush with the ground."""
    a = np.asarray(a, float); d = np.asarray(d, float); n = np.array([-d[1], d[0]])
    out = {'grid_bar': [], 'grid_pit': []}
    for k in range(17):
        c = a + d * (-1.2 + k * .15)
        out['grid_bar'].append(piece(c - n * width / 2, c + n * width / 2, .02, .07, .07, (.10, .09, .08)))
    out['grid_pit'].append(piece(a - d * 1.25, a + d * 1.25, -.25, .26, width, (.015, .014, .012)))
    return out


def steps_pieces(p, width, z_of, colour, paved):
    """Step treads along a steps way: rise <= 0.18 m, run >= 0.28 m (or step_count); z_of(xy) -> rendered terrain height."""
    q, s = resample(p, .1)
    L = s[-1]
    if L < .5:
        return {}
    z = z_of(q)
    rise = float(z[-1] - z[0])
    n = int(max(2, min(400, math.ceil(abs(rise) / .17), int(L / .28))))
    out = []
    g = 'tread_concrete' if paved else 'tread_stone'
    for k in range(n):
        s0, s1 = L * k / n, L * (k + 1) / n
        a = np.array([np.interp(s0, s, q[:, 0]), np.interp(s0, s, q[:, 1])])
        b = np.array([np.interp(s1, s, q[:, 0]), np.interp(s1, s, q[:, 1])])
        mid = (a + b) / 2
        top = float(z[0] + rise * (k + (1 if rise > 0 else 0)) / n)   # flat treads on a monotonic stair line
        ground = float(z_of(mid[None, :])[0])
        h = max(.12, top - ground + .35)
        out.append(piece(a, b, top - ground - h, h, width, colour))
    return {g: out}


def boardwalk_pieces(p, width, colour):
    pts, tan = stations(p, 2.0)
    out = {'deck': [], 'post_wood': []}
    for a, b in zip(pts[:-1], pts[1:]):
        out['deck'].append(piece(a, b, .32, .08, width, colour or WOOD))
    for a, t in zip(pts, tan):
        n = np.array([-t[1], t[0]])
        for sgn in (-1, 1):
            q = a + n * sgn * (width / 2 - .08)
            out['post_wood'].append(piece(q, q + t, -.4, .72, .12, WOOD_DARK))
    return out


# ------------------------------------------------------------------------------------------------- materials / groups
# M_BarrierV1 kinds: 0 = scan (box-mapped in the piece frame), 1 = chain-link mesh (masked), 2 = vertical bars (masked),
# 3 = plain (painted / galvanised metal, small noise). Scans: 'b:<id>' CC0 sets of the building material v2 library
# (data/assets/buildings_v2/library_v1.json, /Game/Buildings/MaterialV2/Textures/T_<id>_*), 's:<id>' surface library v3
# (data/assets/surfaces_v3/library_v3.json, /Game/Materials/SurfacesV3/T_<id>_*); tile size and mean albedo from the library.
BARRIER_GROUPS = {
    'post_wood': dict(shape='post', mesh='cube', kind=0, scan='b:weathered_plank_siding', rot90=True, label='fence_wall', cull_m=700),
    'post_metal': dict(shape='post', mesh='cylinder', kind=3, label='fence_wall', cull_m=400),
    'post_concrete': dict(shape='post', mesh='cube', kind=0, scan='b:concrete', label='fence_wall', cull_m=700),
    'rail_wood': dict(shape='rod', mesh='cube', kind=0, scan='b:weathered_plank_siding', label='fence_wall', cull_m=500),
    'rail_metal': dict(shape='rod', mesh='cylinder', kind=3, label='fence_wall', cull_m=300),
    'wire': dict(shape='rod', mesh='cylinder', kind=3, label='fence_wall', cull_m=120, shadow=False),
    'mesh_chainlink': dict(shape='box', mesh='cube', kind=1, pitch=.06, bar=.004, label='fence_wall', cull_m=600, shadow=True),
    'boards': dict(shape='box', mesh='cube', stepped=True, kind=0, scan='b:weathered_plank_siding', rot90=True, label='fence_wall', cull_m=900),
    'pickets': dict(shape='box', mesh='cube', kind=2, pitch=.13, bar=.08, scan='b:weathered_plank_siding', label='fence_wall', cull_m=500),
    'bars_metal': dict(shape='box', mesh='cube', kind=2, pitch=.12, bar=.02, label='fence_wall', cull_m=400),
    'wall_drystone': dict(shape='box', mesh='cube', stepped=True, kind=0, scan='b:stone_wall', label='fence_wall', cull_m=1500),
    'wall_stone': dict(shape='box', mesh='cube', stepped=True, kind=0, scan='b:medieval_blocks_05', label='fence_wall', cull_m=1500),
    'wall_brick': dict(shape='box', mesh='cube', stepped=True, kind=0, scan='b:red_bricks_04', label='fence_wall', cull_m=1500),
    'wall_concrete': dict(shape='box', mesh='cube', stepped=True, kind=0, scan='b:precast_concrete_wall', label='fence_wall', cull_m=1500),
    'hedge': dict(shape='shrub', mesh='shrub', label='shrub', cull_m=1000),
    'guard_post': dict(shape='post', mesh='cube', kind=3, label='guard_rail', cull_m=500),
    'guard_beam': dict(shape='box', mesh='cube', kind=3, label='guard_rail', cull_m=900),
    'boom': dict(shape='rod', mesh='cube', kind=3, label='fence_wall', cull_m=400),
    'grid_bar': dict(shape='rod', mesh='cylinder', kind=3, label='road', cull_m=250),
    'grid_pit': dict(shape='box', mesh='cube', kind=3, label='road', cull_m=400, shadow=False),
    'tread_stone': dict(shape='box', mesh='cube', kind=0, scan='s:rocks_ground_09', level=True, label='path', cull_m=900),
    'tread_concrete': dict(shape='box', mesh='cube', kind=0, scan='s:concrete_floor_01', level=True, label='sidewalk', cull_m=900),
    'deck': dict(shape='box', mesh='cube', kind=0, scan='b:brown_planks_04', rot90=True, label='path', cull_m=1200),
    'furniture_wood': dict(shape='box', mesh='cube', kind=0, scan='b:weathered_plank_siding', label='street_furniture_other', cull_m=300),
    'furniture_bench': dict(shape='box', mesh='cube', kind=0, scan='b:weathered_plank_siding', label='bench', cull_m=300),
    'furniture_post': dict(shape='post', mesh='cube', kind=0, scan='b:weathered_plank_siding', rot90=True, label='sign_post', cull_m=300),
    'furniture_panel': dict(shape='box', mesh='cube', kind=3, label='traffic_sign', cull_m=300),
    'cairn': dict(shape='post', mesh='cube', kind=0, scan='s:rocks_ground_09', label='rock', cull_m=500),
}


def picnic_table_pieces(a, yaw):
    d = np.array([math.cos(yaw), math.sin(yaw)]); n = np.array([-d[1], d[0]])
    a = np.asarray(a, float)
    out = {'furniture_bench': [piece(a - d * .9, a + d * .9, .72, .05, .75, WOOD)]}
    for s in (-1, 1):
        c = a + n * s * .62
        out['furniture_bench'].append(piece(c - d * .9, c + d * .9, .42, .045, .28, WOOD))
        for e in (-1, 1):
            q = a + d * e * .7 + n * s * .3
            out.setdefault('furniture_wood', []).append(piece(q, q + n * .62 * s, -.02, .74, .07, WOOD_DARK))
    return out


def guidepost_pieces(a, yaw, board):
    d = np.array([math.cos(yaw), math.sin(yaw)]); n = np.array([-d[1], d[0]]); a = np.asarray(a, float)
    if board:
        out = {'furniture_post': [piece(a - n * .55, a - n * .55 + d, -.3, 2.0, .1, WOOD), piece(a + n * .55, a + n * .55 + d, -.3, 2.0, .1, WOOD)],
               'furniture_panel': [piece(a - n * .62, a + n * .62, .85, .9, .04, (.06, .08, .05))]}
        return out
    out = {'furniture_post': [piece(a, a + d, -.3, 2.4, .11, WOOD)],
           'furniture_panel': [piece(a, a + d * .55, 1.95, .14, .025, (.55, .52, .30)), piece(a, a + n * .55, 1.75, .14, .025, (.55, .52, .30))]}
    return out


def cairn_pieces(a, seed):
    a = np.asarray(a, float)
    out = []
    z = 0.
    for k in range(5):
        s = .55 - .09 * k
        yaw = 6.28 * h01('cy', seed, k)
        off = np.array([math.cos(yaw), math.sin(yaw)]) * .05
        out.append(piece(a + off, a + off + np.array([math.cos(yaw), math.sin(yaw)]), z - (.05 if k == 0 else 0.), s * .7, s, (.2, .19, .17)))
        z += s * .55
    return {'cairn': out}


def resolve_scan(ref, libs):
    """'b:<id>' / 's:<id>' -> dict(color, normal, roughness object paths, tile_m, scan_mean) or None."""
    if not ref:
        return None
    lib, sid = ref.split(':', 1)
    folder = '/Game/Buildings/MaterialV2/Textures' if lib == 'b' else '/Game/Materials/SurfacesV3'
    a = libs['buildings' if lib == 'b' else 'surfaces'].get(sid)
    if a is None:
        raise KeyError(f'scan {ref} not in its library')
    out = {k: f'{folder}/T_{sid}_{k}.T_{sid}_{k}' for k in ('color', 'normal', 'roughness')}
    out.update(id=sid, license=a.get('license'), url=a.get('url'), tile_m=float(a.get('tile_m') or 2.),
               scan_mean=[round(float(x), 5) for x in (a.get('mean_linear_rgb') or (.2, .2, .2))])
    return out


def scan_libraries():
    return {'buildings': json.loads((ROOT / 'data/assets/buildings_v2/library_v1.json').read_text(encoding='utf-8'))['assets'],
            'surfaces': json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))['assets']}


# ------------------------------------------------------------------------------------------------- v2 tread geometry
MEANDER = ('path', 'footway', 'bridleway', 'cycleway')


def meander(q, s, width, seed, kind_ok=True):
    """Natural-trail lateral wander (m) and half-width factor per station: two incommensurate sines with hashed phases,
    amplitude <= 0.3 m (<= 25 % of the width + 5 cm), tapered to 0 over 3 m at both ends so junctions stay joined."""
    if not kind_ok or len(s) < 3:
        return np.zeros(len(s)), np.ones(len(s))
    ph = [6.2832 * h01('mq', seed, k) for k in range(3)]
    a = min(.3, .25 * width + .05)
    taper = np.clip(np.minimum(s, s[-1] - s) / 3., 0, 1)
    off = a * taper * (.6 * np.sin(6.2832 * s / 9. + ph[0]) + .4 * np.sin(6.2832 * s / 23. + ph[1]))
    wf = 1. + .18 * np.sin(6.2832 * s / 13. + ph[2])
    return off, wf


# cross-section columns (half-width factor, feather factor): soft margin, rim, tread core
COLUMNS = ((-1, -1), (-1, -.5), (-1, 0), (-.5, 0), (0, 0), (.5, 0), (1, 0), (1, .5), (1, 1))


def tread_ribbon(q, s, hw, fe):
    """Strip with per-station half width hw (N,) and feather fe: vertices (N*K, 2), across (m), along, CCW triangles."""
    n = normals(q)
    K = len(COLUMNS)
    off = np.asarray([[c[0] * h + c[1] * fe for c in COLUMNS] for h in hw])
    V = (q[:, None, :] + n[:, None, :] * off[:, :, None]).reshape(-1, 2)
    tris = []
    for i in range(len(q) - 1):
        for k in range(K - 1):
            a, b = i * K + k, i * K + k + 1
            tris += [(a, a + K, b), (b, a + K, b + K)]
    return V, off.ravel(), np.repeat(s, K), np.asarray(tris, np.int64).reshape(-1, 3)
