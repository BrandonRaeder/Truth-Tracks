"""MIT. Plausible leaf-albedo gamut for canopy crowns (tools/canopy_trees_v1.py) and the offline crown-colour check.

Rendered crown colour = proxy foliage texture (per texel) x per-crown multiplier (PerInstanceCustomData[4..6]), so a
multiplier that is plausible "on average" can still turn part of a texture blue / purple (a texture with almost no blue
gets a large blue gain that lifts its grey / highlight texels), and a proxy whose foliage texture was not readable got a
multiplier computed against an assumed colour. Here:

* foliage_texels(): the proxy's foliage texels (linear, alpha-masked) from LEAF_TEXTURE or, for Sketchfab proxies
  (BiomeV1 tropical shrubs ...), from the normalised import plan (masked / blended material slots of the asset).
* Gamut, in HSV of LINEAR rgb (scale invariant): living foliage hue/saturation per biome; off-colour crowns (flowering,
  senescent, dead) hue 8-80 deg; texels must not be pushed into the blue/purple zone (hue 170-345 deg, s > 0.15)
  beyond the share the unmodified texture already has (+3 %).
* constrain(): projects each crown's mean rendered albedo into the gamut and shrinks the chroma part of the multiplier
  (log-space deviation from its geometric mean) until the texel condition holds.

Check (every crown of every group, every scene): crown_gamut_v1.py check [scene.json ...] [--glob '*_classes_v3*.json']
[--report PATH]; exit 1 if any scene fails.
"""
import argparse
import fnmatch
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

# (hue_min, hue_max) deg, (sat_min, sat_max) of the mean rendered albedo of a living crown, HSV on linear rgb.
LEAF_GAMUT = dict(default=((50., 160.), (.18, .92)),
                  tropical_rainforest=((55., 155.), (.25, .92)), tropical_savanna=((50., 155.), (.22, .92)),
                  wetland=((55., 155.), (.22, .92)), temperate=((50., 160.), (.20, .92)),
                  mediterranean=((45., 165.), (.12, .88)), arid_desert=((42., 165.), (.10, .88)),
                  boreal=((45., 165.), (.15, .92)), alpine=((45., 165.), (.15, .92)), arctic_tundra=((42., 165.), (.10, .90)))
OFF_GAMUT = ((8., 80.), (.08, .85))     # flowering (red / yellow), senescent, dead crowns
LUM_RANGE = (.012, .30)                 # mean rendered albedo luminance
FORBIDDEN_HUE = (170., 345.)            # blue / purple texels
FORBIDDEN_MIN_SAT = .15
TEXEL_MARGIN = .03                      # allowed increase of the forbidden texel share over the unmodified texture
GRID_R, GRID_N = 1.6, 65                # log-chroma feasibility grid half-width, nodes per axis
U1 = np.array([1., -1., 0.]) / math.sqrt(2.)
U2 = np.array([1., 1., -2.]) / math.sqrt(6.)
SF_PLAN = ROOT / 'data/assets/sketchfab_v1/normalized/_build/plan_v1.json'
SF_CATALOG = ROOT / 'data/assets/sketchfab_v1/normalized/catalog_sf_v1.json'


def hsv(c):
    """Hue (deg), saturation of linear rgb (..., 3)."""
    c = np.asarray(c, float)
    mx = c.max(-1); mn = c.min(-1); d = np.maximum(mx - mn, 1e-12)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.
    s = (mx - mn) / np.maximum(mx, 1e-12)
    return h, s


def from_hsv(h, s, v):
    h = np.asarray(h, float) % 360 / 60.; s = np.asarray(s, float); v = np.asarray(v, float)
    i = np.floor(h).astype(int) % 6; f = h - np.floor(h)
    p = v * (1 - s); q = v * (1 - s * f); t = v * (1 - s * (1 - f))
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(np.shape(v) + (3,))
    for k, (a, b_, c) in enumerate(table):
        m = i == k
        out[m] = np.stack([np.broadcast_to(a, np.shape(v))[m], np.broadcast_to(b_, np.shape(v))[m], np.broadcast_to(c, np.shape(v))[m]], -1)
    return out


def lum(c):
    return np.asarray(c) @ np.array([.2126, .7152, .0722])


def in_gamut(c, gamut):
    (h0, h1), (s0, s1) = gamut
    h, s = hsv(c)
    return (h >= h0) & (h <= h1) & (s >= s0) & (s <= s1)


def project(c, gamut):
    """Nearest colour (hue / saturation clamped, HSV value kept) inside the gamut."""
    (h0, h1), (s0, s1) = gamut
    h, s = hsv(c); v = np.asarray(c, float).max(-1)
    hc = np.where((h > h1) & (h - h1 > (h0 + 360 - h) % 360), h0, np.clip(h, h0, h1))  # wrap: deep red/purple -> h0
    return from_hsv(hc, np.clip(s, s0, s1), v)


def forbidden_share(texels):
    h, s = hsv(texels)
    return float(((h > FORBIDDEN_HUE[0]) & (h < FORBIDDEN_HUE[1]) & (s > FORBIDDEN_MIN_SAT)).mean()) if len(texels) else 0.


def _load(path, n=3000):
    p = ROOT / path
    a = np.asarray(Image.open(p).convert('RGBA'), np.float32)[::2, ::2] / 255
    amap = ROOT / str(path).replace('_diff_', '_alpha_')
    if '_diff_' in str(path) and amap.exists():
        m = np.asarray(Image.open(amap).convert('L'))[::2, ::2] > 127
    else:
        m = a[..., 3] > .5
    if not m.any():
        m = np.ones(a.shape[:2], bool)
    c = a[..., :3][m]
    lin = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    rng = np.random.default_rng(len(lin))
    sample = lin[rng.choice(len(lin), min(n, len(lin)), replace=False)] if len(lin) > n else lin
    return lin.mean(0), sample, int(m.sum())


@lru_cache(maxsize=None)
def _sketchfab():
    if not SF_PLAN.exists() or not SF_CATALOG.exists():
        return {}
    plan = json.loads(SF_PLAN.read_text()); cat = json.loads(SF_CATALOG.read_text())
    out = {}
    for a in cat.get('assets', []):
        uid = (a.get('source') or {}).get('uid'); slots = (plan.get(uid) or {}).get('slots') or {}
        by_name = {s.get('slot'): s for s in slots.values()}
        tex = [by_name[n]['color']['path'] for n in a.get('material_slots', []) if n in by_name and by_name[n].get('masked') and by_name[n].get('color')]
        out[a['asset_id']] = tex
    return out


def foliage_paths(leaf_texture=None, source_mesh=None):
    if leaf_texture and (ROOT / leaf_texture).exists():
        return [leaf_texture]
    if source_mesh:
        asset = source_mesh.rsplit('/', 1)[-1].split('.')[0]
        asset = asset[3:] if asset.startswith('SM_') else asset
        return [p for p in _sketchfab().get(asset, []) if (ROOT / p).exists()]
    return []


@lru_cache(maxsize=None)
def foliage_texels(paths):
    """(mean linear rgb, texel sample) over the foliage textures (weighted by opaque texel count); None if unreadable."""
    if not paths:
        return None
    parts = [_load(p) for p in paths]
    w = np.array([n for _, _, n in parts], float)
    mean = (np.array([m for m, _, _ in parts]) * w[:, None]).sum(0) / w.sum()
    sample = np.concatenate([s[: max(50, int(3000 * n / w.sum()))] for _, s, n in parts])
    return mean, sample


@lru_cache(maxsize=None)
def feasibility(paths):
    """Boolean grid over log-chroma deviations (a, b) (basis U1, U2): texel forbidden share stays within the margin."""
    _, T = foliage_texels(paths)
    base = forbidden_share(T)
    ax = np.linspace(-GRID_R, GRID_R, GRID_N)
    ok = np.zeros((GRID_N, GRID_N), bool)
    for i, a in enumerate(ax):
        for j, b in enumerate(ax):
            ok[i, j] = forbidden_share(T * np.exp(a * U1 + b * U2)) <= base + TEXEL_MARGIN
    return ok, base


@lru_cache(maxsize=None)
def _eroded(paths):
    from scipy import ndimage
    return ndimage.binary_erosion(feasibility(paths)[0], np.ones((3, 3), bool), border_value=0)


def _feasible(paths, d, safe=False):
    """safe: one grid cell of margin (generation), so float32 storage / rounding never lands on the boundary."""
    ok = _eroded(paths) if safe else feasibility(paths)[0]
    a = d @ U1; b = d @ U2
    i = np.clip(np.round((a + GRID_R) / (2 * GRID_R) * (GRID_N - 1)).astype(int), 0, GRID_N - 1)
    j = np.clip(np.round((b + GRID_R) / (2 * GRID_R) * (GRID_N - 1)).astype(int), 0, GRID_N - 1)
    inside = (np.abs(a) <= GRID_R) & (np.abs(b) <= GRID_R)
    return ok[i, j] & inside


def inset(g, dh=1., ds=.01):
    """Generation works inside the checked gamut so 4-decimal rounding / float32 storage never lands on its edge."""
    (h0, h1), (s0, s1) = g
    return (h0 + dh, h1 - dh), (s0 + ds, s1 - ds)


def gamut_for(biome, off_colour=False):
    return OFF_GAMUT if off_colour else LEAF_GAMUT.get(biome, LEAF_GAMUT['default'])


def constrain(mult, paths, biome, off_colour):
    """mult (N, 3) -> (mult in gamut, stats). paths: tuple of foliage texture paths (None/empty: unknown texture)."""
    mult = np.asarray(mult, float).copy(); off = np.asarray(off_colour, bool)
    stats = dict(projected=0, shrunk=0)
    ft = foliage_texels(paths) if paths else None
    if ft is None:
        return mult, stats
    tex, _ = ft
    for flag in (False, True):
        m = off == flag
        if not m.any():
            continue
        g = inset(gamut_for(biome, flag))
        alb = tex * mult[m]
        bad = ~in_gamut(alb, g)
        if bad.any():
            fixed = project(alb[bad], g)
            sub = mult[m]; sub[bad] = fixed / np.maximum(tex, 1e-4); mult[m] = sub
            stats['projected'] += int(bad.sum())
    lm = np.log(np.maximum(mult, 1e-5)); c = lm.mean(1, keepdims=True); d = lm - c
    leaf_g, off_g = inset(gamut_for(biome)), inset(OFF_GAMUT)

    def ok_at(rows, s):
        """Texels not pushed blue (one grid cell of margin) and the mean still a leaf / off-colour crown colour."""
        alb = tex * np.exp(c[rows] + s * d[rows])
        return _feasible(paths, s * d[rows], True) & (in_gamut(alb, leaf_g) | in_gamut(alb, off_g))
    done = ok_at(np.arange(len(mult)), 1.)
    scale = np.ones(len(mult))
    for s in np.linspace(.95, 0., 20):
        todo = np.where(~done)[0]
        if not len(todo):
            break
        idx = todo[ok_at(todo, s)]
        scale[idx] = s; done[idx] = True
    scale[~done] = 0.
    stats['shrunk'] = int((scale < 1).sum())
    return np.exp(c + scale[:, None] * d), stats


# ---- check ----------------------------------------------------------------------------------------------------------
def check_scene(scene):
    import canopy_trees_v1 as ct
    spec = scene.get('canopy_trees_v1')
    if not isinstance(spec, dict):
        return dict(skipped='no canopy_trees_v1')
    biome = spec.get('biome', 'temperate')
    leaf_g, off_g = gamut_for(biome), OFF_GAMUT
    off_share = (spec.get('crown_colours') or {}).get('biome_distribution', {}).get('off_colour_share', .03)
    groups, total, bad_total, off_total, unknown = [], 0, 0, 0, []
    for g in spec.get('groups', []):
        if int(g.get('stride', 8)) < 11:
            continue
        if not str(g.get('mesh', '')).startswith('/Game/Vegetation/CanopyV1/'):
            # e.g. SM_OpenPineB keeps its own material: PerInstanceCustomData[4..6] is not read, its texture colour shows
            groups.append(dict(key=g['key'], band=g['band'], count=int(g.get('count', 0)), crown_colour='not applied (own material)'))
            continue
        a = np.fromfile(ROOT / g['file'], np.float32).reshape(-1, int(g['stride']))
        mult = a[:, 8:11].astype(float)
        paths = ct.foliage_texture_paths(g['key'])
        ft = foliage_texels(paths) if paths else None
        if ft is None:
            lm = np.log(np.maximum(mult, 1e-5)); dev = np.abs(lm - lm.mean(1, keepdims=True)).max(1)
            nbad = int((dev > .1).sum()); unknown.append(g['key'])
            groups.append(dict(key=g['key'], band=g['band'], count=len(a), texture='unreadable', chroma_shifted=nbad))
            bad_total += nbad; total += len(a); continue
        tex, _ = ft
        alb = tex * mult
        leaf = in_gamut(alb, leaf_g); off = ~leaf & in_gamut(alb, off_g)
        L = lum(alb); lum_ok = (L >= LUM_RANGE[0]) & (L <= LUM_RANGE[1])
        lm = np.log(np.maximum(mult, 1e-5)); texel_ok = _feasible(paths, lm - lm.mean(1, keepdims=True))
        bad = ~(leaf | off) | ~lum_ok | ~texel_ok
        h, s = hsv(alb)
        groups.append(dict(key=g['key'], band=g['band'], count=len(a), out_of_gamut=int((~(leaf | off)).sum()),
                           luminance_out=int((~lum_ok).sum()), texels_pushed_blue=int((~texel_ok).sum()), off_colour=int(off.sum()),
                           hue_p1_p50_p99=[round(float(x), 1) for x in np.percentile(h, [1, 50, 99])],
                           sat_p1_p50_p99=[round(float(x), 3) for x in np.percentile(s, [1, 50, 99])],
                           texture_forbidden_share=round(feasibility(paths)[1], 4)))
        total += len(a); bad_total += int(bad.sum()); off_total += int(off.sum())
    off_frac = off_total / max(total, 1)
    passed = bad_total == 0 and off_frac <= 2 * off_share + .01
    return dict(biome=biome, leaf_gamut=leaf_g, crowns=total, failing_crowns=bad_total, off_colour_fraction=round(off_frac, 4),
                unreadable_textures=sorted(set(unknown)), passed=bool(passed), groups=groups)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['check']); ap.add_argument('scenes', nargs='*')
    ap.add_argument('--glob', action='append', default=[]); ap.add_argument('--report')
    a = ap.parse_args()
    paths = [Path(s) for s in a.scenes]
    for g in a.glob:
        paths += sorted(p for p in (ROOT / 'data/scenes').glob('*.json') if fnmatch.fnmatch(p.name, g))
    results = []
    for p in paths:
        scene = json.loads(Path(p).read_text(encoding='utf-8'))
        r = check_scene(scene); r['scene'] = Path(p).name; del scene
        results.append(r)
        if 'skipped' in r:
            print(r['scene'], 'skipped:', r['skipped'], flush=True); continue
        print(r['scene'], 'PASS' if r['passed'] else 'FAIL', f"crowns={r['crowns']} failing={r['failing_crowns']} off={r['off_colour_fraction']}",
              ('unreadable=' + ','.join(r['unreadable_textures'])) if r['unreadable_textures'] else '', flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(dict(tool='tools/crown_gamut_v1.py check', gamut=dict(leaf=LEAF_GAMUT, off=OFF_GAMUT,
                                  luminance=LUM_RANGE, forbidden_texel_hue=FORBIDDEN_HUE, texel_margin=TEXEL_MARGIN,
                                  colour_space='HSV of linear rgb (rendered mean albedo = foliage texture mean x crown multiplier)'),
                                  results=results), indent=1) + '\n')
    sys.exit(0 if all(r.get('passed', True) for r in results) else 1)


if __name__ == '__main__':
    main()
