"""MIT. Directional structure of the GroundClassV3 surface scans (furrows, ruts, tile courses) and its scene binding.

A scan whose detail is a set of parallel stripes (ploughed furrows, wind ruts) is not a stochastic texture: the ground
material's tiling breakers (two rotated, 5.3x / 8.9x magnified copies mixed in, fully at distance) turn its stripes and its
tile seam into a coarse cross-hatch (two stripe sets ~79 deg apart, 1.5-20 m spacing). M_GroundClassV3 reads this
measurement per class (TruthGroundClass.cpp looks it up by the class's bound asset id -> vector C<i>Dir: run angle,
directionality, seam position, seam half-width; scene files are not touched) and samples such scans
in one frame (on fields: along the field's row direction), without the rotated copies, and cross-fades the scan's seam
column away along the stripe direction.

Measured on the colour scan (log luminance, 512^2):
- directionality d = share of the band-pass (3..64 cycles/tile) spectral energy in the strongest 15-deg orientation wedge,
  rescaled so an isotropic scan reads 0 and a pure grating 1; run_deg = direction the stripes run in the scan's own frame
  (texture u = right = UE +X, v = down = UE +Y), degrees in [0, 180);
- seam: for stripes within 8 deg of a texture axis, the profile along the run axis (stripes averaged out) shows the
  non-repeating tile border; seam_u / seam_half = centre / half-width of its excess region (fraction of the tile).

Usage: scan_structure_v1.py build   -> data/assets/surfaces_v3/scan_structure_v1.json (all library scans; re-run after
       adding library assets)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'data/assets/surfaces_v3/library_v3.json'
OUT = ROOT / 'data/assets/surfaces_v3/scan_structure_v1.json'
N = 512
WEDGE_BINS = 3          # 3 x 5 deg = 15 deg wedge
MIN_DIRECTIONAL = 0.3   # below: treated as stochastic (shader gate smoothstep(0.3, 0.5, d))


def _luma(path):
    from PIL import Image
    im = Image.open(ROOT / path).convert('L').resize((N, N), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float64) / 255.0
    return np.log(a + 0.03)


def measure_array(L):
    """L: N x N log luminance of one scan tile. Returns the structure record."""
    from scipy import ndimage as nd
    L = L - L.mean()
    F = np.abs(np.fft.fft2(L)) ** 2
    fy = np.fft.fftfreq(N)[:, None] * N
    fx = np.fft.fftfreq(N)[None, :] * N
    r = np.hypot(fx, fy)
    th = np.degrees(np.arctan2(fy, fx)) % 180.0
    band = (r >= 3) & (r <= 64)
    hist, _ = np.histogram(th[band], bins=36, range=(0, 180), weights=F[band])
    hist = hist / max(hist.sum(), 1e-12)
    wedge = np.array([sum(hist[(k + d) % 36] for d in range(-(WEDGE_BINS // 2), WEDGE_BINS // 2 + 1)) for k in range(36)])
    k = int(np.argmax(wedge))
    uniform = WEDGE_BINS / 36.0
    d = float(max(0.0, (wedge[k] - uniform) / (1.0 - uniform)))
    # energy-weighted mean frequency direction inside the wedge (doubled-angle mean), stripes run perpendicular to it
    idx = [(k + j) % 36 for j in range(-(WEDGE_BINS // 2), WEDGE_BINS // 2 + 1)]
    ang = np.radians(np.array(idx) * 5.0 + 2.5) * 2
    w = hist[idx]
    freq_deg = math.degrees(math.atan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) / 2) % 180.0
    run = (freq_deg + 90.0) % 180.0
    rec = {'run_deg': round(run, 2), 'directionality': round(d, 4), 'seam_u': 0.0, 'seam_half': 0.0, 'seam_strength': 0.0}
    axis = None
    if min(run, 180 - run) <= 8:
        axis = 0          # stripes run along u: profile over u (average over v)
    elif abs(run - 90) <= 8:
        axis = 1          # stripes run along v
    if axis is not None:
        p = L.mean(axis=0) if axis == 0 else L.mean(axis=1)
        p = nd.gaussian_filter1d(p, 2, mode='wrap')
        dev = np.abs(p - np.median(p))
        mad = 1.4826 * np.median(dev) + 1e-6
        excess = dev > max(3.0 * mad, 0.35 * dev.max())
        if excess.any() and not excess.all():
            # the seam region = complement of the largest circular gap without excess
            on = np.nonzero(excess)[0]
            gaps = np.diff(np.r_[on, on[0] + N])
            g = int(np.argmax(gaps))
            start = on[(g + 1) % len(on)]           # region starts after the gap
            length = (on[g] - start) % N + 1        # ... and ends where the gap begins
            half = length / 2.0 / N
            if half <= 0.3:
                centre = ((start + (length - 1) / 2.0 + 0.5) / N) % 1.0
                rec.update(seam_u=round(centre, 4), seam_half=round(half + 2.0 / N, 4),
                           seam_strength=round(float(p.std() / max(L.std(), 1e-6)), 4))
    return rec


def build():
    library = json.loads(LIBRARY.read_text(encoding='utf-8'))
    out = {}
    for aid, spec in sorted(library['assets'].items()):
        f = (spec.get('files') or {}).get('color', {}).get('path')
        if not f or not (ROOT / f).exists():
            continue
        out[aid] = measure_array(_luma(f))
    doc = {'schema': 'scan_structure_v1', 'generator': 'tools/scan_structure_v1.py', 'min_directional': MIN_DIRECTIONAL,
           'frame': 'scan texture: u right = UE +X, v down = UE +Y; run_deg = stripe run direction from +u toward +v',
           'assets': out}
    OUT.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    strong = {a: r for a, r in out.items() if r['directionality'] >= MIN_DIRECTIONAL}
    print(json.dumps({'assets': len(out), 'directional': strong}, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']:
        build()
    else:
        raise SystemExit(__doc__)
