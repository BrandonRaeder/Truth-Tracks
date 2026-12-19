"""MIT. tracker_v2 label side: reads <clip>/labels (true footprints, tracks) and, for analysis / auxiliary losses only,
<clip>/truth. Kept apart from inputs.py on purpose: the input builder never imports this module."""
import json
from pathlib import Path

import numpy as np

SIZE_NAMES = ['medium_40_100m', 'large_100_200m']


def size_index(length_m):
    return 0 if length_m < 100 else 1


class Labels:
    def __init__(self, clip_dir, with_truth=False):
        self.dir = Path(clip_dir)
        lab = json.loads((self.dir / 'labels' / 'labels.json').read_text())
        self.ships = lab['ships']
        self.nf = lab['n_frames']
        self.truth = json.loads((self.dir / 'truth' / 'truth.json').read_text())['ships'] if with_truth else None

    def frame(self, k):
        """list of dict(id, length, beam, size, centre (e, n), vel (e, n), heading_deg, poly [N, 2] ENU) for frame k"""
        out = []
        for i, s in enumerate(self.ships):
            f = s['frames'][k]
            out.append(dict(id=s['id'], idx=i, length=s['length_m'], beam=s['beam_m'], size=size_index(s['length_m']), ignore=bool(s.get('ignore', False)),
                            centre=np.array(f['centre_enu_m'][:2]), vel=np.array(f['velocity_enu_mps'][:2]), heading_deg=f['heading_deg'],
                            poly=np.array(f['footprint_enu_m'])))
        return out


def poly_to_px(poly, x0, y0, pix):
    """ENU polygon -> pixel coordinates (col, row), pixel centres at integers"""
    return np.stack([(poly[:, 0] - x0) / pix, (y0 - poly[:, 1]) / pix], 1)


def fill_poly(mask, poly_px, value):
    """set mask[row, col] = value for pixel CENTRES inside the polygon (even-odd rule); mask is [H, W]"""
    H, W = mask.shape
    c0, c1 = int(max(np.floor(poly_px[:, 0].min()), 0)), int(min(np.ceil(poly_px[:, 0].max()), W - 1))
    r0, r1 = int(max(np.floor(poly_px[:, 1].min()), 0)), int(min(np.ceil(poly_px[:, 1].max()), H - 1))
    if c1 < c0 or r1 < r0:
        return 0
    xx, yy = np.meshgrid(np.arange(c0, c1 + 1, dtype=np.float64), np.arange(r0, r1 + 1, dtype=np.float64))
    inside = np.zeros(xx.shape, bool)
    px, py = poly_px[:, 0], poly_px[:, 1]
    j = len(px) - 1
    for i in range(len(px)):
        cnd = ((py[i] > yy) != (py[j] > yy)) & (xx < (px[j] - px[i]) * (yy - py[i]) / (py[j] - py[i] + 1e-30) + px[i])
        inside ^= cnd
        j = i
    sub = mask[r0:r1 + 1, c0:c1 + 1]
    sub[inside] = value
    return int(inside.sum())


def instance_mask(ships, x0, y0, pix, H, W, window=None):
    """int16 [H, W] instance map (0 = sea, i + 1 = ship i) for one frame's ship list; window = (r0, r1, c0, c1) crop"""
    if window is None:
        window = (0, H, 0, W)
    r0, r1, c0, c1 = window
    m = np.zeros((r1 - r0, c1 - c0), np.int16)
    for s in ships:
        pp = poly_to_px(s['poly'], x0, y0, pix)
        pp = pp - np.array([c0, r0])[None]
        fill_poly(m, pp, s['idx'] + 1)
    return m
