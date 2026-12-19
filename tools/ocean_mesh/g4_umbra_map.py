"""MIT. G4 step 1: calibrated sigma0 map of the real Umbra-07 Port of LA SICD (multilooked blocks), its stated noise floor
converted to sigma0 (NESZ), and an overview picture. Read-only on the Umbra files."""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import json
import math
import sys
from pathlib import Path

import numpy as np
from sarpy.io.complex.converter import open_complex

SICD = Path(str(WORK_ROOT / 'Saved/Runs/radar/umbra/2025-01-09-18-05-21_UMBRA-07/2025-01-09-18-05-21_UMBRA-07_SICD.nitf'))
OUT = Path(str(WORK_ROOT / 'Runs/mesh_v1/g4'))
OUT.mkdir(parents=True, exist_ok=True)
LK = int(sys.argv[1]) if len(sys.argv) > 1 else 8

r = open_complex(str(SICD))
s = r.get_sicds_as_tuple()[0]
nr, nc = s.ImageData.NumRows, s.ImageData.NumCols
rad = s.Radiometric
sz = rad.SigmaZeroSFPoly
noise_db = float(rad.NoiseLevel.NoisePoly.Coefs[0][0])
ssr, ssc = s.Grid.Row.SS, s.Grid.Col.SS
ipr_r, ipr_c = s.Grid.Row.ImpRespWid, s.Grid.Col.ImpRespWid
info = dict(rows=nr, cols=nc, row_ss_m=ssr, col_ss_m=ssc, row_res_m=ipr_r, col_res_m=ipr_c, noise_level_db_pixel_power=noise_db,
            noise_type=rad.NoiseLevel.NoiseLevelType, graze_deg=s.SCPCOA.GrazeAng, incidence_deg=90 - s.SCPCOA.GrazeAng,
            image_plane=s.Grid.ImagePlane, pol=s.ImageFormation.TxRcvPolarizationProc)
# sigma0 scale factor across the image (poly in row / col metres from SCP)
rr = (np.arange(0, nr, LK) + LK / 2 - s.ImageData.SCPPixel.Row) * ssr
cc = (np.arange(0, nc, LK) + LK / 2 - s.ImageData.SCPPixel.Col) * ssc
RRg, CCg = np.meshgrid(rr, cc, indexing='ij')
SF = sz(RRg, CCg)
info['sigma0_sf_at_scp'] = float(sz(0.0, 0.0))
info['nesz_db_at_scp'] = noise_db + 10 * math.log10(info['sigma0_sf_at_scp'])
info['nesz_db_range'] = [float(noise_db + 10 * np.log10(SF.min())), float(noise_db + 10 * np.log10(SF.max()))]
print(json.dumps(info, indent=1, default=str), flush=True)
nrb, ncb = nr // LK, nc // LK
P = np.zeros((nrb, ncb), np.float32)
step = LK * 64
for r0 in range(0, nrb * LK, step):
    r1 = min(r0 + step, nrb * LK)
    blk = r[r0:r1, 0:ncb * LK]
    pw = (blk.real.astype(np.float32) ** 2 + blk.imag.astype(np.float32) ** 2)
    P[r0 // LK:r1 // LK] = pw.reshape((r1 - r0) // LK, LK, ncb, LK).mean((1, 3))
    print('rows %d/%d' % (r1, nr), flush=True)
s0 = P * SF[:nrb, :ncb].astype(np.float32)
np.save(OUT / ('sigma0_lk%d.npy' % LK), s0)
(OUT / 'umbra07_calibration.json').write_text(json.dumps(info, indent=1, default=str))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
db = 10 * np.log10(np.maximum(s0, 1e-8))
fig, ax = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw=dict(width_ratios=[2.3, 1]))
ax[0].imshow(db, cmap='gray', vmin=-35, vmax=5, aspect=ssc / ssr)
ax[0].set_title('Umbra-07 Port of LA, calibrated sigma0 (dB), %dx%d looks' % (LK, LK))
h, e = np.histogram(db[np.isfinite(db)], bins=200, range=(-50, 20))
ax[1].semilogy(0.5 * (e[1:] + e[:-1]), h)
ax[1].axvline(info['nesz_db_at_scp'], color='r', ls='--', label='stated NESZ %.1f dB' % info['nesz_db_at_scp'])
ax[1].set_xlabel('sigma0 (dB)')
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / 'umbra07_sigma0_overview.png', dpi=90)
print('done')
