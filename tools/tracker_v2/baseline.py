"""MIT. Classical two-channel baseline (no learning) for ocean_easy_v1:
CFAR on the DPCA magnitude -> blobs -> mean ATI line-of-sight speed per blob -> relocate by the scene shift per m/s ->
cluster fragments -> ByteTrack / IMM / RTS tracker (tracker_v1). Reads only sar/ (via inputs.EasyClip); labels are used by
evalv2 for scoring only.

    python tools/tracker_v2/baseline.py $TT_WORK_ROOT/Dataset/ocean_easy_v1 pilot [--detector dpca|mag|both] [--device cuda]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402

DPCA_THR_DB = 12.0      # blob threshold: DPCA magnitude over the DPCA sea median (dB)
MAG_THR_DB = 15.0       # magnitude detector: channel-1 magnitude over the sea median (dB)
MIN_PX = 12
CLUSTER_M = 90.0        # fragments whose relocated centres are closer than this are one ship


@torch.no_grad()
def detect_clip(clip_dir, detector='dpca', device='cuda', frames=None):
    c = I.EasyClip(clip_dir)
    frames = list(range(c.nf)) if frames is None else frames
    out = [[] for _ in range(c.nf)]
    for k in frames:
        z1, z2 = c.frames([k], device)
        geo = c.geometry([k], device)
        p1 = (z1.real ** 2 + z1.imag ** 2)[0]
        db = 10 * torch.log10(p1 + 1e-12)
        sea = float(torch.median(db[::8, ::8]))
        d = (z1 - z2)[0]
        ddb = 10 * torch.log10(d.real ** 2 + d.imag ** 2 + 1e-12)
        dsea = float(torch.median(ddb[::8, ::8]))
        if detector == 'dpca':
            m = ddb > dsea + DPCA_THR_DB
        elif detector == 'mag':
            m = db > sea + MAG_THR_DB
        else:
            m = (ddb > dsea + DPCA_THR_DB) | (db > sea + MAG_THR_DB + 5.0)
        m = ndi.binary_closing(m.cpu().numpy(), iterations=2)
        lbl, nl = ndi.label(m)
        if nl == 0:
            continue
        ifg = (z1 * torch.conj(z2))[0].cpu().numpy()
        p1n = p1.cpu().numpy()
        K = geo['K'][0].cpu().numpy()
        rate = geo['rate']
        sl = ndi.find_objects(lbl)
        frag = []
        for b, s_ in enumerate(sl, 1):
            mm = lbl[s_] == b
            npx = int(mm.sum())
            if npx < MIN_PX:
                continue
            w = p1n[s_][mm]
            rr, cc = np.nonzero(mm)
            ce = c.x0 + (cc + s_[1].start) * c.pix
            cn = c.y0 - (rr + s_[0].start) * c.pix
            se, sn = float((ce * w).sum() / w.sum()), float((cn * w).sum() / w.sum())
            v = -float(np.angle(ifg[s_][mm].sum())) / rate
            frag.append(dict(sig=np.array([se, sn]), pos=np.array([se, sn]) - K * v, v=v, power=float(w.sum()), npx=npx,
                             peak_db=float(10 * math.log10(w.max() + 1e-12) - sea)))
        # cluster fragments (single linkage on the relocated position)
        n = len(frag)
        if n == 0:
            continue
        P = np.array([f['pos'] for f in frag])
        lab = np.arange(n)
        for i in range(n):
            for j in range(i + 1, n):
                if np.hypot(*(P[i] - P[j])) < CLUSTER_M:
                    lab[lab == lab[j]] = lab[i]
        for g in np.unique(lab):
            fs = [frag[i] for i in np.nonzero(lab == g)[0]]
            w = np.array([f['power'] for f in fs])
            pos = (np.array([f['pos'] for f in fs]) * w[:, None]).sum(0) / w.sum()
            sig = (np.array([f['sig'] for f in fs]) * w[:, None]).sum(0) / w.sum()
            v = float((np.array([f['v'] for f in fs]) * w).sum() / w.sum())
            peak = max(f['peak_db'] for f in fs)
            npx = sum(f['npx'] for f in fs)
            score = float(1 / (1 + math.exp(-(peak - 22.0) / 4.0)) * min(1.0, npx / 60.0))
            out[k].append(dict(e=float(pos[0]), n=float(pos[1]), sig_e=float(sig[0]), sig_n=float(sig[1]), v_los=v, score=score,
                               peak_db=peak, npx=npx, ve=0.0, vn=0.0, pos_sd=20.0, vel_var=(16.0, 16.0)))
    return out


if __name__ == '__main__':
    import evalv2 as EV
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('split')
    ap.add_argument('--detector', default='dpca')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--score', type=float, default=0.5)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    res = {}
    dets_all = {}
    for cdir in sorted((Path(a.root) / a.split / 'clips').glob('c*')):
        if not (cdir / 'state.json').is_file() or not (cdir / 'sar' / 'ch1.npy').is_file():
            continue      # Unreal clips that failed the render or the detectability gate have a v2 state.json but no SAR data
        dets = detect_clip(cdir, a.detector, a.device)
        dets_all[cdir.name] = dets
        res[cdir.name] = EV.evaluate_clip(cdir, dets, score_thr=a.score)
    s = EV.summarise(res)
    EV.print_summary(s, 'classical baseline (%s detector, score >= %.2f) on %s: %d clips' % (a.detector, a.score, a.split, len(res)))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(summary=s, detections=dets_all), default=float))
