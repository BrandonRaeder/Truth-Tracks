"""MIT. Bridge from a tracker_v2 run folder to the local training dashboard (the folder served at http://127.0.0.1:8765,
$TT_WORK_ROOT/Runs/tracker_overfit). DISPLAY ONLY: it reads the run's logs and saved checkpoints and the val labels to draw
panels; nothing it writes is read by the trainer or the input code.

    python tools/tracker_v2/dash_bridge.py --run $TT_WORK_ROOT/Runs/easy_dual_v1/P3v2_long --out-file $TT_WORK_ROOT/Runs/easy_dual_v1/train_P3v2_long.out
    -> http://127.0.0.1:8765/dashboard_v2.html?run=P3v2_long     curves, quick-eval metrics, 4-panel rows
       http://127.0.0.1:8765/replay_v2.html?run=P3v2_long        masks over time (one snapshot per saved checkpoint)
       http://127.0.0.1:8765/dashboard.html?run=P3v2_long        the tracker_v1 page on the same run (v1 column names)

Additive: it creates <serve>/<run name>/ and the two new pages dashboard_v2.html / replay_v2.html in the served folder. It never
writes dashboard.html, current_run.txt or any other run's folder. Every --every seconds it refreshes the curve files; when the
run has written a new last.pt (or best.pt) it renders the panels for a fixed set of val clips and keeps them in history/.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dash_pages  # noqa: E402

SCALE_LABELS = ['24 m', '12 m', '6 m', '3 m', '0.75 m']


def read_csv(p):
    if not Path(p).is_file():
        return []
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def fnum(x, d=float('nan')):
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return d


def nn(x):
    return None if (x is None or x in ('None', '') or not np.isfinite(fnum(x))) else fnum(x)


def rollmed(a, k=25):
    a = np.asarray(a, float)
    if len(a) == 0:
        return a
    out = np.empty(len(a))
    for i in range(len(a)):
        out[i] = np.median(a[max(0, i - k + 1):i + 1])
    return out


def write_logs(run, dst, total_min, out_file, n_eval_frames=36):
    tr = read_csv(run / 'train_log.csv')
    gl = read_csv(run / 'grad_log.csv')
    vl = read_csv(run / 'val_log.csv')
    # ---------------- tracker_v1 dashboard files (v1 column names)
    gmap = sorted((int(r['step']), r) for r in gl)
    rows, gi, cur = [], 0, None
    for r in tr:
        st_ = int(r['step'])
        while gi < len(gmap) and gmap[gi][0] <= st_:
            cur = gmap[gi][1]
            gi += 1
        o = dict(step=st_, train_s='%.1f' % (fnum(r['minutes']) * 60), loss_total=r['total'], loss_mask=r['mask'], loss_dice=r['dice'], loss_centre=r['centre'],
                 loss_size=r['size'], loss_offset=r['dist'], loss_vel_nll='', loss_heading='', loss_yaw='', lr=r['lr'], step_s=r['step_s'],
                 data_wait_s=r['data_s'], grad_norm=r['grad_norm'], clipped=r['clipped'], curr_w='%.3f' % (1.0 - max(0.0, 1.0 - fnum(r['progress']) / 0.5)),
                 peak_vram_gb='', rss_gb='', sys_free_gb='')
        for k_v1, k in (('mask', 'mask'), ('dice', 'dice'), ('centre', 'centre'), ('size', 'size'), ('offset', 'dist')):
            o['gnout_' + k_v1] = cur[k] if cur else ''
        rows.append(o)
    if rows:
        with open(dst / 'train_log.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    heat = {}
    if out_file and Path(out_file).is_file():
        for m in re.finditer(r'eval ema / (\w+) decoder @ ([0-9.]+) min:.*?max heat ([0-9.]+), max mask ([0-9.]+)', Path(out_file).read_text(errors='replace')):
            heat[round(float(m.group(2)), 1)] = float(m.group(3))
    by = {}
    for r in vl:
        by.setdefault(r['minutes'], {})[r['weights']] = r
    q, cc, ev = [], [], []
    for mn, d in by.items():
        c, m = d.get('ema_centre'), d.get('ema_mask')
        if not c or not m:
            continue
        sf = max(fnum(m['ship_frames']), 1)
        hm = heat.get(round(float(mn), 1), '')
        q.append(dict(split='val', step=m['step'], train_s='%.1f' % (float(mn) * 60), centre_recall='%.4f' % (fnum(c['tp']) / sf), mask_auc='',
                      mask_dice=m['iou'] if m['iou'] not in ('None', '') else '', found=m['tp'], tracked=c['tp'], ships=int(sf), heat_max=hm, heat_max_median=hm,
                      cc_found=m['tp'], cc_tracked=m['tp'], cc_recall='%.4f' % (fnum(m['tp']) / sf), fp_blobs_per_frame=''))
        q.append(dict(split='val_empty', step=m['step'], train_s='%.1f' % (float(mn) * 60), centre_recall='', mask_auc='', mask_dice='', found='', tracked='', ships='',
                      heat_max='', heat_max_median='', cc_found='', cc_tracked='', cc_recall='', fp_blobs_per_frame=m['empty_false_per_frame']))
        for name, v1name, r in (('centre', 'centre', c), ('mask', 'cc0.5', m)):
            cc.append(dict(ckpt='%s min' % mn, decoder=v1name, split='val', train_min=mn, found=r['tp'], ships=int(sf), tracked=r['tp'],
                           centre_recall='%.4f' % (fnum(r['tp']) / sf), pos_err_median=('%.1f' % fnum(r['place_med'])) if nn(r['place_med']) is not None else '',
                           pred_per_frame='%.2f' % ((fnum(r['tp']) + fnum(r['fp'])) / n_eval_frames)))
            ev.append(dict(min=float(mn), step=int(r['step']), decoder=name, tp=int(fnum(r['tp'])), fp=int(fnum(r['fp'])), fn=int(fnum(r['fn'])), ship_frames=int(sf),
                           found_frac=fnum(r['tp']) / sf, place_med=nn(r['place_med']), iou=nn(r['iou']), f1=nn(r['f1']),
                           false_per_frame=fnum(r['fp']) / n_eval_frames, empty_false_per_frame=nn(r['empty_false_per_frame']), heat_max=hm if hm != '' else None))
    for name, rows_ in (('quick_log.csv', q), ('quick_cc_log.csv', cc)):
        if rows_:
            with open(dst / name, 'w', newline='') as f:
                w = csv.DictWriter(f, list(rows_[0]))
                w.writeheader()
                w.writerows(rows_)
    (dst / 'v2_eval.json').write_text(json.dumps(ev))
    # ---------------- v2 page: thinned curves
    if tr:
        mins = np.array([fnum(r['minutes']) for r in tr])
        step = np.array([int(r['step']) for r in tr])
        n = len(tr)
        sel = np.unique(np.linspace(0, n - 1, min(n, 700)).round().astype(int))
        d = dict(min=mins[sel].round(3).tolist(), step=step[sel].tolist())
        for k in ('total', 'mask', 'dice', 'centre', 'size', 'dist'):
            d[k] = rollmed([fnum(r[k]) for r in tr])[sel].round(5).tolist()
        d['grad'] = rollmed([fnum(r['grad_norm']) for r in tr])[sel].round(3).tolist()
        cl = np.array([fnum(r['clipped']) for r in tr])
        d['clip_pct'] = [float(100 * cl[max(0, i - 24):i + 1].mean()) for i in sel]
        d['lr'] = [fnum(tr[i]['lr']) for i in sel]
        d['step_s'] = rollmed([fnum(r['step_s']) for r in tr])[sel].round(3).tolist()
        d['prod_s'] = rollmed([fnum(r['prod_s']) for r in tr])[sel].round(3).tolist()
        smin = dict(zip(step.tolist(), mins.tolist()))
        d['gn'] = [dict(min=smin.get(int(r['step']), smin.get(int(r['step']) - 1, float('nan'))), **{k: fnum(r[k]) for k in ('mask', 'dice', 'centre', 'size', 'dist')}) for r in gl]
        d['gn'] = [g for g in d['gn'] if np.isfinite(g['min'])]
        # the scale-weight centre c = 5 (1 - p / 0.5) passes 4.5, 3.5, ... at progress p = 0.05, 0.15, 0.25, 0.35, 0.45
        d['stages'] = [dict(min=p * total_min, label=lab) for p, lab in zip((0.05, 0.15, 0.25, 0.35, 0.45), SCALE_LABELS)]
        (dst / 'v2_train.json').write_text(json.dumps(d))
    # ---------------- status (both pages)
    st = dict(updated=time.time(), progress=0.0, eta_s=0, train_s=0, wall_s=0, step=0, clip_epochs=0.0, lr=0.0, step_s=0.0, data_wait_frac=0.0,
              vram_peak_gb=0.0, rss_gb=0.0, sys_free_gb=0.0, gpu={})
    if tr:
        last = tr[-1]
        tmin = fnum(last['minutes'])
        mt = (run / 'train_log.csv').stat().st_mtime
        first_wall = (run / 'run.json').stat().st_mtime if (run / 'run.json').is_file() else mt
        done = (run / 'done.json').is_file()
        st.update(updated=mt, progress=1.0 if done else min(1.0, tmin / total_min), eta_s=max(0.0, (total_min - tmin) * 60) * max(1.0, (mt - first_wall) / max(tmin * 60, 1)),
                  train_s=tmin * 60, wall_s=mt - first_wall, step=int(last['step']), clip_epochs=int(last['step']) * 2 / 420.0, lr=fnum(last['lr']),
                  step_s=float(np.median([fnum(r['step_s']) for r in tr[-50:]])),
                  data_wait_frac=float(np.median([fnum(r['data_s']) / max(fnum(r['step_s']), 1e-6) for r in tr[-50:]])))
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout.strip().split(',')
        st['gpu'] = dict(util=float(g[0]), temp_c=float(g[1]), mem_used_gb=float(g[2]) / 1024)
        st['vram_peak_gb'] = float(g[2]) / 1024
    except Exception:  # noqa: BLE001
        pass
    (dst / 'status.json').write_text(json.dumps(st))
    return st


def pick_clips(root, split='val'):
    """fixed display set: one empty clip, the smallest ship, the largest ship, the largest signature shift (labels / truth are
    read for DISPLAY selection only)"""
    cand = []
    for c in sorted((Path(root) / split / 'clips').glob('c*')):
        try:
            lab = json.loads((c / 'labels/labels.json').read_text())
            tru = json.loads((c / 'truth/truth.json').read_text())
        except Exception:  # noqa: BLE001
            continue
        L = [s['length_m'] for s in lab['ships']]
        sh = [float(np.linalg.norm(t['frames'][9]['shift_en_m'])) for t in tru['ships']]
        cand.append(dict(dir=c, n=len(L), lmin=min(L) if L else None, lmax=max(L) if L else None, shift=max(sh) if sh else 0.0))
    out, used = [], set()

    def add(c, note):
        if c and str(c['dir']) not in used:
            used.add(str(c['dir']))
            out.append((c['dir'], note))
    ships = [c for c in cand if c['n'] > 0]
    add(next((c for c in cand if c['n'] == 0), None), 'empty clip')
    add(min(ships, key=lambda c: c['lmin']) if ships else None, 'smallest ship in val')
    add(max(ships, key=lambda c: c['lmax']) if ships else None, 'largest ship in val')
    add(max(ships, key=lambda c: c['shift']) if ships else None, 'largest signature shift in val')
    add(next((c for c in ships if c['n'] == 3 and str(c['dir']) not in used), None), 'three ships')
    return out


def render_panels(ckpt, dst, clips, run_name, dev='cuda', latest=True):
    """4 panels per clip (frame 9) from a checkpoint (EMA weights); stored under history/ and, if latest, as the live panels"""
    import torch
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    import inputs as I
    import train as TR
    import targets as TG
    from model import P3v2
    ck = torch.load(ckpt, map_location=dev)
    I.set_input_set(ck.get('inputs', 'base'))
    import model as _M; _M.set_arch(ck.get('arch', 'P3'))
    model = P3v2(I.GROUP_SLICES).to(dev)
    model.load_state_dict(ck['model'])
    model.stem.off = set(ck.get('off', []))
    model.eval()
    step, tmin = int(ck.get('step', 0)), float(ck.get('minutes', 0))
    hist = dst / 'history'
    hist.mkdir(exist_ok=True)
    D = 2                                                         # 2000 px -> 1000 px (1.5 m per pixel)
    files, hrec = [], {}
    for cdir, note in clips:
        cdir = Path(cdir)
        ec = I.EasyClip(cdir)
        f = 9
        fr = list(range(f - 3, f + 3))
        with torch.no_grad():
            out, _ = TR.infer_frames(model, cdir, fr, [3], dev)
            z1, z2 = ec.frames([f], dev)
            x, _ = I.classical_products(z1, z2, ec.geometry([f], dev))
        mp, hp = out[0, 0].cpu().numpy(), out[0, 1].cpu().numpy()
        rel = x[0, I.CHANNELS.index('reloc_pow')].cpu().numpy()
        db = (x[0, I.CHANNELS.index('mag_db')].cpu().numpy()) * 10.0            # dB over the sea level
        del x, z1, z2, out
        g = np.clip((db + 6.0) / 34.0, 0, 1)
        lab = TG.Labels(cdir)
        ships = lab.frame(f)
        gt = TG.instance_mask(ships, ec.x0, ec.y0, ec.pix, ec.n, ec.n) > 0
        dets = TR.decode_mask(torch.from_numpy(mp), ec)
        found = sum(any(np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]) <= max(10.0, 0.25 * s['length']) for d in dets) for s in ships)

        def pool(a):
            n2 = a.shape[0] // D
            return a[:n2 * D, :n2 * D].reshape(n2, D, n2, D).max(axis=(1, 3))
        gs = pool(g) * 255
        gtp, mpp, hpp, rlp = pool(gt.astype(np.float32)) > 0, pool(mp), pool(hp), pool(rel)
        outline = ndi.binary_dilation(gtp, iterations=3) & ~ndi.binary_dilation(gtp, iterations=1)

        def rgb(layers, marks=()):
            im = np.stack([gs, gs, gs], -1).astype(np.float32) * 0.6
            for mask_, col, alpha in layers:
                a_ = mask_.astype(np.float32)[..., None] * alpha
                im = im * (1 - a_) + np.array(col, np.float32)[None, None] * a_
            pil = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8))
            dr = ImageDraw.Draw(pil)
            for (cx, cy) in marks:
                dr.line([(cx - 9, cy), (cx + 9, cy)], fill=(0, 229, 255), width=2)
                dr.line([(cx, cy - 9), (cx, cy + 9)], fill=(0, 229, 255), width=2)
            return pil
        marks = [((d['e'] - ec.x0) / ec.pix / D, (ec.y0 - d['n']) / ec.pix / D) for d in dets if d.get('npx', 0) >= 30]
        hmax = float(hp.max())
        panels = dict(sar=rgb([(np.clip(hpp / max(hmax, 0.05), 0, 1), (255, 80, 40), 0.9), (outline, (60, 255, 90), 1.0)]),
                      gt=rgb([(gtp, (60, 255, 90), 0.85)]),
                      pred=rgb([(mpp > 0.5, (255, 190, 40), 0.85), (outline, (60, 255, 90), 1.0)], marks),
                      reloc=rgb([(np.clip(rlp / 3.0, 0, 1), (192, 96, 255), 0.95), (outline, (60, 255, 90), 1.0)]))
        ds_name = cdir.parents[2].name
        # easy-set rows keep their old file names; other datasets get the dataset name in front so nothing is overwritten
        tag = ('' if ds_name == 'ocean_easy_v1' else ds_name.replace('ocean_', '') + '_') + '%s_%s' % (cdir.parent.parent.name, cdir.name)
        pn, hn = {}, {}
        for k, pil in panels.items():
            hname = 'history/%s_%s_%06d.jpg' % (tag, k, step)
            pil.resize((667, 667), Image.BILINEAR).save(dst / hname, quality=88)
            hn[k] = hname
            if latest:
                fn_ = 'latest_raw_%s_%s.png' % (tag, k)
                pil.save(dst / fn_)
                pn[k] = fn_
        label = '%s (%d ship%s; %s)' % (tag.replace('_', ' / '), len(ships), '' if len(ships) == 1 else 's', note)
        hrec[label] = dict(hn, found=int(found), ships=len(ships), note='max centre heat %.2f' % hmax)
        if latest:
            files.append(dict(file=pn['pred'], clip=label, panels=pn, found=int(found), ships=len(ships), heat_max='%.2f' % hmax,
                              note='%d detection%s of 30 px or more' % (len(marks), '' if len(marks) == 1 else 's')))
    if latest:
        (dst / 'latest_val.json').write_text(json.dumps(dict(run=run_name, step=step, train_min=tmin, rendered=time.strftime('%H:%M:%S'), rendered_epoch=int(time.time()),
                                                             quick_every_s=1800, raw_files=files)))
    hp_ = dst / 'history.json'
    H = json.loads(hp_.read_text()) if hp_.is_file() else dict(run=run_name, steps={}, clips={})
    H['steps'][str(step)] = dict(min=tmin, ckpt=Path(ckpt).name, rendered=time.strftime('%Y-%m-%d %H:%M:%S'))
    for label, rec in hrec.items():
        H['clips'].setdefault(label, {})[str(step)] = rec
    hp_.write_text(json.dumps(H))
    del model
    torch.cuda.empty_cache()
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--serve', default=str(WORK_ROOT / 'Runs/tracker_overfit'))
    ap.add_argument('--out-file', default=None, help='stdout log of the run (for the max-heat numbers)')
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--every', type=float, default=45)
    ap.add_argument('--total-min', type=float, default=None)
    ap.add_argument('--eval-frames', type=int, default=36, help='frames per quick evaluation (clips x 3), for the false-per-frame rate')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--no-panels', action='store_true')
    a = ap.parse_args()
    run = Path(a.run)
    serve = Path(a.serve)
    dst = serve / run.name
    dst.mkdir(parents=True, exist_ok=True)
    (serve / 'dashboard_v2.html').write_text(dash_pages.DASH, encoding='utf-8')
    (serve / 'replay_v2.html').write_text(dash_pages.REPLAY, encoding='utf-8')
    total = a.total_min
    if total is None:
        try:
            total = float(json.loads((run / 'run.json').read_text())['args']['minutes'])
        except Exception:  # noqa: BLE001
            total = 360.0
    root = a.root
    try:                                   # show clips of the dataset the run trains on (not always the easy set)
        root = json.loads((run / 'run.json').read_text())['args']['root']
    except Exception:  # noqa: BLE001
        pass
    clips = pick_clips(root)
    seen = {}
    while True:
        try:
            write_logs(run, dst, total, a.out_file, a.eval_frames)
            if not a.no_panels:
                cks = [p for p in (run / 'best.pt', run / 'last.pt') if p.is_file()]
                cks.sort(key=lambda p: p.stat().st_mtime)
                for i, p in enumerate(cks):
                    sig = p.stat().st_mtime
                    if seen.get(p.name) != sig and time.time() - sig > 20:
                        render_panels(p, dst, clips, run.name, latest=(i == len(cks) - 1))
                        seen[p.name] = sig
        except Exception as e:  # noqa: BLE001
            print(time.strftime('%H:%M:%S'), 'bridge error:', repr(e), flush=True)
        if a.once or ((run / 'done.json').is_file() and time.time() - (run / 'done.json').stat().st_mtime > 900):
            write_logs(run, dst, total, a.out_file, a.eval_frames)
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
