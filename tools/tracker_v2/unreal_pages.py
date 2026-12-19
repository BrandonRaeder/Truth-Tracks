"""MIT. Display pages for the Unreal-driven scoring clips (display only; nothing here feeds inputs or training).

    python tools/tracker_v2/unreal_pages.py --ckpt <run>/best.pt --eval <run>/eval_best_unreal_val_ema_mask.json [--split unreal_val]
    -> http://127.0.0.1:8765/unreal_v2.html?run=<run name>

For a fixed, rule-based sample of clips (best / median / worst by the model's placement error, the first empty clip, the first
clip with 3 ships) it renders, for each of the 19 SAR frames, three panels:
  [channel-1 SAR magnitude with the displaced signature, true footprint outlined] | [optical image, true footprint outlined] |
  [optical image with the predicted mask, the decoded detections and the tracks so far]
The optical background is the satellite pan image orthorectified onto the sea surface (optical/orthorect, 0.75 m, same grid as
the SAR within a pixel). The model input is still only sar/ch1.npy, sar/ch2.npy, sar/sar_meta.json.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Unreal clips</title>
<style>
body{margin:0;background:#1a1a19;color:#f0efec;font:14px/1.4 system-ui,sans-serif;padding:14px 18px}h1{font-size:18px;margin:0 0 6px}.muted{color:#c3c2b7}a{color:#3987e5}
table{border-collapse:collapse;margin:8px 0 14px}td,th{border:1px solid #383835;padding:3px 9px;text-align:right;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}
.clip{border-top:1px solid #383835;padding:10px 0 16px}.row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}.row figure{margin:0}
.row img{width:100%;border:1px solid #383835;border-radius:6px;display:block}figcaption{font-size:12px;color:#c3c2b7;padding:2px 0}
.ctl{display:flex;gap:12px;align-items:center;margin-top:4px}input[type=range]{width:min(50vw,520px)}button{font:inherit;padding:1px 10px}
.leg span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:middle}
</style></head><body>
<h1 id="t">Unreal clips</h1>
<div class="muted">Scoring clips made through the Unreal pipeline (v2 ship motion on the real hull meshes, labels = mesh outline). Sample chosen by a fixed rule, not by eye: best, median and worst clip by the model's placement error, the first empty clip, the first three-ship clip.
<span class="leg"><span style="background:#3cff5a"></span>true footprint (label) <span style="background:#ffbe28"></span>predicted mask p &gt; 0.5 <span style="background:#00e5ff"></span>detection <span style="background:#ff4fd8"></span>track so far</span>
<a id="dash" href="dashboard_v2.html">training dashboard</a></div>
<div id="tab"></div><div id="clips"></div>
<script>
const run = new URLSearchParams(location.search).get('run') || 'P3v2_long';
document.getElementById('dash').href = 'dashboard_v2.html?run=' + run;
const timers = {};
function setFrame(i, k) { const c = D.clips[i]; const b = run + '/' + c.dir + '/f' + String(k).padStart(2, '0');
  document.getElementById('sar' + i).src = b + '_sar.jpg'; document.getElementById('opt' + i).src = b + '_opt.jpg'; document.getElementById('prd' + i).src = b + '_pred.jpg';
  document.getElementById('lab' + i).textContent = 'frame ' + k + ' of ' + (c.frames - 1) + ' · t = ' + c.times[k].toFixed(1) + ' s · ' + c.per_frame[k]; }
let D = null;
fetch(run + '/unreal.json?t=' + Date.now()).then(r => r.json()).then(d => { D = d;
  document.getElementById('t').textContent = 'Unreal clips: ' + d.run + ' (' + d.ckpt + ', step ' + d.step + ') on ' + d.split;
  if (d.table) { let h = '<table><tr>' + d.table.head.map(x => '<th>' + x + '</th>').join('') + '</tr>'; for (const r of d.table.rows) h += '<tr>' + r.map(x => '<td>' + x + '</td>').join('') + '</tr>'; document.getElementById('tab').innerHTML = h + '</table><div class="muted">' + (d.table.note || '') + '</div>'; }
  let html = ''; d.clips.forEach((c, i) => { html += '<div class="clip"><b>' + c.title + '</b> <span class="muted">' + c.note + '</span>' +
    '<div class="ctl"><button id="pl' + i + '">play</button><input type="range" min="0" max="' + (c.frames - 1) + '" value="9" id="sl' + i + '"><span id="lab' + i + '"></span></div><div class="row">' +
    '<figure><figcaption>channel-1 SAR magnitude (displaced signature), true footprint outlined</figcaption><img id="sar' + i + '"></figure>' +
    '<figure><figcaption>' + c.opt_caption + ', true footprint outlined</figcaption><img id="opt' + i + '"></figure>' +
    '<figure><figcaption>prediction on the same background: mask, detections, tracks</figcaption><img id="prd' + i + '"></figure></div></div>'; });
  document.getElementById('clips').innerHTML = html;
  d.clips.forEach((c, i) => { const sl = document.getElementById('sl' + i); sl.addEventListener('input', () => setFrame(i, +sl.value)); setFrame(i, 9);
    document.getElementById('pl' + i).addEventListener('click', e => { if (timers[i]) { clearInterval(timers[i]); timers[i] = null; e.target.textContent = 'play'; return; }
      e.target.textContent = 'stop'; timers[i] = setInterval(() => { sl.value = (+sl.value + 1) % c.frames; setFrame(i, +sl.value); }, 500); }); }); });
</script></body></html>
"""


def pick(rows, clips_info):
    """rule-based sample: best / median / worst ship clip by median placement error, first empty clip, first 3-ship clip"""
    per = {}
    for r in rows:
        per.setdefault(r['clip'], []).append(r['err_m'] if r['matched'] else 300.0)
    med = sorted((float(np.median(v)), c) for c, v in per.items())
    out, used = [], set()

    def add(c, why):
        if c is not None and c not in used:
            used.add(c)
            out.append((c, why))
    if med:
        add(med[0][1], 'BEST clip by placement error (median %.1f m)' % med[0][0])
        add(med[len(med) // 2][1], 'MEDIAN clip by placement error (median %.1f m)' % med[len(med) // 2][0])
        add(med[-1][1], 'WORST clip by placement error (median %.1f m; unmatched frames count as 300 m)' % med[-1][0])
    add(next((c for c, n in sorted(clips_info.items()) if n == 0), None), 'first EMPTY clip')
    add(next((c for c, n in sorted(clips_info.items()) if n >= 3 and c not in used), None), 'first clip with 3 ships')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--eval', required=True, help='eval_model JSON of this checkpoint on the split (per-ship rows)')
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--split', default='unreal_val')
    ap.add_argument('--serve', default=str(WORK_ROOT / 'Runs/tracker_overfit'))
    ap.add_argument('--rules', default=None, help='decode_rules.json: frozen decode / tracker rules (needs --cache)')
    ap.add_argument('--cache', default=None, help='pred_cache/<run>_<ckpt> folder (cache_preds.py)')
    ap.add_argument('--table', default=None, help='optional JSON with a score table to show on top (head, rows, note)')
    a = ap.parse_args()
    import torch
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    import inputs as I
    import eval_model as EM
    import targets as TG
    import evalv2 as EV
    from model import P3v2
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    I.set_input_set(ck.get('inputs', 'base'))
    import model as _M; _M.set_arch(ck.get('arch', 'P3'))
    model = P3v2(I.GROUP_SLICES).to(dev)
    model.load_state_dict(ck['model'])
    model.stem.off = set(ck.get('off', []))
    model.eval()
    run_name = Path(a.ckpt).parent.name
    ev = json.loads(Path(a.eval).read_text())
    rules = None
    if a.rules:
        import decode_tune as DT
        rules = json.loads(Path(a.rules).read_text())['rules']
        DT._min_hits[0] = rules['min_hits']      # decode_tune routes the tracker through this minimum track length
    if isinstance(ev['rows'], dict):             # decode_tune apply JSON: rows per rule set
        ev['rows'] = ev['rows'][DT.key(rules)] if rules else ev['rows'][DT.key(DT.RAW)]
    root = Path(a.root) / a.split / 'clips'
    info = {}
    for c in sorted(root.glob('c*')):
        if (c / 'easy_state.json').is_file() or (c / 'state.json').is_file():
            try:
                info[c.name] = len(json.loads((c / 'labels/labels.json').read_text())['ships'])
            except Exception:  # noqa: BLE001
                pass
    sample = pick(ev['rows'], info)
    dst = Path(a.serve) / run_name
    dst.mkdir(parents=True, exist_ok=True)
    (Path(a.serve) / 'unreal_v2.html').write_text(PAGE, encoding='utf-8')
    out_clips = []
    TRC = [(255, 79, 216), (120, 200, 255), (255, 160, 90), (170, 255, 130)]
    for cname, why in sample:
        cdir = root / cname
        ec = I.EasyClip(cdir)
        lab = TG.Labels(cdir)
        if rules:
            zc = np.load(Path(a.cache) / a.split / (cname + '.npz'))
            dets = [[d for d in DT.blobs(zc['mask'][k], zc['heat'][k], ec, rules['close_px']) if d['npx'] >= rules['min_px'] and d['heat'] >= rules['heat_min']] for k in range(ec.nf)]
        else:
            with torch.no_grad():
                dets, _ = EM.detect_clip(model, cdir, dev, decoder='mask')
        fd = [[dict(e=d['e'], n=d['n'], ve=0.0, vn=0.0, pos_sd=10.0, vel_var=(16.0, 16.0), score=float(d['score'])) for d in dets[k] if d['score'] >= 0.3] for k in range(ec.nf)]
        tracks = EV.TRK.run(fd, high=0.3, low=0.1)
        res = EV.evaluate_clip(cdir, dets, score_thr=0.3, track=True, grid=(ec.x0, ec.y0, ec.pix, ec.n, ec.n))
        # optical background: orthorectified satellite pan, on the SAR grid
        om = None
        if (cdir / 'optical/ortho_meta.json').is_file():
            om = json.loads((cdir / 'optical/ortho_meta.json').read_text()).get('orthorect')
        sun = None
        try:
            sun = json.loads((cdir / 'scenario.json').read_text())['geometry'].get('sun_elevation_deg')
        except Exception:  # noqa: BLE001
            pass
        # view window: everything of interest plus a margin (whole scene for empty clips)
        pts = []
        tru = json.loads((cdir / 'truth/truth.json').read_text())['ships']
        for s, t in zip(lab.ships, tru):
            for k in (0, ec.nf - 1):
                pts += s['frames'][k]['footprint_enu_m']
                pts += t['frames'][k]['signature_window']['corners_enu_m']
        for k in range(ec.nf):
            pts += [[d['e'], d['n']] for d in dets[k] if d.get('npx', 0) >= 30]
        if pts:
            P = np.array(pts)[:, :2]
            c0 = (P.min(0) + P.max(0)) / 2
            half = max(float((P.max(0) - P.min(0)).max()) / 2 + 80.0, 250.0)
        else:
            c0, half = np.array([ec.x0 + ec.n * ec.pix / 2, ec.y0 - ec.n * ec.pix / 2]), ec.n * ec.pix / 2
        cc, rr = (c0[0] - ec.x0) / ec.pix, (ec.y0 - c0[1]) / ec.pix
        hp = int(half / ec.pix)
        r0, r1, c0p, c1p = int(max(rr - hp, 0)), int(min(rr + hp, ec.n)), int(max(cc - hp, 0)), int(min(cc + hp, ec.n))
        S = 640
        sub = cname
        (dst / 'unreal' / sub).mkdir(parents=True, exist_ok=True)

        def to_xy(e, n):
            return ((e - ec.x0) / ec.pix - c0p) * S / (c1p - c0p), ((ec.y0 - n) / ec.pix - r0) * S / (r1 - r0)
        times, per_frame = [], []
        opt_ok = False
        for k in range(ec.nf):
            t = float(ec.times[k])
            z1, _ = ec.frames([k], 'cpu', window=(r0, r1, c0p, c1p))
            db = 10 * np.log10((z1[0].real ** 2 + z1[0].imag ** 2).numpy() + 1e-12)
            sea = float(np.median(db))
            sar = np.clip((db - (sea - 6)) / 34.0, 0, 1) * 255
            opt = None
            if om is not None:
                fr = int(round(t * 10 / 5) * 5)
                p = cdir / 'optical/orthorect' / ('%06d.png' % fr)
                if p.is_file():
                    o = np.asarray(Image.open(p)).astype(np.float32)
                    off_c = int(round((ec.x0 - om['center_e_m']) / om['gsd_m'] + (om['px'] - 1) / 2))
                    off_r = int(round((om['center_n_m'] - ec.y0) / om['gsd_m'] + (om['px'] - 1) / 2))
                    full = np.zeros((ec.n, ec.n), np.float32)
                    rs, cs = max(off_r, 0), max(off_c, 0)
                    hh, ww = min(om['px'] - rs, ec.n - max(-off_r, 0)), min(om['px'] - cs, ec.n - max(-off_c, 0))
                    full[max(-off_r, 0):max(-off_r, 0) + hh, max(-off_c, 0):max(-off_c, 0) + ww] = o[rs:rs + hh, cs:cs + ww]
                    crop = full[r0:r1, c0p:c1p]
                    v = crop[crop > 0]
                    if len(v) > 100 and np.percentile(v, 99.9) > np.percentile(v, 1) + 5:
                        lo, hi = np.percentile(v, [0.5, 99.9])
                        opt = np.clip((crop - lo) / (hi - lo), 0, 1) ** 0.7 * 255
                        opt_ok = True
            ships = lab.frame(k)

            def base(img):
                return Image.fromarray(np.stack([img] * 3, -1).astype(np.uint8)).resize((S, S), Image.BILINEAR)

            def outlines(pil):
                dr = ImageDraw.Draw(pil)
                for s in ships:
                    xy = [to_xy(e, n) for e, n in s['poly']]
                    dr.line(xy + [xy[0]], fill=(60, 255, 90), width=2)
                return pil
            p_sar = outlines(base(sar))
            bg = opt if opt is not None else sar * 0.6
            p_opt = outlines(base(bg))
            # prediction: mask (orange), detections, tracks so far
            pm = np.zeros((ec.n, ec.n), bool)
            for d in dets[k]:
                if d.get('mask') is not None:
                    mr, mc, m = d['mask']
                    pm[mr:mr + m.shape[0], mc:mc + m.shape[1]] |= m
            pmc = np.asarray(Image.fromarray((pm[r0:r1, c0p:c1p] * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)) / 255.0
            arr = np.asarray(base(bg)).astype(np.float32)
            arr = arr * (1 - 0.75 * pmc[..., None]) + np.array((255, 190, 40), np.float32) * 0.75 * pmc[..., None]
            p_prd = outlines(Image.fromarray(arr.astype(np.uint8)))
            dr = ImageDraw.Draw(p_prd)
            for ti, (tid, h) in enumerate(sorted(tracks.items())):
                xy = [to_xy(h[j][0], h[j][1]) for j in sorted(h) if j <= k]
                if len(xy) >= 2:
                    dr.line(xy, fill=TRC[ti % len(TRC)], width=2)
            nd = 0
            for d in dets[k]:
                if d['score'] >= 0.3 and d.get('npx', 0) >= 8:
                    x, y = to_xy(d['e'], d['n'])
                    dr.line([(x - 8, y), (x + 8, y)], fill=(0, 229, 255), width=2)
                    dr.line([(x, y - 8), (x, y + 8)], fill=(0, 229, 255), width=2)
                    nd += 1
            for nm, pil in (('sar', p_sar), ('opt', p_opt), ('pred', p_prd)):
                pil.save(dst / 'unreal' / sub / ('f%02d_%s.jpg' % (k, nm)), quality=88)
            rk = [r for r in res['rows'] if r['frame'] == k]
            times.append(t)
            per_frame.append('%d detection%s; ' % (nd, '' if nd == 1 else 's') + ('; '.join('%s %s' % (r['ship'].replace('ship_', 'ship '), ('%.1f m' % r['err_m']) if r['matched'] else 'not matched') for r in rk) or 'no ships'))
        errs = [r['err_m'] for r in res['rows'] if r['matched']]
        note = '%d ship%s · %s · placement median %s · ships tracked %s of %d · false tracks %s · sun elevation %s deg' % (
            info[cname], '' if info[cname] == 1 else 's', ', '.join('%s %.0f m' % (s['model'], s['length_m']) for s in lab.ships) or 'empty',
            ('%.1f m' % np.median(errs)) if errs else 'n/a', res.get('ships_tracked', 0), info[cname], res.get('false_tracks', 0), ('%.0f' % sun) if sun is not None else '?')
        out_clips.append(dict(title='%s / %s: %s' % (a.split, cname, why), note=note, dir='unreal/' + sub, frames=ec.nf, times=times, per_frame=per_frame,
                              opt_caption=('optical: satellite pan orthorectified on the sea surface (structure above the water leans away from the satellite)' if opt_ok
                                           else 'NO usable optical image for this clip (night or outside the optical frame): dimmed SAR magnitude shown instead')))
        print(time.strftime('%H:%M:%S'), 'rendered', cname, why, flush=True)
    table = json.loads(Path(a.table).read_text()) if a.table and Path(a.table).is_file() else None
    (dst / 'unreal.json').write_text(json.dumps(dict(run=run_name, ckpt=Path(a.ckpt).name, step=ck.get('step'), split=a.split, clips=out_clips, table=table)))
    print('written', dst / 'unreal.json')


if __name__ == '__main__':
    main()
