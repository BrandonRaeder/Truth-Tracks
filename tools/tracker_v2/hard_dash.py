"""MIT. Side process for a running tracker_v2 run on the realistic set: mask performance on the DIFFICULT validation cases.
Display only: reads checkpoints, never writes into the run, low priority, small GPU batches (one 640 px crop per ship-frame).

 * hard rows: clips chosen by a fixed rule from labels / truth / metadata (never from a model score), rendered zoomed on the ship so a
   20 m boat is visible: centre heat over channel-1 magnitude, ground truth, predicted mask + detections, relocated power;
 * per-group curves over training time (mask IoU, ship-frames found, placement median) on a fixed subset of val ships, two frames each,
   with reference checkpoints (prototype, 45-minute check) evaluated the same way;
 * everything is kept per checkpoint step under <serve>/<run>/hard/, so the page can scrub over checkpoints.

    python hard_dash.py --run $TT_WORK_ROOT/Runs/real_dual_v1/P3v2_real_long --refs "prototype (no retraining)=<ckpt>,45-minute check=<ckpt>"
Page: http://127.0.0.1:8765/hard_v2.html?run=<run name>
NOTE: numbers here come from one crop centred on each ship (not the tiled full-frame inference of the final scoring), two frames per
ship, so they are a health signal for the hard groups, not the headline scores.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CROP = 640
FRAMES = (4, 14)
GROUPS = ['boats 15-40 m', 'medium 40-100 m', 'large 100-200 m', 'very large > 200 m', 'anchored < 1 m/s', 'fast > 9 m/s', 'higher noise']


def ship_table(root, split):
    rows = []
    for c in sorted((Path(root) / split / 'clips').glob('c*')):
        if not (c / 'sar/ch1.npy').is_file():
            continue
        lab = json.loads((c / 'labels/labels.json').read_text())
        tru = json.loads((c / 'truth/truth.json').read_text())
        st = json.loads((c / 'state.json').read_text())
        st = st.get('real', st) if 'mean_sigma0_db' not in st else st
        meta = json.loads((c / 'sar/sar_meta.json').read_text())
        nesz = meta['radar'].get('nesz_db')
        s0 = st.get('mean_sigma0_db')
        if s0 is None:                      # ocean_mesh_v1 keeps it under synthesis
            s0 = (st.get('synthesis') or tru.get('synthesis') or {}).get('mean_sigma0_db')
        for i, (L_, T_) in enumerate(zip(lab['ships'], tru['ships'])):
            f, t = L_['frames'][9], T_['frames'][9]
            rows.append(dict(split=split, clip=c.name, dir=str(c), idx=i, id=L_['id'], model=L_['model'], L=float(L_['length_m']), speed=float(np.hypot(*f['velocity_enu_mps'][:2])),
                             shift=float(np.hypot(*t['shift_en_m'])), margin=float(np.nanmedian(T_['detectability']['margin_db'])), nesz=nesz, sigma0=s0,
                             ignore=bool(L_.get('ignore')), n=len(lab['ships']), centre=f['centre_enu_m'][:2]))
    return rows


def pick_hard(rows, extra_rows):
    """fixed rule; every pick is (row, why). Never uses a model output."""
    ok = [r for r in rows if not r['ignore']]
    picks, used = [], set()

    def add(r, why):
        if r is not None and (r['split'], r['clip'], r['id']) not in used:
            used.add((r['split'], r['clip'], r['id']))
            picks.append((r, why))
    boats = sorted([r for r in ok if r['L'] < 40], key=lambda r: (r['L'], r['clip']))
    if boats:
        add(boats[0], 'smallest kept boat in val')
        add(boats[len(boats) // 2], 'boat of typical size (median length of the boats in val)')
    add(max(ok, key=lambda r: r['L']), 'largest hull in val')
    car = [r for r in ok if 'Nimitz' in r['model']]
    if car:
        add(car[0], 'aircraft carrier (first in val)')
    add(max(ok, key=lambda r: r['speed']), 'fastest ship in val')
    add(max(ok, key=lambda r: r['shift']), 'largest signature shift in val')
    add(min(ok, key=lambda r: r['speed']), 'anchored / drifting ship (lowest speed in val)')
    rough = max(ok, key=lambda r: r['sigma0'])
    add(min([r for r in ok if r['clip'] == rough['clip'] or r['sigma0'] == rough['sigma0']], key=lambda r: r['margin']), 'roughest sea in val (highest clutter), its weakest ship')
    noisy = max(ok, key=lambda r: r['nesz'] - r['sigma0'])
    add(min([r for r in ok if r['nesz'] - r['sigma0'] == noisy['nesz'] - noisy['sigma0']], key=lambda r: r['margin']), 'calm sea with high noise (noise furthest above the clutter), its weakest ship')
    add(min(ok, key=lambda r: r['margin']), 'lowest detection margin among kept ships in val')
    crowd = max(ok, key=lambda r: (r['n'], -int(r['clip'][1:])))
    add(min([r for r in ok if r['clip'] == crowd['clip']], key=lambda r: r['L']), 'most ships in one clip, its smallest ship')
    best = None
    for a in ok:
        if a['L'] >= 200:
            for b in ok:
                if b['clip'] == a['clip'] and b['L'] < 100:
                    d = math.hypot(a['centre'][0] - b['centre'][0], a['centre'][1] - b['centre'][1])
                    if best is None or d < best[0]:
                        best = (d, b)
    if best:
        add(best[1], 'small ship closest to a very large one (%.0f m apart)' % best[0])
    ig = [r for r in extra_rows if r['ignore']]
    if ig:
        add(ig[0], 'ship marked IGNORE (failed the detectability audit; not scored, shown for information; from %s)' % ig[0]['split'])
    return picks


def group_of(r):
    g = []
    g.append('boats 15-40 m' if r['L'] < 40 else 'medium 40-100 m' if r['L'] < 100 else 'large 100-200 m' if r['L'] < 200 else 'very large > 200 m')
    if r['speed'] < 1:
        g.append('anchored < 1 m/s')
    if r['speed'] > 9:
        g.append('fast > 9 m/s')
    if r['nesz'] is not None and r['nesz'] > -21.0:
        g.append('higher noise')
    return g


def metric_subset(rows):
    """fixed subset of val ships for the curves: every boat, anchored and fast ship; the first 15 very large, 12 medium and 12 large"""
    ok = [r for r in rows if not r['ignore']]
    sel, cnt = [], dict(m=0, l=0, v=0)
    for r in ok:
        if r['L'] < 40 or r['speed'] < 1 or r['speed'] > 9:
            sel.append(r)
        elif r['L'] >= 200 and cnt['v'] < 15:
            cnt['v'] += 1
            sel.append(r)
        elif 40 <= r['L'] < 100 and cnt['m'] < 12:
            cnt['m'] += 1
            sel.append(r)
        elif 100 <= r['L'] < 200 and cnt['l'] < 12:
            cnt['l'] += 1
            sel.append(r)
    return sel


class Runner:
    def __init__(self, dev='cuda'):
        import torch
        import inputs as I
        import train as TR
        import targets as TG
        from model import P3v2
        self.torch, self.I, self.TR, self.TG, self.P3v2, self.dev = torch, I, TR, TG, P3v2, dev
        self.ec, self.lab = {}, {}

    def load(self, ckpt):
        torch = self.torch
        ck = torch.load(ckpt, map_location=self.dev)
        self.I.set_input_set(ck.get('inputs', 'base'))
        import model as _M; _M.set_arch(ck.get('arch', 'P3'))
        m = self.P3v2(self.I.GROUP_SLICES).to(self.dev)
        m.load_state_dict(ck['model'])
        m.stem.off = set(ck.get('off', []))
        m.eval()
        return m, int(ck.get('step', 0)), float(ck.get('minutes', 0.0))

    def clip(self, d):
        if d not in self.ec:
            self.ec[d] = self.I.EasyClip(Path(d))
            self.lab[d] = self.TG.Labels(Path(d))
        return self.ec[d], self.lab[d]

    def run(self, model, jobs, want_products=False, pause=0.0):
        """jobs: list of (row, frame). One 640 px crop centred on the ship per job; frames of a clip share the loaded data.
        Returns list of dict(err, hit, iou, matched, mp, hp, prod..., window, ships)."""
        torch, I, TG = self.torch, self.I, self.TG
        by = {}
        for j, (r, f) in enumerate(jobs):
            by.setdefault((r['dir'], f), []).append(j)
        out = [None] * len(jobs)
        for (d, f), idxs in by.items():
            ec, lab = self.clip(d)
            T = 6
            t0 = int(np.clip(f - T // 2, 0, ec.nf - T))
            fr = list(range(t0, t0 + T))
            with torch.no_grad():
                z1, z2 = ec.frames(fr, self.dev)
                geo = ec.geometry(fr, self.dev)
                sea = I.sea_level_db(z1)
                gvec = torch.from_numpy(ec.geom_vector()).to(self.dev)
                ships = lab.frame(f)
                for j in idxs:
                    r = jobs[j][0]
                    s = ships[r['idx']]
                    cc, rr = (s['centre'][0] - ec.x0) / ec.pix, (ec.y0 - s['centre'][1]) / ec.pix
                    c0 = int(np.clip(round(cc - CROP / 2), 0, ec.n - CROP))
                    r0 = int(np.clip(round(rr - CROP / 2), 0, ec.n - CROP))
                    win = (r0, r0 + CROP, c0, c0 + CROP)
                    x, _ = I.classical_products(z1, z2, geo, sea_db=sea, window=win)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        o = model(x, geo['times'], gvec, [f - t0])
                    mp = torch.sigmoid(o[0, 0].float()).cpu().numpy()
                    hp = torch.sigmoid(o[0, 3].float()).cpu().numpy()
                    gm = TG.instance_mask([s], ec.x0, ec.y0, ec.pix, ec.n, ec.n, win) > 0
                    from scipy import ndimage as ndi
                    lbl, nl = ndi.label(mp >= 0.5)
                    best = None
                    dets = []
                    for b, sl in enumerate(ndi.find_objects(lbl), 1):
                        m = lbl[sl] == b
                        if m.sum() < 8:
                            continue
                        w = mp[sl] * m
                        ri, ci = np.nonzero(m)
                        rc = (ri * w[m]).sum() / w[m].sum() + sl[0].start
                        cq = (ci * w[m]).sum() / w[m].sum() + sl[1].start
                        e, n_ = ec.x0 + (cq + c0) * ec.pix, ec.y0 - (rc + r0) * ec.pix
                        dd = float(np.hypot(e - s['centre'][0], n_ - s['centre'][1]))
                        dets.append((cq, rc, int(m.sum())))
                        if best is None or dd < best[0]:
                            best = (dd, b)
                    res = dict(matched=bool(best and best[0] <= 150.0), hit=False, err=None, iou=None, window=win, n_dets=len(dets))
                    if res['matched']:
                        pm = lbl == best[1]
                        res.update(err=best[0], hit=bool(best[0] <= max(10.0, 0.25 * s['length'])), iou=float((pm & gm).sum() / max((pm | gm).sum(), 1)))
                    if want_products:
                        xc = x[f - t0].float().cpu().numpy()
                        res.update(mp=mp, hp=hp, gm=gm, dets=dets, mag=xc[I.CHANNELS.index('mag_db')] * 10.0, rel=xc[I.CHANNELS.index('reloc_pow')],
                                   others=TG.instance_mask([q for q in ships if q['idx'] != r['idx']], ec.x0, ec.y0, ec.pix, ec.n, ec.n, win) > 0,
                                   cen=((s['centre'][0] - ec.x0) / ec.pix - c0, (ec.y0 - s['centre'][1]) / ec.pix - r0))
                    out[j] = res
                    del x, o
                del z1, z2
            if pause:
                time.sleep(pause)
        return out


def summarise(jobs, res):
    g = {k: [] for k in GROUPS + ['all in subset']}
    for (r, f), q in zip(jobs, res):
        for k in group_of(r) + ['all in subset']:
            g[k].append((r, q))
    out = {}
    for k, v in g.items():
        if not v:
            continue
        e = [q['err'] for _, q in v if q['matched']]
        iou = [q['iou'] for _, q in v if q['hit']]
        out[k] = dict(ships=len({(r['clip'], r['id']) for r, _ in v}), ship_frames=len(v), found=float(np.mean([q['hit'] for _, q in v])),
                      place_med=float(np.median(e)) if e else None, iou=float(np.mean(iou)) if iou else 0.0,
                      iou_all=float(np.mean([q['iou'] if q['hit'] else 0.0 for _, q in v])))
    return out


def render(r, q, why, path):
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    pix = 0.75
    half = int(np.clip(max(110.0, 0.9 * r['L'] + 60.0) / pix, 120, CROP // 2))
    cx, cy = q['cen']
    c0, r0 = int(np.clip(round(cx) - half, 0, CROP - 2 * half)), int(np.clip(round(cy) - half, 0, CROP - 2 * half))
    sl = (slice(r0, r0 + 2 * half), slice(c0, c0 + 2 * half))
    S = 360
    g = np.clip((q['mag'][sl] + 6.0) / 34.0, 0, 1) * 255
    gt, oth, mp, hp, rel = q['gm'][sl], q['others'][sl], q['mp'][sl], q['hp'][sl], q['rel'][sl]
    it = max(1, int(round(half / 180)))
    outline = (ndi.binary_dilation(gt, iterations=2 * it) & ~ndi.binary_dilation(gt, iterations=it)) | (ndi.binary_dilation(oth, iterations=2 * it) & ~ndi.binary_dilation(oth, iterations=it))

    def rgb(layers, marks=False):
        im = np.stack([g, g, g], -1).astype(np.float32) * 0.6
        for m_, col, al in layers:
            a_ = m_.astype(np.float32)[..., None] * al
            im = im * (1 - a_) + np.array(col, np.float32)[None, None] * a_
        pil = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((S, S), Image.NEAREST if half < 150 else Image.BILINEAR)
        if marks:
            dr = ImageDraw.Draw(pil)
            k = S / (2 * half)
            for (dc, dr_, npx) in q['dets']:
                x, y = (dc - c0) * k, (dr_ - r0) * k
                if 0 <= x < S and 0 <= y < S:
                    dr.line([(x - 8, y), (x + 8, y)], fill=(0, 229, 255), width=2)
                    dr.line([(x, y - 8), (x, y + 8)], fill=(0, 229, 255), width=2)
        return pil
    hmax = float(q['hp'].max())
    pan = dict(sar=rgb([(np.clip(hp / max(hmax, 0.05), 0, 1), (255, 80, 40), 0.9), (outline, (60, 255, 90), 1.0)]),
               gt=rgb([(gt | oth, (60, 255, 90), 0.85)]),
               pred=rgb([(mp > 0.5, (255, 190, 40), 0.85), (outline, (60, 255, 90), 1.0)], marks=True),
               reloc=rgb([(np.clip(rel / 3.0, 0, 1), (192, 96, 255), 0.95), (outline, (60, 255, 90), 1.0)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    for k, p in pan.items():
        p.save(str(path) + '_%s.jpg' % k, quality=88)
    return dict(view_m=round(2 * half * pix), heat_max=hmax)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Hard cases</title>
<style>:root{--bg:#0f1115;--fg:#e6e6e6;--mu:#9aa3ad;--card:#171a21;--ln:#2a2f3a}@media(prefers-color-scheme:light){:root{--bg:#f6f7f9;--fg:#15171a;--mu:#5d6670;--card:#fff;--ln:#d9dde3}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,Arial;margin:0;padding:16px}h1{font-size:19px;margin:0 0 6px}h2{font-size:15px;margin:22px 0 6px}
.mu{color:var(--mu)}.card{background:var(--card);border:1px solid var(--ln);border-radius:8px;padding:10px;margin:8px 0}table{border-collapse:collapse}td,th{padding:3px 9px;border-bottom:1px solid var(--ln);text-align:right}
td:first-child,th:first-child{text-align:left}.row{display:flex;gap:6px;flex-wrap:wrap}.row img{width:23.5%;min-width:150px;border-radius:4px}.charts{display:flex;gap:10px;flex-wrap:wrap}
canvas{background:var(--card);border:1px solid var(--ln);border-radius:8px}a{color:#6aa9ff}.wrap{overflow-x:auto}</style></head><body>
<h1 id="t">Hard cases</h1><div class="mu" id="sub"></div>
<div class="mu">Links: <a id="l1">training dashboard</a> · <a id="l2">replay of the default sample</a></div>
<h2>Latest checkpoint against the references, by group</h2><div class="card wrap"><table id="tab"></table><div class="mu" id="tabnote"></div></div>
<h2>Per-group curves over training time</h2><div class="mu">Dashed lines: reference checkpoints scored the same way. Legend shows how many ships and ship-frames each curve rests on.</div>
<div class="charts" id="charts"></div>
<h2>Hard rows (fixed rule, zoomed on the ship)</h2>
<div class="card">checkpoint: <input type="range" id="sl" min="0" max="0" value="0" style="width:50%"> <span id="sv"></span>
<div class="mu">Panels: centre heat (red) over channel-1 magnitude with the true footprint outlined (green) · ground truth · predicted mask (orange) with decoded detections (cyan crosses) · relocated power (purple). The view is zoomed; its width is given per row.</div></div>
<div id="rows"></div>
<script>
const run=new URLSearchParams(location.search).get('run')||'P3v2_real_long';const COL=['#6aa9ff','#ffb347','#7bd88f','#ff6b6b','#c792ea','#4dd0e1','#f78fb3'];
document.getElementById('l1').href='dashboard_v2.html?run='+run;document.getElementById('l2').href='replay_v2.html?run='+run;let H=null;
function f(v,d){return (v===null||v===undefined)?'n/a':v.toFixed(d)}
function chart(title,key,dig,ymax){const c=document.createElement('canvas');c.width=520;c.height=300;const x=c.getContext('2d');const cs=getComputedStyle(document.body);
 const fg=cs.getPropertyValue('--fg'),mu=cs.getPropertyValue('--mu'),ln=cs.getPropertyValue('--ln');const steps=Object.keys(H.steps).map(Number).sort((a,b)=>a-b);
 const tm=steps.map(s=>H.steps[s].min);const tmax=Math.max(H.total_min||360,...tm,1);let ym=ymax;if(!ym){ym=1;for(const s of steps)for(const g of H.groups){const v=(H.steps[s].groups[g]||{})[key];if(v>ym)ym=v}
  for(const r in H.refs)for(const g of H.groups){const v=(H.refs[r].groups[g]||{})[key];if(v>ym)ym=v}ym=Math.ceil(ym/5)*5}
 const L=46,R=10,T=26,B=28,W=c.width-L-R,Hh=c.height-T-B;x.fillStyle=fg;x.font='13px system-ui';x.fillText(title,L,16);x.strokeStyle=ln;x.fillStyle=mu;x.font='11px system-ui';
 for(let i=0;i<=5;i++){const y=T+Hh-Hh*i/5;x.beginPath();x.moveTo(L,y);x.lineTo(L+W,y);x.stroke();x.fillText((ym*i/5).toFixed(dig),6,y+4)}
 for(let i=0;i<=6;i++){const xx=L+W*i/6;x.fillText(Math.round(tmax*i/6)+' min',xx-12,c.height-8)}
 H.groups.forEach((g,gi)=>{x.strokeStyle=COL[gi%COL.length];x.fillStyle=COL[gi%COL.length];x.lineWidth=2;x.setLineDash([]);x.beginPath();let st=false;
  steps.forEach((s,i)=>{const v=(H.steps[s].groups[g]||{})[key];if(v===null||v===undefined)return;const xx=L+W*tm[i]/tmax,yy=T+Hh-Hh*Math.min(v,ym)/ym;if(!st){x.moveTo(xx,yy);st=true}else x.lineTo(xx,yy);});x.stroke();
  steps.forEach((s,i)=>{const v=(H.steps[s].groups[g]||{})[key];if(v===null||v===undefined)return;x.beginPath();x.arc(L+W*tm[i]/tmax,T+Hh-Hh*Math.min(v,ym)/ym,3,0,7);x.fill()});
  let ri=0;for(const r in H.refs){const v=(H.refs[r].groups[g]||{})[key];if(v!==null&&v!==undefined){x.setLineDash(ri?[2,4]:[7,4]);x.lineWidth=1;const yy=T+Hh-Hh*Math.min(v,ym)/ym;x.beginPath();x.moveTo(L,yy);x.lineTo(L+W,yy);x.stroke()}ri++}});
 x.setLineDash([]);return c}
function draw(){document.getElementById('t').textContent='Hard cases: '+H.run;const steps=Object.keys(H.steps).map(Number).sort((a,b)=>a-b);
 document.getElementById('sub').innerHTML='Validation ships of the realistic set, one 640-pixel crop per ship, frames '+H.frames.join(' and ')+'. A health signal for the hard groups (not the headline scoring, which uses full frames and all 19 frames). Updated '+H.updated+'. '+H.subset_note;
 const ch=document.getElementById('charts');ch.innerHTML='';ch.appendChild(chart('Mask IoU on found ships','iou',2,1));ch.appendChild(chart('Share of ship-frames found (centre hit)','found',2,1));ch.appendChild(chart('Placement median (m)','place_med',0,0));
 const lg=document.createElement('div');lg.className='card';lg.innerHTML=H.groups.map((g,i)=>'<span style="color:'+COL[i%COL.length]+'">&#9632;</span> '+g+' <span class="mu">('+((H.subset[g]||{}).ships||0)+' ships, '+((H.subset[g]||{}).ship_frames||0)+' ship-frames)</span>').join(' &nbsp; ')+'<br><span class="mu">dashed = '+Object.keys(H.refs).map((r,i)=>r+(i?' (dotted)':' (long dashes)')).join(', ')+'</span>';ch.appendChild(lg);
 const last=steps[steps.length-1];let h='<tr><th>group (ships / ship-frames)</th>';const cols=[...Object.keys(H.refs).map(r=>[r,H.refs[r].groups]),['this run, step '+last+' ('+H.steps[last].min.toFixed(0)+' min)',H.steps[last].groups]];
 for(const c of cols)h+='<th colspan="3">'+c[0]+'</th>';h+='</tr><tr><th></th>'+cols.map(()=>'<th>found</th><th>placement m</th><th>mask IoU</th>').join('')+'</tr>';
 for(const g of H.groups.concat(['all in subset'])){const s=H.subset[g]||{};h+='<tr><td>'+g+' ('+(s.ships||0)+' / '+(s.ship_frames||0)+')</td>';for(const c of cols){const v=c[1][g]||{};h+='<td>'+f(v.found,2)+'</td><td>'+f(v.place_med,1)+'</td><td>'+f(v.iou,2)+'</td>'}h+='</tr>'}
 document.getElementById('tab').innerHTML=h;document.getElementById('tabnote').textContent='found = share of ship-frames with a mask blob centre within max(10 m, 0.25 x length); placement = median distance of the nearest blob; mask IoU on found ship-frames.';
 const sl=document.getElementById('sl');sl.max=steps.length-1;if(!sl.dataset.t){sl.value=steps.length-1}rows()}
function rows(){const steps=Object.keys(H.steps).map(Number).sort((a,b)=>a-b);const s=steps[+document.getElementById('sl').value];const S=H.steps[s];
 document.getElementById('sv').textContent='step '+s+' · '+S.min.toFixed(0)+' training minutes · '+S.ckpt+' · rendered '+S.rendered;let h='';
 H.picks.forEach((p,i)=>{const q=(S.picks||{})[i];if(!q)return;h+='<div class="card"><b>'+p.title+'</b><div class="mu">'+p.caption+'</div><div>'+(q.matched?('nearest blob '+q.err.toFixed(1)+' m from the true centre, '+(q.hit?'FOUND':'not within the hit radius')+', mask IoU '+(q.iou===null?'n/a':q.iou.toFixed(2))):'no mask blob within 150 m')+' · '+q.n_dets+' blob(s) in the crop · max centre heat '+q.heat_max.toFixed(2)+' · view '+q.view_m+' m wide</div><div class="row">'+['sar','gt','pred','reloc'].map(k=>'<img loading="lazy" src="'+run+'/hard/'+s+'/p'+i+'_'+k+'.jpg?t='+S.epoch+'">').join('')+'</div></div>'});
 document.getElementById('rows').innerHTML=h}
document.getElementById('sl').addEventListener('input',e=>{e.target.dataset.t=1;rows()});
async function load(){try{const r=await fetch(run+'/hard/hard.json?t='+Date.now());if(!r.ok)return;H=await r.json();draw()}catch(e){console.log(e)}}
load();setInterval(load,60000);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_real_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--serve', default=str(WORK_ROOT / 'Runs/tracker_overfit'))
    ap.add_argument('--refs', default='', help='comma list name=checkpoint of reference checkpoints')
    ap.add_argument('--every', type=float, default=60)
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        pass
    run = Path(a.run)
    dst = Path(a.serve) / run.name / 'hard'
    dst.mkdir(parents=True, exist_ok=True)
    (Path(a.serve) / 'hard_v2.html').write_text(PAGE, encoding='utf-8')
    rows = ship_table(a.root, a.split)
    extra = [r for sp in ('val_seen', 'test') for r in ship_table(a.root, sp)]
    picks = pick_hard(rows, extra)
    subset = metric_subset(rows)
    jobs = [(r, f) for r in subset for f in FRAMES]
    pick_jobs = [(r, 9) for r, _ in picks]
    R = Runner()
    hp = dst / 'hard.json'
    H = json.loads(hp.read_text()) if hp.is_file() else dict(steps={}, refs={})
    total = 360.0
    try:
        total = float(json.loads((run / 'run.json').read_text())['args']['minutes'])
    except Exception:  # noqa: BLE001
        pass
    H.update(run=run.name, total_min=total, groups=GROUPS, frames=list(FRAMES),
             subset_note='Curves use a fixed subset of %d val ships: every boat, anchored and fast ship, plus the first 15 very large, 12 medium and 12 large ships in clip order.' % len(subset),
             picks=[dict(title='%s / %s / %s: %s' % (r['split'], r['clip'], r['id'].replace('ship_', 'ship '), why),
                         caption='%s, %.0f m long · %.1f m/s · signature shift %.0f m · noise level %.1f dB · sea clutter %.1f dB · detection margin %.0f dB · %d ship%s in the clip%s' % (
                             r['model'], r['L'], r['speed'], r['shift'], r['nesz'], r['sigma0'], r['margin'], r['n'], '' if r['n'] == 1 else 's', ' · MARKED IGNORE' if r['ignore'] else ''))
                   for r, why in picks])
    dummy = summarise(jobs, [dict(matched=False, hit=False, err=None, iou=None)] * len(jobs))
    H['subset'] = {k: dict(ships=v['ships'], ship_frames=v['ship_frames']) for k, v in dummy.items()}
    for item in [x for x in a.refs.split(',') if '=' in x]:
        name, ck = item.split('=', 1)
        if name not in H['refs']:
            m, st, mn = R.load(ck)
            H['refs'][name] = dict(ckpt=ck, step=st, groups=summarise(jobs, R.run(m, jobs, pause=0.05)))
            del m
            print(time.strftime('%H:%M:%S'), 'reference', name, 'done', flush=True)
            H['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
            hp.write_text(json.dumps(H))
    seen = {}
    while True:
        try:
            cks = [p for p in (run / 'best.pt', run / 'last.pt') if p.is_file()]
            cks.sort(key=lambda p: p.stat().st_mtime)
            for p in cks:
                sig = p.stat().st_mtime
                if seen.get(p.name) == sig or time.time() - sig < 20:
                    continue
                t0 = time.time()
                m, st, mn = R.load(p)
                if str(st) not in H['steps']:
                    res = R.run(m, jobs, pause=0.05)
                    pr = R.run(m, pick_jobs, want_products=True, pause=0.05)
                    rec = dict(min=mn, ckpt=p.name, rendered=time.strftime('%H:%M:%S'), epoch=int(time.time()), groups=summarise(jobs, res), picks={})
                    for i, ((r, why), q) in enumerate(zip(picks, pr)):
                        info = render(r, q, why, dst / str(st) / ('p%d' % i))
                        rec['picks'][str(i)] = dict(matched=q['matched'], hit=q['hit'], err=q['err'], iou=q['iou'], n_dets=q['n_dets'], **info)
                    H['steps'][str(st)] = rec
                    H['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
                    hp.write_text(json.dumps(H))
                    print(time.strftime('%H:%M:%S'), 'step', st, '%.0f min' % mn, p.name, 'scored and rendered in %.0f s' % (time.time() - t0), flush=True)
                del m
                R.torch.cuda.empty_cache()
                seen[p.name] = sig
        except Exception as e:  # noqa: BLE001
            import traceback
            print(time.strftime('%H:%M:%S'), 'hard_dash error:', repr(e), traceback.format_exc()[-600:], flush=True)
        if a.once or ((run / 'done.json').is_file() and time.time() - (run / 'done.json').stat().st_mtime > 600):
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
