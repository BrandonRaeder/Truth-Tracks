"""MIT. HTML pages added (as new files) to the training-dashboard folder for tracker_v2 runs: dashboard_v2.html and
replay_v2.html. Display only. Written by dash_bridge.py; the tracker_v1 dashboard files are not modified."""

DASH = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>tracker_v2 live</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--grid:#e4e3df;--accent:#2a78d6}
@media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--card:#232322;--ink:#f0efec;--ink2:#c3c2b7;--grid:#383835;--accent:#3987e5}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:14px 20px 6px;display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline}h1{font-size:18px;margin:0;font-weight:600}
.muted{color:var(--ink2)}a{color:var(--accent)}.bar{height:8px;background:var(--grid);border-radius:4px;overflow:hidden;margin:0 20px 10px}.bar>div{height:100%;background:var(--accent);width:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;padding:0 20px 12px}
.tile{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:8px 10px}.tile .v{font-size:19px;font-weight:600;font-variant-numeric:tabular-nums}.tile .l{font-size:12px;color:var(--ink2)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:12px;padding:0 20px 20px}
.card{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:10px 12px}.card h2{font-size:13px;font-weight:600;margin:0 0 6px;color:var(--ink2)}
.card canvas{width:100%!important;height:230px!important}.wide{grid-column:1/-1}
.pair{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.pair figure{margin:0}.pair img{width:100%;border:1px solid var(--grid);border-radius:6px;display:block}
figcaption{font-size:12px;color:var(--ink2);padding:2px 0}.stale{color:#eb6834}
.leg span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:middle}
</style></head><body><div style="margin:0 0 8px;padding:6px 10px;border:1px solid #6aa9ff;border-radius:6px;display:inline-block"><a id="hardlink" style="color:#6aa9ff;font-weight:600" href="hard_v2.html">Hard cases: masks on the difficult validation ships (boats, carriers, fast, anchored, noisy seas), per-group curves</a></div><script>document.getElementById("hardlink").href="hard_v2.html?run="+(new URLSearchParams(location.search).get("run")||"");</script>
<header><h1 id="h1">tracker_v2 run</h1><span id="state" class="muted">loading…</span><span class="muted" id="updated"></span>
<a id="replay" href="replay_v2.html">replay: masks over time</a><a id="old" href="dashboard.html">v1-style dashboard for this run</a></header>
<div class="bar"><div id="prog"></div></div><div class="tiles" id="tiles"></div>
<div class="grid">
 <div class="card"><h2>Loss terms, train (25-step median) vs training minutes. Vertical lines: the coarse-to-fine loss weight moves to the next cell size (48 → 24 → 12 → 6 → 3 → 0.75 m)</h2><canvas id="cLoss"></canvas></div>
 <div class="card"><h2>Total loss vs step (train, 25-step median). No validation LOSS is computed in tracker_v2; validation is the quick evaluation below</h2><canvas id="cStep"></canvas></div>
 <div class="card"><h2>Quick evaluation (12 val clips × 3 frames): share of ship-frames found. Grey dashed: classical baseline, full val (centre hit 0.74)</h2><canvas id="cFound"></canvas></div>
 <div class="card"><h2>Quick evaluation: placement error, median (m). Grey dashed: classical baseline 19.9 m</h2><canvas id="cPlace"></canvas></div>
 <div class="card"><h2>Quick evaluation: mask IoU with the true footprint</h2><canvas id="cIou"></canvas></div>
 <div class="card"><h2>Quick evaluation: false detections per frame, on ship clips (solid) and on empty clips (dashed)</h2><canvas id="cFalse"></canvas></div>
 <div class="card"><h2>Gradient norm (25-step median) and % of steps clipped (last 25). Clipping = 10 × the running median, a safety net</h2><canvas id="cGrad"></canvas></div>
 <div class="card"><h2>Per-loss-term gradient norm at the shared encoder (sampled every 250 steps, log scale)</h2><canvas id="cHG"></canvas></div>
 <div class="card"><h2>Learning rate</h2><canvas id="cLr"></canvas></div>
 <div class="card"><h2>Step time (s) and input-product time (s) per optimiser step (2 crops)</h2><canvas id="cSys"></canvas></div>
 <div class="card wide"><h2>Ground truth vs prediction, frame 9 of fixed val clips, latest saved checkpoint (EMA weights). These clips have no optical image: the background is the channel-1 SAR magnitude (grey, sea level −6 dB … +28 dB), which shows the DISPLACED signature.
  <span class="leg"><span style="background:#3cff5a"></span>true footprint (label) <span style="background:#ff5028"></span>centre heat (scaled to its maximum) <span style="background:#ffbe28"></span>predicted mask p &gt; 0.5 <span style="background:#00e5ff"></span>decoded detection <span style="background:#c060ff"></span>relocated-power input</span></h2>
  <div id="pairs"></div></div>
</div>
<script>
const RUN = new URLSearchParams(location.search).get('run') || 'P3v2_long';
document.getElementById('h1').textContent = 'Run: ' + RUN; document.title = 'tracker_v2 live: ' + RUN;
document.getElementById('replay').href = 'replay_v2.html?run=' + RUN; document.getElementById('old').href = 'dashboard.html?run=' + RUN;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
Chart.defaults.animation = false; Chart.defaults.font.size = 11;
const COL = {total:'#9c9a94', mask:'#2a78d6', dice:'#6250d6', centre:'#e34948', size:'#1baf7a', dist:'#eda100'};
let STAGES = [];
const stagePlugin = { id:'stages', afterDraw(ch) { if (!ch.$stages) return; const {ctx, chartArea:a, scales:{x}} = ch; ctx.save(); ctx.strokeStyle = '#888'; ctx.setLineDash([3,3]); ctx.lineWidth = 1;
  for (const s of STAGES) { const px = x.getPixelForValue(s.min); if (px > a.left && px < a.right) { ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); ctx.fillStyle = '#888'; ctx.font = '10px system-ui'; ctx.fillText(s.label, px + 2, a.top + 10); } } ctx.restore(); } };
Chart.register(stagePlugin);
function mk(id, sets, xl, extra={}) { const o = { responsive:true, maintainAspectRatio:false, parsing:false, interaction:{mode:'nearest', axis:'x', intersect:false},
  plugins:{ legend:{ labels:{ boxWidth:10, color:css('--ink2') } } },
  scales:{ x:{ type:'linear', title:{display:true, text:xl, color:css('--ink2')}, grid:{color:css('--grid')}, ticks:{color:css('--ink2')} }, y:Object.assign({ grid:{color:css('--grid')}, ticks:{color:css('--ink2')} }, extra.y || {}) } };
  const ch = new Chart(document.getElementById(id), { type:'line', data:{ datasets:sets.map(s => Object.assign({ data:[], borderWidth:2, pointRadius:0, borderColor:s.c, backgroundColor:s.c }, s)) }, options:o }); ch.$stages = !!extra.stages; return ch; }
const cLoss = mk('cLoss', ['total','mask','dice','centre','size','dist'].map(k => ({label:k === 'dist' ? 'distance' : k, c:COL[k]})), 'training minutes', {stages:true, y:{type:'logarithmic'}});
const cStep = mk('cStep', [{label:'total', c:COL.total}], 'step', {y:{type:'logarithmic'}});
const D = [6,4];
const cFound = mk('cFound', [{label:'mask decoder', c:'#eda100', pointRadius:3}, {label:'centre decoder', c:'#e34948', pointRadius:3}, {label:'baseline 0.74', c:'#888', borderDash:D, borderWidth:1}], 'training minutes', {stages:true, y:{min:0, max:1}});
const cPlace = mk('cPlace', [{label:'mask decoder', c:'#eda100', pointRadius:3}, {label:'centre decoder', c:'#e34948', pointRadius:3}, {label:'baseline 19.9 m', c:'#888', borderDash:D, borderWidth:1}], 'training minutes', {stages:true, y:{min:0}});
const cIou = mk('cIou', [{label:'mask IoU', c:'#2a78d6', pointRadius:3}], 'training minutes', {stages:true, y:{min:0, max:1}});
const cFalse = mk('cFalse', [{label:'mask decoder, ship clips', c:'#eda100', pointRadius:3}, {label:'centre decoder, ship clips', c:'#e34948', pointRadius:3}, {label:'mask decoder, empty clips', c:'#eda100', pointRadius:3, borderDash:D}, {label:'centre decoder, empty clips', c:'#e34948', pointRadius:3, borderDash:D}], 'training minutes', {stages:true, y:{min:0}});
const cGrad = mk('cGrad', [{label:'grad norm', c:'#2a78d6'}, {label:'% clipped', c:'#eb6834'}], 'training minutes');
const cHG = mk('cHG', ['mask','dice','centre','size','dist'].map(k => ({label:k === 'dist' ? 'distance' : k, c:COL[k], pointRadius:2})), 'training minutes', {y:{type:'logarithmic'}});
const cLr = mk('cLr', [{label:'lr', c:'#2a78d6'}], 'training minutes');
const cSys = mk('cSys', [{label:'step s', c:'#2a78d6'}, {label:'products s', c:'#1baf7a'}], 'training minutes');
const fmt = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s/3600), m = Math.floor(s%3600/60); return (h ? h + 'h ' : '') + m + 'm'; };
const tile = (l, v) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`;
const J = async p => { const r = await fetch(RUN + '/' + p + '?t=' + Date.now()); if (!r.ok) throw new Error(p + ' ' + r.status); return r.json(); };
async function tick() {
  try {
    const t = await J('v2_train.json'); STAGES = t.stages || [];
    const P = (k) => t.min.map((x, i) => ({x, y: Math.max(1e-4, t[k][i])}));
    ['total','mask','dice','centre','size','dist'].forEach((k, i) => cLoss.data.datasets[i].data = P(k));
    cStep.data.datasets[0].data = t.step.map((x, i) => ({x, y: Math.max(1e-4, t.total[i])}));
    cGrad.data.datasets[0].data = t.min.map((x, i) => ({x, y:t.grad[i]})); cGrad.data.datasets[1].data = t.min.map((x, i) => ({x, y:t.clip_pct[i]}));
    cLr.data.datasets[0].data = t.min.map((x, i) => ({x, y:t.lr[i]}));
    cSys.data.datasets[0].data = t.min.map((x, i) => ({x, y:t.step_s[i]})); cSys.data.datasets[1].data = t.min.map((x, i) => ({x, y:t.prod_s[i]}));
    ['mask','dice','centre','size','dist'].forEach((k, i) => cHG.data.datasets[i].data = (t.gn || []).map(r => ({x:r.min, y:Math.max(1e-5, r[k])})));
    const e = await J('v2_eval.json'); const XM = Math.max(t.min.length ? t.min[t.min.length-1] : 1, 1);
    const E = (dec, k) => e.filter(r => r.decoder === dec && r[k] != null).map(r => ({x:r.min, y:r[k]}));
    cFound.data.datasets[0].data = E('mask','found_frac'); cFound.data.datasets[1].data = E('centre','found_frac'); cFound.data.datasets[2].data = [{x:0,y:0.74},{x:XM,y:0.74}];
    cPlace.data.datasets[0].data = E('mask','place_med'); cPlace.data.datasets[1].data = E('centre','place_med'); cPlace.data.datasets[2].data = [{x:0,y:19.9},{x:XM,y:19.9}];
    cIou.data.datasets[0].data = E('mask','iou');
    cFalse.data.datasets[0].data = E('mask','false_per_frame'); cFalse.data.datasets[1].data = E('centre','false_per_frame');
    cFalse.data.datasets[2].data = E('mask','empty_false_per_frame'); cFalse.data.datasets[3].data = E('centre','empty_false_per_frame');
    [cLoss,cStep,cFound,cPlace,cIou,cFalse,cGrad,cHG,cLr,cSys].forEach(c => c.update());
    const st = await J('status.json'); const age = Date.now()/1000 - st.updated;
    document.getElementById('prog').style.width = (100*st.progress).toFixed(1) + '%';
    document.getElementById('state').innerHTML = st.progress >= 1 ? 'finished' : (age > 900 ? `<span class="stale">no log line for ${fmt(age)} (evaluating, stopped or finished)</span>` : `${(100*st.progress).toFixed(1)} % · ETA ${fmt(st.eta_s)}`);
    document.getElementById('updated').textContent = 'log updated ' + new Date(st.updated*1000).toLocaleTimeString();
    const lm = e.filter(r => r.decoder === 'mask').slice(-1)[0], lc = e.filter(r => r.decoder === 'centre').slice(-1)[0], g = st.gpu || {};
    document.getElementById('tiles').innerHTML = tile('elapsed (train / wall)', fmt(st.train_s) + ' / ' + fmt(st.wall_s)) + tile('step', st.step) + tile('passes over the 420 train clips', st.clip_epochs.toFixed(1)) +
      tile('total loss (25-step median)', t.total.length ? t.total[t.total.length-1].toFixed(3) : '–') +
      tile('found, mask / centre decoder', lm ? `${lm.tp}/${lm.ship_frames} · ${lc ? lc.tp : '–'}/${lm.ship_frames}` : '–') +
      tile('placement median, mask / centre', lm ? `${lm.place_med != null ? lm.place_med.toFixed(1) : '–'} / ${lc && lc.place_med != null ? lc.place_med.toFixed(1) : '–'} m` : '–') +
      tile('mask IoU', lm && lm.iou != null ? lm.iou.toFixed(2) : '–') + tile('false / frame, ship clips (mask)', lm ? lm.false_per_frame.toFixed(2) : '–') +
      tile('false / frame, empty clips', lm ? lm.empty_false_per_frame.toFixed(2) : '–') + tile('lr', st.lr.toExponential(2)) + tile('step time', st.step_s.toFixed(2) + ' s') +
      tile('GPU util / temp', (g.util ?? '–') + ' % / ' + (g.temp_c ?? '–') + ' °C') + tile('last quick eval at', lm ? lm.min.toFixed(0) + ' min' : '–');
    const m = await J('latest_val.json'); const box = document.getElementById('pairs'); let html = '';
    for (const f of m.raw_files) { const p = f.panels, v = '?t=' + m.rendered_epoch;
      html += `<div class="muted" style="font-weight:600;margin-top:10px">${f.clip} · ships found ${f.found}/${f.ships} (mask blobs, centre within max(10 m, 0.25 L)) · ${f.note || ''}</div><div class="pair">` +
        `<figure><figcaption>centre heat over ch1 SAR magnitude (displaced signature), max heat ${f.heat_max}</figcaption><img src="${RUN}/${p.sar}${v}"></figure>` +
        `<figure><figcaption>ground truth footprint at the true position</figcaption><img src="${RUN}/${p.gt}${v}"></figure>` +
        `<figure><figcaption>predicted mask + detections · step ${m.step} · ${(+m.train_min).toFixed(0)} min · rendered ${m.rendered}</figcaption><img src="${RUN}/${p.pred}${v}"></figure>` +
        `<figure><figcaption>relocated-power INPUT (classical product 5), log scale</figcaption><img src="${RUN}/${p.reloc}${v}"></figure></div>`; }
    if (box.dataset.k !== html) { box.innerHTML = html; box.dataset.k = html; }
  } catch (err) { document.getElementById('state').textContent = 'waiting for data… (' + err.message + ')'; }
}
tick(); setInterval(tick, 15000);
</script></body></html>
"""

REPLAY = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>tracker_v2 replay</title>
<style>
body{margin:0;background:#1a1a19;color:#f0efec;font:14px/1.4 system-ui,sans-serif;padding:14px 18px}h1{font-size:18px;margin:0 0 6px}.muted{color:#c3c2b7}a{color:#3987e5}
.ctl{position:sticky;top:0;background:#1a1a19;padding:8px 0;z-index:2;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
input[type=range]{width:min(60vw,700px)}.row{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:4px 0 14px}.row figure{margin:0}
.row img{width:100%;border:1px solid #383835;border-radius:6px;display:block}figcaption{font-size:12px;color:#c3c2b7;padding:2px 0}button{font:inherit;padding:2px 10px}
</style></head><body><div style="margin:0 0 8px;padding:6px 10px;border:1px solid #6aa9ff;border-radius:6px;display:inline-block"><a id="hardlink" style="color:#6aa9ff;font-weight:600" href="hard_v2.html">Hard cases: masks on the difficult validation ships (boats, carriers, fast, anchored, noisy seas), per-group curves</a></div><script>document.getElementById("hardlink").href="hard_v2.html?run="+(new URLSearchParams(location.search).get("run")||"");</script>
<h1 id="t">Replay</h1>
<div class="muted">Predicted mask over training time for fixed val clips (frame 9, EMA weights). One snapshot per saved checkpoint. Background: channel-1 SAR magnitude. Green outline: true footprint. Orange: predicted mask p &gt; 0.5. Cyan cross: decoded detection. <a id="back" href="dashboard_v2.html">live dashboard</a></div>
<div class="ctl"><button id="play">play</button><input type="range" id="sl" min="0" max="0" value="0"><b id="lab"></b></div><div id="rows"></div>
<script>
const run = new URLSearchParams(location.search).get('run') || 'P3v2_long';
document.getElementById('back').href = 'dashboard_v2.html?run=' + run; document.getElementById('t').textContent = 'Replay: ' + run;
let H = null, steps = [], timer = null; const rowEls = {}; const sl = document.getElementById('sl');
function draw() { if (!H || !steps.length) return; const s = steps[+sl.value]; const info = H.steps[String(s)] || {};
  document.getElementById('lab').textContent = 'step ' + s + (info.min != null ? ' · ' + (+info.min).toFixed(0) + ' training-min' : '') + '  (' + (+sl.value + 1) + ' of ' + steps.length + ')';
  // rows are built once per clip and only their images / captions are swapped, so the page keeps its height and scroll position
  const rows = document.getElementById('rows');
  for (const [clip, d] of Object.entries(H.clips)) { const p = d[String(s)]; let el = rowEls[clip];
    if (!el) { el = document.createElement('div'); el.innerHTML = '<div><b></b> <span class="muted"></span></div><div class="row">' +
        '<figure><figcaption>centre heat over ch1 magnitude</figcaption><img></figure><figure><figcaption>ground truth</figcaption><img></figure>' +
        '<figure><figcaption class="pc">predicted mask + detections</figcaption><img></figure><figure><figcaption>relocated-power input</figcaption><img></figure></div>';
      el.querySelector('b').textContent = clip; rows.appendChild(el); rowEls[clip] = el; }
    if (!p) { el.style.visibility = 'hidden'; continue; }
    el.style.visibility = ''; el.querySelector('span').textContent = p.note || '';
    el.querySelector('.pc').textContent = 'predicted mask + detections' + (p.found != null ? ' · found ' + p.found + '/' + p.ships : '');
    const im = el.querySelectorAll('img'); [p.sar, p.gt, p.pred, p.reloc].forEach((f, i) => { const u = run + '/' + f; if (im[i].getAttribute('src') !== u) im[i].src = u; }); } }
async function load() { try { const r = await fetch(run + '/history.json?t=' + Date.now()); if (!r.ok) return; H = await r.json();
  const ns = Object.keys(H.steps).map(Number).sort((a, b) => a - b); const atEnd = +sl.value >= steps.length - 1; steps = ns; sl.max = Math.max(0, steps.length - 1); if (atEnd) sl.value = sl.max; draw(); } catch (e) {} }
sl.addEventListener('input', draw);
document.getElementById('play').addEventListener('click', () => { if (timer) { clearInterval(timer); timer = null; document.getElementById('play').textContent = 'play'; return; }
  document.getElementById('play').textContent = 'stop'; if (+sl.value >= steps.length - 1) sl.value = 0; timer = setInterval(() => { if (+sl.value >= steps.length - 1) { clearInterval(timer); timer = null; document.getElementById('play').textContent = 'play'; return; } sl.value = +sl.value + 1; draw(); }, 900); });
load(); setInterval(load, 30000);
</script></body></html>
"""
