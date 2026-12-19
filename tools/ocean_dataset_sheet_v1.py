"""MIT. Contact sheet + short report for the ocean dataset v1 (tools/ocean_dataset_v1.py ... sheet).

Per finished clip one row: optical middle frame (sensor display image) with the ship 2D label boxes, and the focused
SAR image with the true ship footprints (green) and Doppler-displaced apparent boxes (orange). Writes
<out>/_reports/contact_sheet.jpg and <out>/_reports/report.md (QA, throughput, size, projection to a target size).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def _box(b):
    if b is None:
        return None
    if isinstance(b, dict):
        for ks in (('x0', 'y0', 'x1', 'y1'), ('xmin', 'ymin', 'xmax', 'ymax'), ('left', 'top', 'right', 'bottom')):
            if all(k in b for k in ks):
                return [float(b[k]) for k in ks]
        return None
    if len(b) == 4:
        return [float(x) for x in b]
    return None


def _pts(poly):
    """[[x, y], ...], {'exterior': [...]} or flat [x0, y0, ...] -> list of tuples."""
    if isinstance(poly, dict):
        poly = poly.get('exterior') or []
    if poly and isinstance(poly[0], (int, float)):
        return [(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)]
    return [tuple(q[:2]) for q in poly if isinstance(q, (list, tuple)) and len(q) >= 2]


def _polys(x):
    """Polygon lists in ENU metres from a shape-label field (list of polygons, one polygon, or a dict holding them)."""
    if x is None:
        return []
    if isinstance(x, dict):
        for k in ('exterior', 'polygons_enu', 'polygons', 'enu', 'polygon_enu', 'polygon'):
            if k in x:
                return _polys(x[k])
        return []
    if isinstance(x, list) and x and isinstance(x[0], (list, tuple)) and x[0] and isinstance(x[0][0], (int, float)):
        return [x] if len(x) >= 3 else []
    out = []
    for item in x if isinstance(x, list) else []:
        out += _polys(item)
    return out


def tile(clip_dir, size=560):
    sc = load_json(clip_dir / 'scenario.json')
    lab = load_json(clip_dir / 'labels/labels.json')
    disp = sorted((clip_dir / 'optical/display').glob('*.png'))
    k = len(disp) // 2
    op = Image.open(disp[k]).convert('RGB')   # pan display frame shown as grey RGB for the label colours
    W, H = op.size
    d = ImageDraw.Draw(op)
    for s in lab['ships']:
        fr = s['optical']['frames'][k] if k < len(s['optical']['frames']) else None
        if not fr:
            continue
        b = _box(fr.get('amodal_box')) or _box(fr.get('modal_box'))
        if b:
            col = (0, 255, 0) if fr.get('visible_line_of_sight') else (255, 255, 0)
            d.rectangle(b, outline=col, width=max(2, W // 400))
            d.text((b[0], max(0, b[1] - 14)), s['model'].replace('Ship_', ''), fill=col)
    # shape labels (tools/shape_labels_v1.py): amodal mesh silhouettes (cyan)
    shp = clip_dir / 'ue_run/labels/shapes' / ('%06d.json' % k)
    if shp.is_file():
        sj = load_json(shp)
        for o in sj.get('objects', []):
            for poly in ((o.get('camera') or {}).get('amodal') or {}).get('polygons') or []:
                pts = _pts(poly)
                if len(pts) >= 3:
                    d.polygon(pts, outline=(0, 220, 255), width=max(1, W // 800))
    op = op.resize((size, size))
    sar = np.load(clip_dir / 'sar/image.npy')
    p = 10 * np.log10(np.abs(sar) ** 2 + 1e-30)
    hi = np.percentile(p, 99.7)
    u8 = np.clip((p - (hi - 35)) / 35 * 255, 0, 255).astype(np.uint8)
    sim = Image.fromarray(u8).convert('RGB')
    n = sim.size[0]
    ds = ImageDraw.Draw(sim)
    sl = load_json(clip_dir / 'sar/sar_labels.json')
    for s in sl['ships']:
        ds.polygon([tuple(x) for x in s['footprint_px']], outline=(0, 255, 0), width=max(2, n // 300))
        ds.polygon([tuple(x) for x in s['apparent_footprint_px']], outline=(255, 140, 0), width=max(2, n // 300))
    # shape labels at the frame nearest COA: plan footprint (cyan), SAR layover (magenta), SAR shadow (blue)
    meta = load_json(clip_dir / 'sar/sar_meta.json')['image']
    x0, y0, pm = meta['x_east_m'][0], meta['y_north_m'][0], meta['pixel_m']
    to_px = lambda e, nn: ((e - x0) / pm, (y0 - nn) / pm)
    fr = sorted((clip_dir / 'ue_run/labels/shapes').glob('0*.json'))
    if fr:
        sj = load_json(fr[len(fr) // 2])
        for o in sj.get('objects', []):
            w_ = o.get('world') or {}
            for poly in _polys(w_.get('footprint_enu')):
                ds.polygon([to_px(*q[:2]) for q in poly], outline=(0, 220, 255), width=max(1, n // 600))
            r_ = o.get('radar') or {}
            for key, col in (('sar_layover', (255, 0, 255)), ('sar_shadow', (60, 120, 255))):
                for poly in _polys(r_.get(key)):
                    ds.polygon([to_px(*q[:2]) for q in poly], outline=col, width=max(1, n // 600))
    sim = sim.resize((size, size))
    row = Image.new('RGB', (2 * size + 10, size + 46), (20, 20, 20))
    row.paste(op, (0, 46))
    row.paste(sim, (size + 10, 46))
    g = sc['geometry']
    txt = ('%s  sea %s U10 %.1f m/s Hs~%.1f m | %s sun %.0f deg | cloud %s%s | %d ships\n'
           'graze %.0f squint %+.0f %s %s alt %.0f km | SAR %s %.0f MHz NESZ %.0f dB | QA %s') % (
        sc['clip'], sc['sea']['sea_state_class'], sc['sea']['wind_u10_mps'], sc['sea']['hs_m_jonswap'],
        sc['lighting']['light_class'], g['sun_elevation_deg'], sc['weather']['cloud_preset'],
        ' fog' if sc['weather']['fog'] else '', len(lab['ships']), g['graze_deg'], g['squint_deg'], g['side'], g['node'],
        g['alt_km'], sc['sar']['pol'], sc['sar']['bandwidth_hz'] / 1e6, sc['sar']['nesz_db'],
        'pass' if load_json(clip_dir / 'qa.json')['passed'] else 'FAIL')
    ImageDraw.Draw(row).multiline_text((6, 4), txt, fill=(230, 230, 230))
    return row


def main(out: Path, target_gb=200.0):
    out = Path(out)
    rep = out / '_reports'
    rep.mkdir(parents=True, exist_ok=True)
    recs = {}
    if (out / 'index.jsonl').is_file():
        for line in (out / 'index.jsonl').read_text().splitlines():
            try:
                r = json.loads(line)
                recs[r['clip']] = r
            except Exception:  # noqa: BLE001
                pass
    rows = []
    for cid in sorted(recs):
        try:
            rows.append(tile(out / recs[cid]['dir']))
        except Exception as e:  # noqa: BLE001
            print('tile failed', cid, e)
    if rows:
        cols = 2
        w, h = rows[0].size
        nr = math.ceil(len(rows) / cols)
        sheet = Image.new('RGB', (cols * w + (cols - 1) * 12, nr * h + (nr - 1) * 12), (0, 0, 0))
        for i, r in enumerate(rows):
            sheet.paste(r, ((i % cols) * (w + 12), (i // cols) * (h + 12)))
        sheet.save(rep / 'contact_sheet.jpg', quality=88)
    rs = list(recs.values())
    if not rs:
        print('no finished clips')
        return
    gb = [r['bytes'] / 1e9 for r in rs]
    tim = [r['timing'] for r in rs]
    def mean(key):
        v = [t.get(key) for t in tim if t.get(key) is not None]
        return float(np.mean(v)) if v else float('nan')
    lines = ['# Ocean dataset v1 report', '', 'Clips: %d, QA passed %d / %d, total %.1f GB, %.2f GB / clip.' % (
        len(rs), sum(r['qa_passed'] for r in rs), len(rs), sum(gb), float(np.mean(gb))), '',
             'Mean stage times (s): fleet prep %.0f (CPU, parallel), UE render %.0f, optical post %.0f, SAR %.0f.' % (
                 mean('fleet_s'), mean('render_s'), mean('optical_post_s'), mean('sar_s')), '',
             '| clip | sea | light | cloud | ships | graze | squint | MHz | GB | QA |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rs, key=lambda r: r['clip']):
        lines.append('| %s | %s | %s | %s | %d | %.0f | %+.0f | %.0f | %.2f | %s |' % (
            r['clip'], r['sea_state'], r['light'], r['cloud'] + (' fog' if r['fog'] else ''), len(r['ships']), r['graze_deg'],
            r['squint_deg'], r['bandwidth_mhz'], r['bytes'] / 1e9, 'pass' if r['qa_passed'] else 'FAIL'))
    # ship size-class histogram and per-clip ship counts
    try:
        cat = json.loads((Path(__file__).resolve().parents[1] / 'data/assets/vehicles/fleet_catalog.json').read_text())['models']
        edges, names = [15, 40, 100, 200], ['<15 m', '15-40 m', '40-100 m', '100-200 m', '>200 m']
        hist = {n: 0 for n in names}
        models = {}
        for r in rs:
            for m in r['ships']:
                L = float(cat.get(m, {}).get('length_m', 0))
                hist[names[int(np.searchsorted(edges, L, side='right'))]] += 1
                models[m] = models.get(m, 0) + 1
        lines += ['', '## Ships', '', '| size class | ships |', '|---|---|'] + ['| %s | %d |' % kv for kv in hist.items()]
        lines += ['', 'Per model: ' + ', '.join('%s %d' % (k.replace('Ship_', ''), v) for k, v in sorted(models.items()))]
        lines += ['', '| clip | ships | in optical (mid) | in SAR | in both | speeds m/s |', '|---|---|---|---|---|---|']
        for r in sorted(rs, key=lambda r: r['clip']):
            c = r.get('ship_counts') or {}
            lines.append('| %s | %s | %s | %s | %s | %s |' % (r['clip'], c.get('total', len(r['ships'])), c.get('optical_mid', ''), c.get('sar', ''),
                                                       c.get('both', ''), ', '.join('%.1f' % v for v in r.get('ship_speeds_mps') or [])))
    except Exception as e:  # noqa: BLE001
        lines.append('(ship histogram failed: %s)' % e)
    (rep / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:6]))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
