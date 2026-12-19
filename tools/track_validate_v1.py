"""Round-trip validation of TruthTracks track products (tools/track_export_v1.py output).

    .venv/Scripts/python.exe tools/track_validate_v1.py <run_dir>/tracks_v1 [--report out.json]

STANAG 4676: reconstructed-schema check (stanag4676_v1.validate) + XSD validation with the JDK (tools/XsdValidate.java,
when `java` is on PATH) + TrackPoint round trip against the CSV. KLV: every ST 0601 / ST 0903 packet is re-decoded
(key, BER length, checksum) and compared with the values that were written (field quantisation tolerances);
STANAG 4609 MPEG-TS: PMT carries the 'KLVA' registration, KLV PES demuxed with our parser AND extracted by ffmpeg
(-map 0:d) must equal the sidecar bytes, ffprobe must list h264 + klv streams. CoT / GeoJSON / CSV / MOT / KITTI /
COCO: syntax, ranges, counts and cross-references.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import misb_klv_v1 as klv  # noqa: E402
import stanag4676_v1 as s4676  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _java_xsd(xsd, files):
    java = shutil.which('java')
    if not java:
        return {'ran': False, 'reason': 'java not on PATH'}
    r = subprocess.run([java, str(ROOT / 'tools/XsdValidate.java'), str(xsd)] + [str(f) for f in files],
                       capture_output=True, text=True, timeout=600)
    res = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
    return {'ran': True, 'valid': r.returncode == 0 and len(res) == len(files), 'files': res,
            'stderr': r.stderr[-500:] if r.returncode and not res else ''}


def check_stanag(out, summary):
    res = {}
    xsd = out / 'stanag4676_reconstructed_v0_14.xsd'
    files = [p for p in (out / 'stanag4676_gt.xml', out / 'sensor/stanag4676_sensor.xml') if p.exists()]
    for p in files:
        ok, errors, stats = s4676.validate(p)
        res[p.name] = {'schema_table_valid': ok, 'errors': errors[:10], 'stats': stats}
    if files and xsd.exists():
        res['xsd_jdk'] = _java_xsd(xsd, files)
    gt_csv = out / 'tracks_gt_wgs84.csv'
    if (out / 'stanag4676_gt.xml').exists() and gt_csv.exists():
        pts = s4676.read_points(out / 'stanag4676_gt.xml')
        rows = list(csv.DictReader(open(gt_csv, encoding='utf-8')))
        n_xml = sum(len(v) for v in pts.values())
        worst = 0.0
        by = {}
        for r in rows:
            by.setdefault(r['track_number'], []).append(r)
        for num, plist in pts.items():
            for (tm, lat, lon, el, sp, co), r in zip(plist, by.get(num, [])):
                worst = max(worst, abs(lat - float(r['latitude_deg'])), abs(lon - float(r['longitude_deg'])))
        res['roundtrip_vs_csv'] = {'xml_points': n_xml, 'csv_rows': len(rows), 'max_latlon_diff_deg': worst,
                                   'ok': n_xml == len(rows) and worst < 1e-8}
    ok = all(v.get('schema_table_valid', True) for v in res.values() if isinstance(v, dict)) and \
        res.get('xsd_jdk', {}).get('valid', True) is not False and res.get('roundtrip_vs_csv', {}).get('ok', True)
    return ok, res


def check_klv(out):
    st_ok, vectors = klv.selftest()
    res = {'codec_test_vectors': {'passed': st_ok, 'n': len(vectors), 'failed': [v[0] for v in vectors if not v[1]]}}
    kdir = out / 'klv'
    if not (kdir / 'st0601.klv').exists():
        return True, {'skipped': 'no klv'}
    data = (kdir / 'st0601.klv').read_bytes()
    written = [json.loads(line) for line in open(kdir / 'st0601_written.jsonl', encoding='utf-8')]
    pk = klv.split_packets(data)
    bad, vm_bad, n_targets = [], 0, 0
    for (key, packet, _), w in zip(pk, written):
        kind, d = klv.decode_packet(packet)
        bad += [(w['frame'],) + b for b in klv.compare_0601(w['values'], d)]
        got = [(t['target_id'], t['top_left_rc'], t['bottom_right_rc']) for t in d['vmti']['targets']]
        width = d['vmti']['width']
        want = [(tid, (b[1], b[0]), (b[3], b[2])) for tid, b in w['vmti_targets']]
        vm_bad += int(got != [(a, tuple(b), tuple(c)) for a, b, c in want])
        n_targets += len(got)
        if d.get('security', {}).get('classification_code') != 1:
            bad.append((w['frame'], 'security', 'UNCLASSIFIED', d.get('security')))
    res['st0601'] = {'packets': len(pk), 'written': len(written), 'field_mismatches': bad[:10], 'n_mismatches': len(bad),
                     'vmti_nested_frames_mismatch': vm_bad, 'vmti_targets': n_targets}
    vm = klv.split_packets((kdir / 'st0903_vmti.klv').read_bytes())
    for _, packet, _ in vm:
        klv.decode_packet(packet)
    res['st0903_standalone'] = {'packets': len(vm)}
    ok = st_ok and len(pk) == len(written) and not bad and vm_bad == 0 and len(vm) == len(written)
    sens = out / 'sensor/st0903_vmti_sensor.klv'
    if sens.exists():
        sp = klv.split_packets(sens.read_bytes())
        nt = sum(len(klv.decode_packet(p)[1]['targets']) for _, p, _ in sp)
        res['st0903_sensor'] = {'packets': len(sp), 'targets': nt}
    ts = kdir / 'stanag4609.ts'
    if ts.exists():
        tsb = ts.read_bytes()
        dem = klv.demux_klv(tsb)
        same = b''.join(p for _, p in dem) == data
        res['mpegts'] = {'klv_pes': len(dem), 'bytes_equal_sidecar': same,
                         'pts_monotonic': all(dem[i][0] < dem[i + 1][0] for i in range(len(dem) - 1))}
        ok &= same
        ffprobe, ffmpeg = shutil.which('ffprobe'), shutil.which('ffmpeg')
        if ffprobe:
            r = subprocess.run([ffprobe, '-v', 'error', '-show_entries', 'stream=index,codec_type,codec_name,codec_tag_string,nb_read_packets',
                                '-count_packets', '-of', 'json', str(ts)], capture_output=True, text=True)
            streams = json.loads(r.stdout or '{}').get('streams', [])
            res['mpegts']['ffprobe_streams'] = streams
            have = {(s.get('codec_type'), s.get('codec_name')) for s in streams}
            ok &= ('video', 'h264') in have and ('data', 'klv') in have
        if ffmpeg:
            tmp = kdir / '_ffmpeg_extract.klv'
            r = subprocess.run([ffmpeg, '-y', '-v', 'error', '-i', str(ts), '-map', '0:d', '-c', 'copy', '-f', 'data', str(tmp)],
                               capture_output=True, text=True)
            ext = tmp.read_bytes() if tmp.exists() else b''
            res['mpegts']['ffmpeg_extract_equal'] = ext == data
            res['mpegts']['ffmpeg_extract_bytes'] = len(ext)
            if tmp.exists():
                tmp.unlink()
            ok &= ext == data
    return ok, res


def check_cot(path):
    n, bad = 0, []
    for line in open(path, encoding='utf-8'):
        n += 1
        try:
            e = ET.fromstring(line)
            assert e.tag == 'event' and e.get('version') == '2.0'
            for a in ('uid', 'type', 'how', 'time', 'start', 'stale'):
                assert e.get(a), a
            p = e.find('point')
            lat, lon = float(p.get('lat')), float(p.get('lon'))
            assert -90 <= lat <= 90 and -180 <= lon <= 180
            for a in ('hae', 'ce', 'le'):
                float(p.get(a))
            assert e.find('detail') is not None
        except Exception as error:
            if len(bad) < 5:
                bad.append('line %d: %r' % (n, error))
    return not bad, {'events': n, 'errors': bad}


def check_geojson(path):
    d = json.loads(Path(path).read_text())
    bad = []
    npts = 0
    for f in d['features']:
        g = f['geometry']
        coords = g['coordinates'] if g['type'] == 'LineString' else [g['coordinates']]
        npts += len(coords)
        if len(coords) != len(f['properties']['times_utc']):
            bad.append('feature %s: %d coords vs %d times' % (f['id'], len(coords), len(f['properties']['times_utc'])))
        if any(not (-180 <= c[0] <= 180 and -90 <= c[1] <= 90) for c in coords):
            bad.append('feature %s: coordinate out of range' % f['id'])
    return not bad, {'features': len(d['features']), 'points': npts, 'errors': bad[:5]}


def check_tables(out, summary):
    res, ok = {}, True
    W = H = None
    coco = out / 'coco_video.json'
    if coco.exists():
        c = json.loads(coco.read_text())
        W, H = c['videos'][0]['width'], c['videos'][0]['height']
        imgs = {i['id'] for i in c['images']}
        cats = {k['id'] for k in c['categories']}
        bad = [a['id'] for a in c['annotations'] if a['image_id'] not in imgs or a['category_id'] not in cats]
        res['coco'] = {'images': len(imgs), 'annotations': len(c['annotations']), 'tracks': len({a['track_id'] for a in c['annotations']}),
                       'bad_refs': len(bad)}
        ok &= not bad
    mot = out / 'mot/gt/gt.txt'
    if mot.exists():
        rows = list(csv.reader(open(mot)))
        bad = [r for r in rows if len(r) != 9 or float(r[4]) <= 0 or float(r[5]) <= 0 or
               (W and (float(r[2]) < 0 or float(r[3]) < 0 or float(r[2]) + float(r[4]) > W + 1 or float(r[3]) + float(r[5]) > H + 1))]
        res['mot'] = {'rows': len(rows), 'ids': len({r[1] for r in rows}), 'bad_rows': len(bad)}
        ok &= not bad
    kit = out / 'kitti_tracking.txt'
    if kit.exists():
        rows = [l.split() for l in open(kit)]
        types = {'Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist', 'Tram', 'Misc', 'DontCare'}
        bad = [r for r in rows if len(r) != 17 or r[2] not in types or float(r[8]) < float(r[6]) or float(r[15]) <= 0]
        res['kitti'] = {'rows': len(rows), 'bad_rows': len(bad)}
        ok &= not bad
    for tag in ('gt', 'sensor'):
        p = out / ('tracks_%s_wgs84.csv' % tag) if tag == 'gt' else out / 'sensor/tracks_sensor_wgs84.csv'
        if p.exists():
            rows = list(csv.DictReader(open(p, encoding='utf-8')))
            bad = [r for r in rows if not (-90 <= float(r['latitude_deg']) <= 90 and -180 <= float(r['longitude_deg']) <= 180)]
            res['csv_' + tag] = {'rows': len(rows), 'bad': len(bad)}
            ok &= not bad
    sm = out / 'sensor/mot_sensor.txt'
    if sm.exists():
        rows = list(csv.reader(open(sm)))
        res['mot_sensor'] = {'rows': len(rows), 'bad_rows': sum(1 for r in rows if len(r) != 10)}
        ok &= res['mot_sensor']['bad_rows'] == 0
    if 'gt_points' in summary.get('counts', {}) and 'csv_gt' in res:
        ok &= res['csv_gt']['rows'] == summary['counts']['gt_points']
    return ok, res


def validate_products(out, summary=None):
    out = Path(out)
    summary = summary or json.loads((out / 'index.json').read_text())
    report, passed = {}, True
    for name, fn in (('stanag4676', lambda: check_stanag(out, summary)), ('klv', lambda: check_klv(out)),
                     ('tables', lambda: check_tables(out, summary))):
        try:
            ok, r = fn()
        except Exception as error:  # a crash is a failed check, recorded
            ok, r = False, {'exception': '%s: %s' % (type(error).__name__, error)}
        report[name] = dict(r, passed=ok)
        passed &= ok
    for p in (out / 'cot_gt.cot', out / 'sensor/cot_sensor.cot'):
        if p.exists():
            ok, r = check_cot(p)
            report[p.name] = dict(r, passed=ok)
            passed &= ok
    for p in (out / 'tracks_gt.geojson', out / 'sensor/tracks_sensor.geojson'):
        if p.exists():
            ok, r = check_geojson(p)
            report[p.name] = dict(r, passed=ok)
            passed &= ok
    report['passed'] = passed
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('products', type=Path, help='<run>/tracks_v1')
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    r = validate_products(a.products)
    text = json.dumps(r, indent=1, default=str)
    if a.report:
        a.report.write_text(text)
    print(text[:6000])
    sys.exit(0 if r['passed'] else 1)


if __name__ == '__main__':
    main()
