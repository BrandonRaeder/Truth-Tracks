"""MIT. Python mirror of the native facade opening/room checks (Source/TruthTracks/TruthSceneValidation.h) for quick triage.

Usage: check_facade_bounds_v1.py scene.json [...]  -> prints offending building ids (exit 1 if any)."""
import json, math, sys


def problems(b):
    out = []
    f = b.get('facade_detail'); roof = b.get('roof_detail')
    if not f:
        return out
    ring = (roof or {}).get('wall_ring') or b['footprint']
    if len(f['edges']) != len(ring):
        return ['edge count']
    for i, e in enumerate(f['edges']):
        a, c = ring[i], ring[(i + 1) % len(ring)]
        L = math.hypot(c[0] - a[0], c[1] - a[1]); top = min(a[2], c[2]) if roof else b['height_m']
        rects = []
        for o in e['openings']:
            if not (0 <= o['x0'] <= L and 0 <= o['x1'] <= L and 0 <= o['z0'] <= top and 0 <= o['z1'] <= top):
                out.append(f'edge {i} opening outside'); continue
            if o['x1'] - o['x0'] < .1 or o['z1'] - o['z0'] < .1:
                out.append(f'edge {i} small opening')
            r = o.get('room')
            if r is not None and not (o['kind'] in ('window', 'curtain') and 0 <= r['x0'] <= o['x0'] and o['x1'] <= r['x1'] <= L and 0 <= r['z0'] <= o['z0']
                                      and o['z1'] <= r['z1'] <= top and .1 <= r.get('depth_m', 0) <= 10 and 0 <= r.get('variant', -1) <= 2):
                out.append(f'edge {i} room bounds')
            rects.append((o['x0'], o['x1'], o['z0'], o['z1']))
        rects.sort()
        for j in range(len(rects)):
            for k in range(j + 1, len(rects)):
                if rects[k][0] >= rects[j][1] - 1e-7:
                    break
                if min(rects[j][3], rects[k][3]) > max(rects[j][2], rects[k][2]) + 1e-7:
                    out.append(f'edge {i} overlap')
    return out


bad = 0
for path in sys.argv[1:]:
    s = json.load(open(path, encoding='utf-8'))
    for b in s.get('buildings') or []:
        for item in [b] + list((b.get('massing_v1') or {}).get('parts') or []):
            p = problems(item)
            if p:
                bad += 1; print(path, item['id'], sorted(set(p))[:4])
sys.exit(1 if bad else 0)
