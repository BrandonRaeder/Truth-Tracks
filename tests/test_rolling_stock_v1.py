"""MIT. Rolling stock v1 (tools/rolling_stock_v1.py, tools/rolling_stock_geom_v1.py): geometry, consists, TIF1 v3 records."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import rolling_stock_v1 as R  # noqa: E402
import rolling_stock_geom_v1 as G  # noqa: E402


class Tr:
    def __init__(self, tags, kind='rail', elec=None, L=2000., gauge=1.435):
        self.tags = tags; self.kind = kind; self.tram = kind == 'tram'; self.elec = elec; self.s = np.array([0., L]); self.gauge = gauge


def prof(tags, kind='rail', elec=None, americas=True, platforms=False):
    return R.route_profile(dict(tracks=[Tr(tags, kind, elec)]), americas, platforms)


def test_bodies_sized():
    for name in R.BODY:
        m, mt = R.build(name)
        lo, hi = m.bounds()
        assert 0 < mt['bogie_half'] < mt['pitch'] / 2 and hi[0] - lo[0] < mt['pitch'] + 1.5, name
        assert 2.2 < hi[1] - lo[1] < 3.7 and 1.2 < hi[2] < 6.5 and lo[2] > -.01, name
        assert set(m.s) <= set(G.SLOTS), name


def test_shell_outward():
    m = G.RSMesh()
    sec = G.Section(2.9, 4.0, 1.0, 1.7, 3.1)
    G.shell(m, 20., sec, G.EndSpec('cab', Lp=1., rake=20, ws=dict(y=1.1, z0=2.0, z1=3.0, frame=.05, inset=.03)), G.EndSpec('flat'), [])
    v = np.asarray(m.v); vol = 0.
    for f in m.f:                                       # divergence theorem: a closed outward shell has positive volume
        for k in range(1, len(f) - 1):
            vol += np.dot(v[f[0]], np.cross(v[f[k]], v[f[k + 1]])) / 6
    assert 150 < vol < 20 * 2.9 * 3.0


def test_families_from_tags():
    rng = np.random.default_rng(1)
    assert R.consist(prof({}, 'tram', 'contact_line'), rng)['kind'] == 'tram'
    assert R.consist(prof({}, 'subway', 'rail'), rng)['kind'] == 'metro'
    assert R.consist(prof({}, 'light_rail', 'contact_line'), rng)['kind'] == 'lrv'
    fr = R.consist(prof({'usage': 'industrial'}), rng)
    assert fr['kind'] == 'freight' and fr['cars'][0]['part'] == 'rs_loco_hood_na' and len(fr['cars']) >= 20
    eu = R.consist(prof({'usage': 'freight'}, elec='contact_line', americas=False), rng)
    assert eu['cars'][0]['part'] == 'rs_loco_electric'
    hs = [R.consist(prof({'highspeed': 'yes', 'usage': 'main'}, elec='contact_line', americas=False, platforms=True), np.random.default_rng(k))['kind']
          for k in range(40)]
    assert 'hs' in hs and 'emu' in hs


def test_realise_attachments_and_pantographs():
    pr = prof({'usage': 'main'}, elec='contact_line', americas=False, platforms=True)
    rng = np.random.default_rng(3)
    liv = R.LIVERY['commuter_eu'][0]
    c = dict(kind='emu', cars=[dict(part='rs_emu_cab_eu', flipped=False, livery=liv, role='car'), dict(part='rs_emu_mid_eu', flipped=False, livery=liv, role='car'),
                               dict(part='rs_emu_cab_eu', flipped=True, livery=liv, role='car')])
    recs = R.realise(c, pr, rng)
    assert recs[0]['cd'][11] > 0 and recs[0]['cd'][12] == 0          # leading cab: head lamps
    assert recs[-1]['cd'][12] > 0 and recs[-1]['cd'][11] == 0        # trailing (reversed) cab: tail lamps
    ws = [a for a in recs[1]['att'] if a['mode'] == 2]
    assert len(ws) == 4 and all(abs(a['p'][2] - a['r']) < 1e-9 for a in ws)
    heads = [a for a in recs[1]['att'] if a['part'] == 'rs_panto_head']
    assert heads and abs(heads[0]['p'][2] + .135 - (R.CONTACT_WIRE_M - .006)) < 1e-6
    for a in recs[1]['att']:
        assert len(a['cd']) == R.NCD and abs(np.linalg.norm(a['q']) - 1) < 1e-6


def test_panto_ik_lengths():
    for target in (5.5, 4.9):
        P = G.panto_pose(4.0, target)
        k = np.array(P['knee']); p0 = np.array(P['pivot']); h = np.array(P['head'])
        assert abs(np.linalg.norm(k - p0) - 1.72) < 1e-6 and abs(np.linalg.norm(h - k) - 1.82) < 1e-6
        assert abs(math.atan2(*(k - p0)[::-1]) - P['lower']) < 1e-9


def test_tif1_v3_round_trip(tmp_path):
    import infrastructure_v1 as I
    from infrastructure_kit_v1 import KIT
    pr = prof({'usage': 'industrial'}, americas=True)
    rng = np.random.default_rng(5); c = R.consist(pr, rng); recs = R.realise(c, pr, rng)
    out = I.Out()
    P = np.column_stack([np.linspace(0, 1000, 11), np.zeros(11), np.zeros(11)])
    tr = dict(id='train_00', route=0, cars=[r['part'] for r in recs], lens=[r['pitch'] for r in recs], cols=[r['rgb'] for r in recs], rs=recs,
              s=np.linspace(0, 100, 5), v=np.ones(5))
    out.trains = dict(trains=[tr], routes=[dict(P=P)], times=np.arange(5) * .1, dt=.1)
    parts = list(KIT) + R.part_names()
    out.write(tmp_path / 'x.bin', parts)
    d = I.read_tif1(tmp_path / 'x.bin')
    assert d['version'] == 3 and len(d['trains'][0]['cars']) == len(recs)
    car = d['trains'][0]['cars'][3][-1]
    assert len(car['att']) == len(recs[3]['att']) and parts[car['att'][0]['part']] == recs[3]['att'][0]['part']
