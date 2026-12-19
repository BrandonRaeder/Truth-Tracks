"""MIT. Unit checks for the wildlife v1 catalogue and preparation priors (no scene files, no Unreal).

Run: .venv/Scripts/python.exe -m pytest tests/test_wildlife_v1.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_wildlife_v1 as W  # noqa: E402
import wildlife_sim_harness as WH  # noqa: E402

CAT = json.loads((ROOT / 'data/wildlife_v1/species_v1.json').read_text(encoding='utf-8'))
TAX = json.loads((ROOT / 'data/labels/labels_v1.json').read_text(encoding='utf-8'))


def region(iso, sub, cont, koppen, lat=40.):
    return dict(iso_a3=iso, subregion=sub, continent=cont, koppen=koppen, latitude=lat, longitude=0.)


def test_catalogue_fields_are_valid():
    classes = {c['name'] for c in TAX['classes']}
    # A model resolves like WH.model_record: imported/baked manifest first, nominal DEFAULTS otherwise.
    known = set(WH.load_models()[0]) | set(WH.DEFAULTS)
    for key, s in CAT['species'].items():
        assert s['label_class'] in classes, key
        assert s['behaviour'] in WH.BEHAVIOUR or s['behaviour'] == 'leash_dog', key
        for h in s.get('habitat', {}):
            assert h in W.HABITATS, (key, h)
        assert s['model'] in known, key
        if s.get('fallback_model'):
            assert s['fallback_model'] in known, key
        for v in (s.get('regional_weight') or {}):
            assert v.split(':')[0] in ('country', 'subregion', 'continent'), (key, v)


def test_ranges_are_regional_priors():
    aus = region('AUS', 'Australia and New Zealand', 'Oceania', 'BSh')
    ken = region('KEN', 'Eastern Africa', 'Africa', 'Aw', lat=-1.3)
    bra = region('BRA', 'South America', 'South America', 'Aw', lat=-22.)
    nor_svalbard = region('NOR', 'Northern Europe', 'Europe', 'ET', lat=78.)
    usa = region('USA', 'Northern America', 'North America', 'Dfa')
    sp = CAT['species']
    assert W.in_range(sp['kangaroo'], aus)[0] and not W.in_range(sp['kangaroo'], usa)[0]
    assert W.in_range(sp['zebra'], ken)[0] and W.in_range(sp['elephant'], ken)[0] and not W.in_range(sp['zebra'], usa)[0]
    assert not W.in_range(sp['crow'], bra)[0] and W.in_range(sp['crow'], usa)[0]         # Corvus absent from South America
    assert W.in_range(sp['reindeer'], nor_svalbard)[0] and not W.in_range(sp['reindeer'], usa)[0]   # USA Dfa climate excluded
    assert not W.in_range(sp['camel'], usa)[0] and W.in_range(sp['camel'], region('SAU', 'Western Asia', 'Asia', 'BWh'))[0]
    assert W.in_range(sp['water_buffalo'], region('IDN', 'South-Eastern Asia', 'Asia', 'Af'))[0]
    assert W.model_for(sp['cattle'], region('IND', 'Southern Asia', 'Asia', 'Aw'))[0] == 'cattle_zebu'
    assert W.model_for(sp['cattle'], usa)[0] == 'cattle'


def test_regional_lookup_order():
    m = {'country:IND': 1., 'subregion:Southern Asia': 2., 'continent:Asia': 3., 'default': 4.}
    assert W.regional(m, region('IND', 'Southern Asia', 'Asia', 'Aw')) == 1.
    assert W.regional(m, region('PAK', 'Southern Asia', 'Asia', 'BWh')) == 2.
    assert W.regional(m, region('JPN', 'Eastern Asia', 'Asia', 'Cfa')) == 3.
    assert W.regional(m, region('FRA', 'Western Europe', 'Europe', 'Cfb')) == 4.


def test_suitability_respects_hard_layers():
    class G:
        cell = 1.; W = 40; H = 40
    hab = np.full((40, 40), W.H['pasture'], np.uint8); hab[:, :10] = W.H['building']; hab[:, 30:] = W.H['carriageway']
    L = dict(hab=hab, g=G, edge=np.zeros((40, 40), bool), flags=np.zeros((40, 40), np.uint8), urban=np.zeros((40, 40), np.float32))
    s = W.suitability(CAT['species']['cattle'], L)
    assert s[:, :10].max() == 0 and s[:, 30:].max() == 0 and s[:, 15:25].min() > .9


def test_activity_factors():
    clim = dict(coldest_month_c=-12.)
    r = dict(latitude=60.)
    assert WH.activity_factor('diurnal', 12, 40, 172, r, clim) > .95 and WH.activity_factor('diurnal', 0, -20, 172, r, clim) < .1
    assert WH.activity_factor('crepuscular', 6, 2, 172, r, clim) > WH.activity_factor('crepuscular', 12, 40, 172, r, clim)
    assert WH.activity_factor('livestock', 12, 10, 15, r, clim) < .2 and WH.activity_factor('livestock', 12, 40, 172, r, clim) == 1.
    assert WH.seasonal('absent_frozen', 15, r, clim) == 0. and WH.seasonal('absent_frozen', 172, r, clim) == 1.


def test_catalogue_variants_match_baked_models():
    """Every variant name in the catalogue exists as a colour tile of the species' model (when the bake manifest exists)."""
    man = ROOT / 'Saved/AssetStaging/wildlife_v1/bake_manifest.json'
    if not man.is_file():
        return
    models = json.loads(man.read_text())['models']
    for key, s in CAT['species'].items():
        m = models.get(s['model']) or models.get(s.get('fallback_model'))
        if not m:
            continue
        tiles = set(m['base_color']['variants'])
        names = set(s.get('variants', {})) | {n for v in (s.get('regional_variants') or {}).values() for n in v}
        zebu = models.get((s.get('zebu_model') or {}).get('model'))
        if zebu:
            tiles |= set(zebu['base_color']['variants'])
        assert names <= tiles, (key, names - tiles)
