"""MIT. Regional crowd appearance priors (crowds v3): stature, body mass (BMI -> girth), skin-tone and hair-colour mixtures
for a WGS84 point. Generic: country from tools/country_lookup_v1.py (Natural Earth, public domain); nothing is scene-specific.

Published statistics (country level, where available):
  * Adult mean height by country and sex: NCD Risk Factor Collaboration (NCD-RisC), "A century of trends in adult human
    height", eLife 2016;5:e13410 (open access, CC BY 4.0). Birth cohort 1996 (age 18 in 2014) for adults, birth cohort 1950
    for the elderly class (minus 2 cm age-related loss of stature).
  * Adult BMI distribution by country and sex (prevalence in 7 BMI bands, latest year): NCD-RisC, Nature 2026 (BMI
    age-standardised country estimates, ncdrisc.org downloads). Body girth of an agent = sqrt(BMI / 22.5), clamped.
  Only derived per-country numbers are stored (data/crowd_v3/population_stats_v1.json, with source URLs and SHA-256 of the
  downloaded files); `--build` refreshes them.
Coarse priors (no open per-country source exists):
  * Skin tone (continuous index 0 very light .. 1 very dark, mapped to linear RGB in the runtime) and natural hair colour are
    broad per-UN-subregion mixtures (data/crowd_v3/appearance_priors_v1.json), documented there as priors, each mixture wide
    and multi-component, plus a global admixture share for visitors/migration. They describe distributions, never a type.
Within-population stature SD: 7.0 cm men, 6.5 cm women (typical of national anthropometric surveys; documented prior).

Usage: .venv/Scripts/python.exe tools/regional_appearance_v1.py [--build [--files height.csv bmi.csv]] [lat lon ...]
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
STATS = ROOT / 'data/crowd_v3/population_stats_v1.json'
PRIORS = ROOT / 'data/crowd_v3/appearance_priors_v1.json'
HEIGHT_URL = 'https://www.ncdrisc.org/downloads/height/NCD_RisC_eLife_2016_height_age18_countries.csv'
BMI_URL = 'https://www.ncdrisc.org/downloads/bmi-2026/adult/NCD_RisC_Nature_2026_BMI_age_standardised_country.csv'
BMI_BANDS = [[15.5, 18.5], [18.5, 20.], [20., 25.], [25., 30.], [30., 35.], [35., 40.], [40., 46.]]
BMI_COLS = ['Prevalence of BMI<18.5 kg/m² (underweight)', 'Prevalence of BMI 18.5 kg/m² to <20 kg/m²', 'Prevalence of BMI 20 kg/m² to <25 kg/m²',
            'Prevalence of BMI 25 kg/m² to <30 kg/m²', 'Prevalence of BMI 30 kg/m² to <35 kg/m²', 'Prevalence of BMI 35 kg/m² to <40 kg/m²',
            'Prevalence of BMI >=40 kg/m² (morbid obesity)']


def _fetch(url, max_bytes=64 * 1024**2):
    from download_cache import fetch_bytes
    last = None
    for attempt in range(20):  # the host intermittently answers 421 (SNI mismatch) on reused front-ends
        try: return fetch_bytes(url, max_bytes=max_bytes)[0]
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e: last = e; time.sleep(1.5)
    raise SystemExit(f'cannot fetch {url}: {last}')


def build(files=None):
    # files: local copies of exactly these URLs (e.g. fetched with curl when urllib is reset by the host); hashes are recorded.
    h, b = (Path(files[0]).read_bytes(), Path(files[1]).read_bytes()) if files else (_fetch(HEIGHT_URL), _fetch(BMI_URL))
    stats = {}
    for r in csv.DictReader(io.StringIO(h.decode('utf-8-sig'))):
        y = int(r['Year of birth'])
        if y not in (1950, 1996): continue
        d = stats.setdefault(r['ISO'], dict(name=r['Country'])); d.setdefault('height_cm', {})[f"{'men' if r['Sex'] == 'Men' else 'women'}_{y}"] = round(float(r['Mean height (cm)']), 2)
    latest = {}
    rows = list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
    for r in rows:
        iso = r['ISO']; y = int(r['Year'])
        if iso in stats or len(iso) == 3: latest[iso] = max(latest.get(iso, 0), y)
    for r in rows:
        iso = r['ISO']; y = int(r['Year'])
        if y != latest.get(iso) or iso not in stats: continue
        p = [max(0., float(r[c])) for c in BMI_COLS]; s = sum(p) or 1
        stats[iso].setdefault('bmi', dict(year=y))['men' if r['Sex'] == 'Men' else 'women'] = [round(x / s, 4) for x in p]
    import statistics
    ref = dict(height_cm={k: round(statistics.median(v['height_cm'][k] for v in stats.values() if k in v.get('height_cm', {})), 2)
                          for k in ('men_1996', 'women_1996', 'men_1950', 'women_1950')},
               bmi={sx: [round(statistics.median(v['bmi'][sx][i] for v in stats.values() if 'bmi' in v), 4) for i in range(7)] for sx in ('men', 'women')})
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(dict(
        schema_version=1, model='population_stats_v1',
        sources=dict(height=dict(title='NCD-RisC (2016) A century of trends in adult human height. eLife 5:e13410', doi='10.7554/eLife.13410', license='CC BY 4.0 (open-access article; NCD Risk Factor Collaboration)',
                                 url=HEIGHT_URL, sha256=hashlib.sha256(h).hexdigest(), used='mean height (cm) of birth cohorts 1996 (adults) and 1950 (elderly)'),
                     bmi=dict(title='NCD-RisC (2026) adult BMI, age-standardised country estimates (Nature 2026)', license='published open data; attribution NCD Risk Factor Collaboration',
                              url=BMI_URL, sha256=hashlib.sha256(b).hexdigest(), used='prevalence of 7 BMI bands, latest year, per sex', bands_kg_m2=BMI_BANDS)),
        global_reference=dict(ref, note='median over countries (used only outside any country estimate)'), countries=stats), indent=0, ensure_ascii=False) + '\n', encoding='utf-8')
    print('countries', len(stats), 'with bmi', sum('bmi' in v for v in stats.values()))


def appearance_for(lat, lon):
    """Appearance block for the crowd file (all numbers the runtime samples from) or None outside any country."""
    from country_lookup_v1 import country_info
    info = country_info(lat, lon)
    stats = json.loads(STATS.read_text(encoding='utf-8')); pri = json.loads(PRIORS.read_text(encoding='utf-8'))
    iso = info['iso_a3'] if info else None; sub = info['subregion'] if info else None
    c = stats['countries'].get(iso) if iso else None
    region = pri['subregions'].get(sub) or pri['subregions'][pri['fallback']]
    hc = (c or {}).get('height_cm') or {}
    def h(key, fallback): return hc.get(key, fallback)
    g = stats['global_reference']
    height = dict(adult_female=[h('women_1996', g['height_cm']['women_1996']), pri['stature_sd_cm']['women']],
                  adult_male=[h('men_1996', g['height_cm']['men_1996']), pri['stature_sd_cm']['men']],
                  elderly_female=[h('women_1950', g['height_cm']['women_1950']) - pri['elderly_stature_loss_cm'], pri['stature_sd_cm']['women']],
                  elderly_male=[h('men_1950', g['height_cm']['men_1950']) - pri['elderly_stature_loss_cm'], pri['stature_sd_cm']['men']])
    bmi = (c or {}).get('bmi') or g['bmi']
    # Skin / hair mixture: region components + global admixture share (components of all regions, population-weighted).
    comps = [dict(x, weight=x['weight'] * (1 - pri['global_admixture'])) for x in region['components']]
    glob = pri['global_mix']; tot = sum(x['weight'] for x in glob)
    comps += [dict(x, weight=x['weight'] / tot * pri['global_admixture']) for x in glob]
    return dict(model='regional_appearance_v1', country=dict(iso_a3=iso, name=info['name'] if info else None, subregion=sub, method=info['method'] if info else None),
                stature_cm=height, stature_source='NCD-RisC 2016 country means' if hc else 'global reference (no country estimate)',
                bmi_bands_kg_m2=BMI_BANDS, bmi=dict(women=bmi['women'], men=bmi['men'], year=bmi.get('year')), bmi_source='NCD-RisC country BMI bands' if (c or {}).get('bmi') else 'global reference',
                girth_model='v4 assets: BMI -> morph weight on the heavy-body VAT (bake shape calibration), residual width 0.9-1.12; v3 assets: girth = clamp(sqrt(BMI / 22.5), 0.88, 1.22) applied to the baked average-weight bodies (width and depth)',
                skin_hair_components=[dict(weight=round(x['weight'], 5), skin=x['skin'], skin_sd=x['skin_sd'], hair=x['hair']) for x in comps],
                hair_classes=pri['hair_classes'], skin_index='0 very light .. 1 very dark (linear RGB anchors in TruthCrowdSim.cpp)',
                skin_hair_source=f"coarse UN-subregion prior '{sub or pri['fallback']}' + {pri['global_admixture']:.0%} global admixture ({PRIORS.relative_to(ROOT).as_posix()})",
                sources=dict(stats=STATS.relative_to(ROOT).as_posix(), stats_sha256=hashlib.sha256(STATS.read_bytes()).hexdigest(),
                             priors=PRIORS.relative_to(ROOT).as_posix(), priors_sha256=hashlib.sha256(PRIORS.read_bytes()).hexdigest()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--build', action='store_true'); ap.add_argument('--files', nargs=2); ap.add_argument('coords', nargs='*', type=float)
    a = ap.parse_args()
    if a.build: build(a.files)
    for i in range(0, len(a.coords) - 1, 2): print(json.dumps(appearance_for(a.coords[i], a.coords[i + 1]))[:1500])
