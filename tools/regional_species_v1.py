"""MIT. Regional tree species v1: which regional proxy trees belong at a place, and the proxy meshes themselves.

Hand-off for tools/canopy_trees_v1.py (not wired in here). Proxies: Mediterranean cypress, stone pine, eucalyptus
(tools/generate_regional_trees_v1_blender.py, CanopyV1 copies by tools/author_regional_trees_v1.py) and the existing
BiomeV1 olive. Data: data/assets/vegetation_regional_v1/regional_species_v1.json (written by
tools/run_regional_trees_v1.py --species-table from the UE-measured bounds + RULES below).

API
  proxies() -> {key: dict(mesh, source_mesh, native=(height_m, crown_diameter_m), leaf_texture, kind, species, crown_shape)}
      mesh = CanopyV1 Nanite Foliage object path (same material treatment as the other CanopyV1 trees:
      Tint x PerInstanceCustomData[3] shade, [4..6] crown colour, canopy v2 in-crown extinction).
  species_for(lat, lon, biome, koppen, land_use=None, country=None) -> [(key, weight), ...]
      weight = share of ALL trees at that point that should use this proxy (sum <= MAX_TOTAL); the remaining share is
      the caller's own biome palette. [] where no regional species applies. Variants of a species split its share
      equally; pick among them by height with proxies()[key]['native'] if wanted.
      biome  : project biome key (mediterranean, temperate, arid_desert, tropical_savanna, ...)
      koppen : 'Csa'-style code or the 1..30 class index of Beck et al. (2018/2023) Koppen-Geiger maps; None = unknown
      land_use: None, a hint string / iterable of hints (see LAND_USE_ALIASES), or a dict of OSM tags
                (e.g. {'landuse': 'orchard', 'trees': 'olive_trees'} -> olive grove, exclusive olive)
      country: ISO 3166-1 alpha-2; default: tools/country_lookup_v1.country_code(lat, lon) if importable, else unknown
               (then only the climate-based 'planted elsewhere' share applies).
  species_shares(...) -> {species: share} (same inputs, before the split into variants)
Example merge in canopy_trees_v1.py (sketch):
  import regional_species_v1 as rs
  for k, p in rs.proxies().items(): MESH[k] = p['mesh']; NATIVE[k] = p['native']; LEAF_TEXTURE[k] = p['leaf_texture']
  picks = rs.species_for(lat, lon, biome, koppen, land_use)  # draw with h01(tree, 'reg') against cumulative weights
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'data/assets/vegetation_regional_v1/regional_species_v1.json'
MAX_TOTAL = .9
KOPPEN_CODES = ['Af', 'Am', 'Aw', 'BWh', 'BWk', 'BSh', 'BSk', 'Csa', 'Csb', 'Csc', 'Cwa', 'Cwb', 'Cwc', 'Cfa', 'Cfb', 'Cfc',
                'Dsa', 'Dsb', 'Dsc', 'Dsd', 'Dwa', 'Dwb', 'Dwc', 'Dwd', 'Dfa', 'Dfb', 'Dfc', 'Dfd', 'ET', 'EF']
MED_BASIN = ['ES', 'PT', 'FR', 'IT', 'MT', 'SI', 'HR', 'BA', 'ME', 'AL', 'GR', 'MK', 'BG', 'TR', 'CY', 'SY', 'LB', 'IL', 'PS', 'JO',
             'EG', 'LY', 'TN', 'DZ', 'MA', 'MC', 'SM', 'VA', 'GI', 'AD']
MED_CLIMATE_ELSEWHERE = ['US', 'MX', 'CL', 'AR', 'ZA', 'AU', 'NZ', 'IR', 'IQ', 'AF', 'PK', 'UZ', 'TM', 'AZ', 'GE', 'AM', 'UA', 'RU']

# Land-use hint vocabulary (synonyms map to these). OSM tags: landuse/leisure/natural/amenity/highway/trees values.
LAND_USE_ALIASES = {
    'cemetery': ['cemetery', 'grave_yard'], 'roadside': ['roadside', 'road', 'highway', 'street', 'avenue', 'tree_row'],
    'garden': ['garden', 'villa_garden', 'residential', 'yard'], 'park': ['park', 'urban_park', 'recreation_ground'],
    'field_boundary': ['field_boundary', 'hedgerow', 'hedge', 'windbreak', 'farmland', 'vineyard', 'meadow'],
    'coastal_dune': ['coastal_dune', 'dune', 'beach', 'sand', 'coastline', 'coastal'],
    'forest': ['forest', 'wood', 'woodland', 'pine_forest'], 'plantation': ['plantation', 'forestry', 'tree_plantation'],
    'riparian': ['riparian', 'river', 'stream', 'riverbank', 'water', 'wetland', 'creek', 'watercourse'],
    'orchard': ['orchard'], 'olive_grove': ['olive_grove', 'olive_trees', 'olive'], 'scrub': ['scrub', 'heath', 'grassland', 'dry_slope', 'garrigue', 'maquis'],
    'urban': ['urban', 'commercial', 'retail', 'industrial', 'square', 'pedestrian'],
}

# Placement rules per species. share_native: share of all trees in the native / traditional range at an ideal climate;
# share_planted: per-country share where commonly planted; share_elsewhere: share in any other country with a matching
# climate (ornamental planting); koppen: climate suitability factor; biomes: biome factor (missing biome -> 0);
# land_use: multipliers on the share (max over the hints given). All values are documented priors, not inventories.
RULES = {
    'cypress': dict(
        latin="Cupressus sempervirens 'Stricta'", kind='conifer', crown_shape='columnar',
        native=MED_BASIN, share_native=.07, planted={c: .03 for c in MED_CLIMATE_ELSEWHERE}, share_elsewhere=.01,
        koppen={'Csa': 1., 'Csb': .85, 'BSk': .45, 'BSh': .35, 'Cfa': .35, 'Cfb': .12, 'Cwa': .15, 'Dsa': .2, 'Dsb': .1},
        biomes={'mediterranean': 1., 'arid_desert': .4, 'temperate': .4, 'tropical_savanna': .1},
        land_use={'cemetery': 8., 'garden': 3., 'roadside': 2.5, 'field_boundary': 2.5, 'park': 1.5, 'urban': 1.5, 'forest': .3, 'orchard': .2, 'olive_grove': .2, 'plantation': .1, 'coastal_dune': .5, 'riparian': .5},
        notes='Roadsides / drive avenues, cemeteries, villa gardens, field boundaries and windbreaks (Tuscany, Provence, Greece, Turkey, '
              'Levant); rarely in closed forest. Also planted ornamentally in Mediterranean-climate regions worldwide.'),
    'stone_pine': dict(
        latin='Pinus pinea', kind='conifer', crown_shape='umbrella',
        native=MED_BASIN, share_native=.07, planted={'ZA': .02, 'CL': .02, 'AU': .01, 'US': .01, 'AR': .01, 'UY': .02}, share_elsewhere=.005,
        koppen={'Csa': 1., 'Csb': .8, 'BSk': .35, 'BSh': .25, 'Cfa': .3, 'Cfb': .1},
        biomes={'mediterranean': 1., 'temperate': .35, 'arid_desert': .3},
        land_use={'coastal_dune': 6., 'park': 3., 'roadside': 2., 'urban': 1.5, 'forest': 2., 'garden': 1.5, 'scrub': 1.2, 'orchard': .2, 'olive_grove': .1, 'plantation': 2.},
        notes='Coastal dunes and sandy coastal plains (Lazio, Tuscany coast, Andalusia, Portugal, Turkey), parks, avenues (Rome), '
              'pine plantations for pine nuts.'),
    'olive': dict(
        latin='Olea europaea', kind='broadleaf', crown_shape='rounded_gnarled',
        native=MED_BASIN, share_native=.15, planted={'US': .02, 'AU': .03, 'ZA': .02, 'CL': .04, 'AR': .03, 'PE': .02, 'IR': .02, 'SA': .02, 'NZ': .01},
        share_elsewhere=.01,
        koppen={'Csa': 1., 'Csb': .7, 'BSk': .6, 'BSh': .55, 'BWh': .2, 'BWk': .2, 'Cfa': .2},
        biomes={'mediterranean': 1., 'arid_desert': .5, 'temperate': .25},
        land_use={'olive_grove': 'exclusive', 'orchard': 4., 'scrub': 1.8, 'field_boundary': 1.5, 'garden': 1.5, 'urban': .8, 'forest': .4, 'riparian': .3, 'coastal_dune': .3},
        notes='Olive groves (OSM landuse=orchard + trees=olive_trees -> olive only), dry terraced slopes, gardens, village squares.'),
    'eucalyptus': dict(
        latin='Eucalyptus spp. (E. camaldulensis, E. globulus, E. grandis habit)', kind='broadleaf', crown_shape='open_irregular',
        native=['AU'], share_native=.55,
        planted={'PT': .2, 'ES': .1, 'ET': .25, 'ER': .15, 'RW': .12, 'BI': .1, 'KE': .08, 'UG': .06, 'TZ': .05, 'MG': .12, 'ZA': .08, 'ZW': .05,
                 'BR': .1, 'UY': .15, 'AR': .05, 'CL': .1, 'PE': .1, 'BO': .06, 'EC': .06, 'CO': .04, 'IN': .06, 'LK': .04, 'CN': .04,
                 'VN': .03, 'TH': .02, 'LA': .02, 'MA': .05, 'IL': .05, 'TN': .03, 'IT': .02, 'GR': .01, 'US': .02, 'MX': .03, 'PG': .05, 'TL': .1},
        share_elsewhere=.01,
        koppen={'Af': .4, 'Am': .5, 'Aw': .8, 'BWh': .35, 'BWk': .2, 'BSh': .8, 'BSk': .5, 'Csa': 1., 'Csb': 1., 'Cwa': .9, 'Cwb': 1., 'Cfa': .9,
                'Cfb': .8, 'Cfc': .2},
        biomes={'mediterranean': 1., 'tropical_savanna': 1., 'arid_desert': .7, 'temperate': .7, 'tropical_rainforest': .4, 'wetland': .6, 'alpine': .2},
        land_use={'plantation': 4., 'riparian': 4., 'forest': 1.5, 'roadside': 1.5, 'park': 1.2, 'urban': 1., 'orchard': .1, 'olive_grove': .05},
        notes='Native and dominant across Australia (river red gum along watercourses in arid / semi-arid AU; woodland and '
              'forest elsewhere). Widely planted: Iberian (Galicia, Portugal) and Ethiopian highland plantations, Brazil, '
              'Uruguay, South Africa, Indian highlands, California coast, Andes, East African highlands.'),
}
VARIANTS = {'cypress': 'abcd', 'stone_pine': 'abcd', 'eucalyptus': 'abcd', 'olive': 'abcd'}
LEAF_TEXTURE = {'cypress': 'data/assets/vegetation_regional_v1/textures/T_cypress_LeafCard_BaseColor.png',
                'stone_pine': 'data/assets/vegetation_regional_v1/textures/T_stone_pine_LeafCard_BaseColor.png',
                'eucalyptus': 'data/assets/vegetation_regional_v1/textures/T_eucalyptus_LeafCard_BaseColor.png',
                'olive': 'data/assets/vegetation_procedural_v1/textures/T_olive_LeafCard_BaseColor.png'}
_CACHE = {}


def _table():
    if 'table' not in _CACHE:
        _CACHE['table'] = json.loads(TABLE.read_text(encoding='utf-8'))
    return _CACHE['table']


def proxies():
    return {k: dict(v, native=tuple(v['native'])) for k, v in _table()['proxies'].items()}


def koppen_code(koppen):
    if koppen is None:
        return None
    if isinstance(koppen, (int, float)) or (isinstance(koppen, str) and koppen.isdigit()):
        i = int(koppen)
        return KOPPEN_CODES[i - 1] if 1 <= i <= len(KOPPEN_CODES) else None
    return str(koppen).strip()


def land_use_hints(land_use):
    if not land_use:
        return set()
    if isinstance(land_use, dict):
        if str(land_use.get('trees', '')).startswith('olive') or land_use.get('produce') == 'olive':
            return {'olive_grove'}
        vals = [str(v) for v in land_use.values()]
    elif isinstance(land_use, str):
        vals = [land_use]
    else:
        vals = [str(v) for v in land_use]
    out = set()
    for v in vals:
        v = v.lower()
        out |= {k for k, al in LAND_USE_ALIASES.items() if v == k or v in al}
    return out


def _country(lat, lon):
    try:
        import country_lookup_v1  # lazy: optional dependency (Natural Earth lookup)
        return country_lookup_v1.country_code(lat, lon)
    except Exception:
        return None


def species_shares(lat, lon, biome, koppen, land_use=None, country=None):
    cc = country or _country(lat, lon)
    kc = koppen_code(koppen)
    hints = land_use_hints(land_use)
    shares = {}
    for sp, r in RULES.items():
        if cc in r['native']:
            base = r['share_native']
        elif cc in r['planted']:
            base = r['planted'][cc]
        else:
            base = r['share_elsewhere']  # also used when the country is unknown
        kf = r['koppen'].get(kc, 0.) if kc else (1. if biome in ('mediterranean',) else .5)
        bf = r['biomes'].get(biome, 0.)
        mult = [r['land_use'][h] for h in hints if h in r['land_use']]
        if 'exclusive' in mult:
            return {sp: 1.}
        lf = max(mult) if mult else 1.
        s = base * kf * bf * lf
        if s > 1e-4:
            shares[sp] = s
    tot = sum(shares.values())
    if tot > MAX_TOTAL:
        shares = {k: v * MAX_TOTAL / tot for k, v in shares.items()}
    return shares


def species_for(lat, lon, biome, koppen, land_use=None, country=None):
    out = []
    for sp, s in species_shares(lat, lon, biome, koppen, land_use, country).items():
        keys = [f'{sp}_{v}' for v in VARIANTS[sp]]
        out += [(k, round(s / len(keys), 5)) for k in keys]
    return out


def build_table(verify):
    """verify: reports/regional_trees_v1_ue_verify.json (UE bounds of the CanopyV1 copies)."""
    prox = {}
    for key, rec in sorted(verify['proxies'].items()):
        sp = key.rsplit('_', 1)[0]
        c = rec['canopy']
        prox[key] = dict(
            mesh=c['mesh'], source_mesh=rec['source']['mesh'], species=sp, latin=RULES[sp]['latin'], kind=RULES[sp]['kind'],
            crown_shape=RULES[sp]['crown_shape'], native=[round(c['height_m'], 2), round(c['crown_diameter_m'], 2)],
            leaf_texture=LEAF_TEXTURE[sp], nanite=dict(enabled=c['nanite_enabled'], shape_preservation=c['shape_preservation']),
            verified=rec['ok'],
            license='CC0-1.0 (original procedural geometry; CC0 ambientCG / Poly Haven textures, see provenance)',
            provenance=('data/assets/vegetation_procedural_v1/catalog_v1.json' if sp == 'olive'
                        else 'data/assets/vegetation_regional_v1/catalog_regional_v1.json'))
    rules = {sp: {k: v for k, v in r.items()} for sp, r in RULES.items()}
    return {
        'schema': 'truthtracks.regional_species.v1',
        'readme': ('Regional tree proxies for canopy_trees_v1.py. proxies[key]: mesh = CanopyV1 Nanite Foliage (Voxelize) object path with '
                   'the CanopyV1 material treatment (Tint x PerInstanceCustomData[3] shade, [4..6] crown colour, v2 in-crown extinction); '
                   'native = [height_m, crown_diameter_m] measured from the UE bounds; leaf_texture = foliage BaseColor with alpha '
                   '(crown colour calibration); kind = conifer|broadleaf. rules[species]: where the species belongs - share_native '
                   '(countries in native), planted (ISO2 -> share), share_elsewhere, koppen / biomes suitability factors, land_use '
                   'multipliers ("exclusive" = only this species). Evaluate with tools/regional_species_v1.py species_for(lat, lon, biome, '
                   'koppen, land_use) -> [(key, weight)], weight = share of all trees (sum <= max_total); variants split a species share.'),
        'max_total': MAX_TOTAL, 'koppen_codes_1_to_30': KOPPEN_CODES, 'land_use_aliases': LAND_USE_ALIASES,
        'proxies': prox, 'rules': rules,
        'generator': 'tools/run_regional_trees_v1.py --species-table (rules from tools/regional_species_v1.py RULES)',
    }


if __name__ == '__main__':
    for args in [((43.32, 11.33, 'mediterranean', 'Csa'), {}), ((43.32, 11.33, 'mediterranean', 'Csa'), {'land_use': 'cemetery'}),
                 ((37.9, -4.8, 'mediterranean', 'Csa'), {'land_use': {'landuse': 'orchard', 'trees': 'olive_trees'}}),
                 ((41.7, 12.3, 'mediterranean', 8), {'land_use': 'coastal_dune'}), ((-34.9, 138.6, 'mediterranean', 'Csb'), {}),
                 ((-23.7, 133.9, 'arid_desert', 'BWh'), {'land_use': 'riparian'}), ((9.0, 38.75, 'tropical_savanna', 'Cwb'), {}),
                 ((52.5, 13.4, 'temperate', 'Dfb'), {})]:
        print(args, species_shares(*args[0], **args[1]))
