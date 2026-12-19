"""MIT. Display budgets of the surrounding-building collar (context features), shared by the generator and its readers.

`standard` is the long-standing budget (30,000 structures, 2 M building vertices, 48 MiB file) and stays the default:
default builds are byte-identical. `city` is an opt-in tier for wide city flyovers: a dense downtown can then keep a
3-4 km collar instead of being shrunk to ~1.2 km. Readers validate against HARD (the largest tier), the same bound as
the Unreal loader (Source/TruthTracks/TruthContextFeatures.cpp). Location-independent; nothing is tuned to a city.
"""

TIERS = {
    # refuse_*: prepare_context_features refuses above these; fit_*: osm_tiled_overpass_v1 shrinks the radius to stay
    # below them (vertex estimate 8 per OSM node vs ~6 per ring node + roof in the generator).
    'standard': {'refuse_structures': 30000, 'refuse_vertices': 2000000, 'refuse_bytes': 48 * 1024**2,
                 'fit_structures': 28000, 'fit_vertices': 1600000},
    'city': {'refuse_structures': 120000, 'refuse_vertices': 8000000, 'refuse_bytes': 192 * 1024**2,
             'fit_structures': 112000, 'fit_vertices': 6400000},
}
HARD = TIERS['city']
HARD_CONTEXT_BYTES = HARD['refuse_bytes']   # context feature file incl. wall / roof appearance layers
HARD_RAW_OSM_BYTES = 256 * 1024**2          # retained raw OSM extract of the collar


def tier(name):
    if name not in TIERS:
        raise ValueError('Unknown context feature budget: %r' % (name,))
    return TIERS[name]
