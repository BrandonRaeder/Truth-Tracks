"""MIT. Regional crop priors v1 (pure functions) for crop scatter when OSM crop=* / CDL give no crop type.

    crop_prior(scene, key, biome) -> (crop, reason) or (None, reason)
    rice_state(scene, key)        -> 'vegetative' | 'heading' | 'ripening' | None
    state_meshes(mesh_list, crop, state) -> mesh list filtered to the growth state (all meshes when no match)

Generic rules (documented agronomy, not per place): wet-rice systems dominate the humid / monsoon farmland of East,
South-East and South Asia (Koppen A*, Cfa, Cwa, Cwb; country from Natural Earth admin-0 when tools/country_lookup_v1.py is
available); Himalaya / High Asia terraces above ~1500 m grow wheat and barley (cereal stand used for both); Mediterranean
and arid irrigated farmland -> winter cereals; temperate Americas / tropical Africa / Latin America -> maize; temperate
Europe and boreal -> wheat. Mapped tags always win (the caller checks them first).
"""
from __future__ import annotations

RICE_COUNTRIES = {'VN', 'LA', 'KH', 'TH', 'MM', 'PH', 'ID', 'MY', 'BN', 'TL', 'BD', 'LK', 'NP', 'BT', 'IN', 'CN', 'JP', 'KR', 'KP', 'TW'}
MAIZE_COUNTRIES = {'US', 'CA', 'MX', 'GT', 'HN', 'SV', 'NI', 'BR', 'AR', 'PY', 'BO', 'ZA', 'ZW', 'ZM', 'MW', 'KE', 'TZ', 'UG', 'ET',
                   'NG', 'GH', 'MZ', 'AO', 'CD', 'CM', 'RO', 'RS', 'UA', 'HU'}
HUMID_RICE_KOPPEN = ('Af', 'Am', 'Aw', 'As', 'Cfa', 'Cwa', 'Cwb')


def _country(scene):
    o = (scene or {}).get('origin') or {}
    try:
        import country_lookup_v1
        return country_lookup_v1.country_code(float(o['latitude']), float(o['longitude']))
    except Exception:
        return None


def crop_prior(scene, key, biome):
    if scene is None:
        return None, 'no scene context'
    detail = key.get('biome_detail') or {}
    koppen = str(detail.get('koppen') or '')
    elev = float(detail.get('elevation_m') or (scene.get('origin') or {}).get('altitude_m') or 0)
    lat = float((scene.get('origin') or {}).get('latitude') or 0)
    cc = _country(scene)
    if cc in RICE_COUNTRIES:
        if elev >= 1500 and cc in ('NP', 'BT', 'IN', 'CN', 'PK'):
            return 'wheat', f'{cc} highland >= 1500 m: wheat/barley terraces'
        if cc == 'CN' and lat >= 34:
            return 'wheat' if koppen.startswith(('B', 'D')) else 'corn', 'north China: wheat/maize belt'
        if koppen in HUMID_RICE_KOPPEN or koppen.startswith('A'):
            return 'rice', f'{cc} humid/monsoon farmland ({koppen}): wet rice'
    if koppen[:1] == 'E' or (koppen[:1] == 'D' and koppen[2:3] in ('c', 'd')) or abs(lat) >= 56:
        return 'wheat', f'subarctic / high latitude ({koppen or lat}): barley/oats/hay cereal stand'
    if koppen.startswith('B'):
        return 'wheat', f'arid {koppen}: irrigated winter cereals'
    if koppen in ('Csa', 'Csb'):
        return 'wheat', f'Mediterranean {koppen}: winter cereals'
    if cc in MAIZE_COUNTRIES:
        return 'corn', f'{cc}: maize-dominant farmland'
    return None, 'biome default'


def rice_state(scene, key):
    """Rice growth stage from the paddy state (tools/prepare_paddy_state_v1.py) or the seasonal crop state."""
    p = (key.get('paddy_v1') or {}).get('state')
    s = p or ((key.get('landuse') or {}).get('seasonal_state') or {}).get('expected_crop_state')
    return {'flooded': 'vegetative', 'transplanted': 'vegetative', 'green': 'heading', 'growing': 'heading',
            'ripe': 'ripening', 'harvested': 'ripening'}.get(str(s or '').lower())


def state_meshes(mesh_list, crop, state):
    if crop != 'rice' or not state:
        return mesh_list
    picked = [m for m in mesh_list if state in m.rsplit('/', 1)[-1].lower()]
    if state == 'heading':  # green paddies mix tillering and heading hills
        picked = [m for m in mesh_list if any(s in m.rsplit('/', 1)[-1].lower() for s in ('heading', 'vegetative'))]
    return picked or mesh_list
