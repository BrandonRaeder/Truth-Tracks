"""MIT. Unit checks for weather v2 (tools/weather_exposure_v2.py, the v2 extras in tools/weather_conditions_v1.py,
tools/street_lighting_v2.py). Synthetic inputs; no scene files, no UE."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import weather_conditions_v1 as W  # noqa: E402
import weather_exposure_v2 as X  # noqa: E402
import street_lighting_v2 as L  # noqa: E402

FACTS = dict(koppen='Cfb', street_lights=200, buildings=400, lamp_lumens=1.4e6, area_m2=1.5e6, built_fraction=.2)


def labels(sun, cloud='clear', precip='none', I=0., snow=0., vis=None):
    return dict(sun_altitude_deg=sun, cloud=cloud, precipitation=precip, precipitation_intensity=I, snow_cover=snow, visibility_m=vis)


def test_tone_inverse_roundtrip():
    for x in (1e-3, .02, .18, .7, 3.):
        assert abs(X.scene_from_display(float(X.display(x))) / x - 1) < 1e-2
    assert abs(X.correction_ev(.42, .42)) < 1e-9
    assert X.correction_ev(.6, .42) > 0 > X.correction_ev(.2, .42)   # too bright -> raise EV100


def test_physical_ev_ordering():
    ev = lambda **k: X.physical_ev100(labels(**k), FACTS)[0]
    assert ev(sun=60) > ev(sun=60, cloud='overcast') > ev(sun=60, cloud='storm')
    assert ev(sun=60) > ev(sun=10) > ev(sun=0) > ev(sun=-6) > ev(sun=-30)
    assert 13.5 < ev(sun=60) < 16.5                                      # sunny-16 neighbourhood
    assert ev(sun=10, snow=1.) > ev(sun=10)
    lit, dark = X.physical_ev100(labels(sun=-30), FACTS)[0], X.physical_ev100(labels(sun=-30), dict(FACTS, street_lights=0, buildings=0, lamp_lumens=0.))[0]
    assert lit - dark > 4                                                # street lighting dominates a lit night


def test_twilight_fit_anchor_points():
    assert 500 < X.twilight_lux(0) < 900 and 2 < X.twilight_lux(-6) < 6 and .003 < X.twilight_lux(-12) < .02


def test_camera_ladder_reaches_night():
    c = X.camera_for(-1.)
    assert c['exposure_s'] <= 1 / 30 + 1e-9 and abs(X.camera_ev100(c['exposure_s'], c['iso'], c['aperture']) + 1.) < .05
    d = X.camera_for(15.)
    assert d['aperture'] == 8. and d['iso'] == 50


def test_fit_level_without_data():
    knots, over = X.fit([(60., 'clear', -1.), (64., 'clear', -1.), (0., 'clear', 1.)])
    assert abs(knots[0] - knots[1]) < .05 and over == 0.               # night knots level, no trend extrapolated


def test_interior_shares_shape():
    eve, late, noon = W.interior_shares(20.5), W.interior_shares(3.), W.interior_shares(12.)
    assert eve['upper']['residential'] > late['upper']['residential']
    assert noon['upper']['office'] > eve['upper']['office'] > late['upper']['office']
    assert late['ground']['retail'] > late['upper']['retail']            # display windows stay lit
    assert all(0 <= v <= 1 for t in (eve, late, noon) for g in ('upper', 'ground') for v in t[g].values())


def test_white_balance_partial_adaptation():
    dusk, _ = W.white_balance_k(.5, 'broken', True); day, _ = W.white_balance_k(60, 'clear', True); blue, _ = W.white_balance_k(-5, 'clear', True)
    assert 4300 < dusk < 5600 and 6000 < day < 6600 and blue > 6600


def test_sky_glow_settlement_and_cloud():
    town = W.sky_glow_mcd(dict(lamp_lumens=3e5, area_m2=2e6, built_fraction=.03), dict(cloud='clear'))
    city = W.sky_glow_mcd(dict(lamp_lumens=4e6, area_m2=1.3e6, built_fraction=.3), dict(cloud='clear'))
    assert .2 < town < 3 < 8 < city < 25
    assert W.sky_glow_mcd(dict(lamp_lumens=4e6, area_m2=1.3e6, built_fraction=.3), dict(cloud='overcast')) > 2 * city


def test_street_lighting_supplement_rules():
    road = lambda i, kind, pts, **t: dict(id=f'r{i}', points=pts, width_m=7., tags=dict(highway=kind, **t))
    box = lambda x, y: dict(footprint=[[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10]])
    scene = dict(terrain=dict(west_m=-300, east_m=300, south_m=-300, north_m=300), street_lighting=dict(fixtures=[]),
                 buildings=[box(x, 12) for x in range(-200, 200, 25)],
                 roads=[road(0, 'residential', [[-250, 0], [250, 0]]), road(1, 'residential', [[-250, -250], [250, -250]]),
                        road(2, 'primary', [[-250, 150], [250, 150]], lit='no')])
    fx, stats = L.supplement(scene)
    ys = {round(f['position'][1]) for f in fx}
    assert fx and all(abs(y) < 10 for y in ys)                          # only the settled road (unsettled / lit=no stay dark)
    xs = sorted(f['position'][0] for f in fx)
    assert all(b - a > 30 * .6 for a, b in zip(xs, xs[1:]))
    assert L.supplement(scene)[0] == fx                                  # deterministic


def test_resolve_has_v2_block():
    s = dict(origin=dict(latitude=47.6, longitude=-122.4, altitude_m=10.), terrain=dict(heights_m=[0., 5.], west_m=-500, east_m=500, south_m=-500, north_m=500),
             buildings=[], street_lighting=dict(fixtures=[dict(lumens=6000)] * 40))
    st = W.resolve(s, '2026-01-20T12:00:00Z', 'snow', 'keep')
    assert st['v2']['snow_depth_m'] > 0 and st['labels']['snow_depth_m'] == st['v2']['snow_depth_m']
    assert math.isfinite(st['exposure_model']['ev100']) and st['exposure']['ev100'] == st['exposure_model']['ev100']
    rain = W.resolve(s, '2026-01-20T20:00:00Z', 'heavy_rain', 'keep')
    assert rain['v2']['lamp_demand'] >= .9
