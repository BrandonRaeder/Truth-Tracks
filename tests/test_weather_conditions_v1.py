"""MIT. Unit checks for tools/weather_conditions_v1.py (synthetic scenes; no scene files, no UE)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import weather_conditions_v1 as W  # noqa: E402


def scene(lat, lon):
    return dict(origin=dict(latitude=lat, longitude=lon, altitude_m=100.), terrain=dict(heights_m=[0., 5.]), buildings=[])


@pytest.fixture
def climate(monkeypatch):
    def use(koppen, coastal=False):
        monkeypatch.setattr(W, 'scene_facts', lambda s: dict(koppen=koppen, ground_asl_m=100., terrain_min_asl_m=100., terrain_relief_m=5.,
                                                             coastal=coastal, street_lights=10, buildings=50))
    return use


def test_deterministic(climate):
    climate('Cfb')
    a = W.resolve(scene(50, 5), '2026-11-02T12:00:00Z', 'auto', 'auto', 7)
    b = W.resolve(scene(50, 5), '2026-11-02T12:00:00Z', 'auto', 'auto', 7)
    assert a == b


def test_no_snow_in_tropical_auto(climate):
    climate('Af')
    for seed in range(300):
        r = W.resolve(scene(2, 110), '2026-01-15T05:00:00Z', 'auto', 'keep', seed)
        assert r['surface']['snow'] == 0 and r['labels']['precipitation'] in ('none', 'rain')


def test_winter_subarctic_has_snowpack_often(climate):
    climate('Dfc')
    snowy = sum(W.resolve(scene(62, -114), '2026-01-20T20:00:00Z', 'auto', 'keep', s)['surface']['snow'] > .4 for s in range(200))
    assert snowy > 150


def test_desert_rarely_wet(climate):
    climate('BWh')
    wet = sum(W.resolve(scene(23, 57), '2026-05-15T08:00:00Z', 'auto', 'keep', s)['surface']['wet'] > 0 for s in range(400))
    assert wet < 20


def test_forced_scenarios_and_cloud_consistency(climate):
    climate('Cfa')
    rain = W.resolve(scene(35, 139), '2026-06-21T03:00:00Z', 'heavy_rain', 'keep', 1)
    assert rain['labels']['cloud'] in ('overcast', 'stratus') and rain['surface']['puddles'] > .6 and rain['fog_layer']['range_m'] < 3000
    storm = W.resolve(scene(35, 139), '2026-06-21T06:00:00Z', 'storm', 'keep', 1)
    assert storm['labels']['lightning'] and storm['labels']['cloud'] == 'storm'
    snow = W.resolve(scene(35, 139), '2026-01-21T03:00:00Z', 'snowfall', 'keep', 1)
    assert snow['surface']['snow'] > .8 and snow['surface']['snowfall'] > 0 and snow['labels']['cloud'] in ('overcast', 'stratus')
    with pytest.raises(ValueError):
        W.resolve(scene(35, 139), '2026-01-21T03:00:00Z', 'blizzard!', 'keep', 1)


def test_time_classes_hit_sun_bands(climate):
    climate('Csa')
    bands = {'day': (25, 90), 'golden': (2.5, 9), 'golden_evening': (2.5, 9), 'dawn': (-3, 2.5), 'dusk': (-3, 2.5), 'blue': (-8, -3.5), 'night': (-90, -14)}
    for cls, (lo, hi) in bands.items():
        r = W.resolve(scene(43.3, 11.3), '2026-03-14T12:00:00Z', 'clear', cls, 3)
        assert lo - .5 <= r['labels']['sun_altitude_deg'] <= hi + .5, (cls, r['labels'])
    ev = W.resolve(scene(43.3, 11.3), '2026-03-14T12:00:00Z', 'clear', 'dusk', 3)
    assert ev['labels']['time_class'] == 'dusk' and ev['labels']['local_solar_hour'] > 12


def test_exposure_prior_monotone():
    evs = [W.exposure_ev100(alt, 'clear', 'none', 0, 0, 'none', True) for alt in (60, 15, 4, 0, -4, -10, -30)]
    assert all(a >= b for a, b in zip(evs, evs[1:]))
    cam = W.camera_for(14.6)
    assert cam['iso'] == 50 and cam['aperture'] == 8 and abs(cam['exposure_s'] - .005) < .0005
    night = W.camera_for(2.5)
    assert night['exposure_s'] <= 1 / 30 + 1e-9 and night['aperture'] <= 4
