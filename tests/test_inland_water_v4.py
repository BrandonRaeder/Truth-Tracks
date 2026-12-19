"""MIT. Unit checks for tools/prepare_inland_water_v4.py (no scene files)."""
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import prepare_inland_water_v4 as w4  # noqa: E402


def test_sediment_brightens_and_cdom_darkens_blue():
    clear = w4.water_reflectance(*w4.iops(0.5, 0.05, 0.5))
    turbid = w4.water_reflectance(*w4.iops(0.5, 0.05, 80.0))
    humic = w4.water_reflectance(*w4.iops(0.5, 3.0, 0.5))
    assert (turbid > clear).all()
    assert humic[2] < clear[2] and humic[2] / humic[0] < clear[2] / clear[0]


def test_fit_recovers_concentrations():
    truth = np.array([4.0, 0.4, 20.0])
    obs = w4.water_reflectance(*w4.iops(*truth))
    mu, sd = np.log10(truth) + 0.3, np.array([0.6, 0.5, 0.6])
    fit = w4.fit_optics(obs, mu, sd)
    model = w4.water_reflectance(*w4.iops(*fit))
    assert np.allclose(model, obs, rtol=0.15)


def test_optics_entry_extinction_follows_turbidity():
    mu, sd = np.log10([3.0, 0.3, 3.0]), np.array([0.6, 0.5, 0.6])
    clear = w4.optics_entry(w4.water_reflectance(*w4.iops(0.5, 0.05, 0.5)), 50, mu, sd, {})
    turbid = w4.optics_entry(w4.water_reflectance(*w4.iops(4.0, 0.3, 60.0)), 50, mu, sd, {})
    ext = lambda o: np.add(o['absorption_per_m'], o['scattering_per_m'])
    assert (ext(turbid) > 3 * ext(clear)).all() and turbid['secchi_estimate_m'] < clear['secchi_estimate_m']


def test_river_flow_follows_osm_direction_and_stops_at_banks():
    # 10 m wide, 200 m long channel sloping down toward +x; the OSM way points downstream (+x).
    xs, ys = np.meshgrid(np.arange(0, 201, 2.0), np.arange(-5, 5.01, 1.0))
    v = np.column_stack((xs.ravel(), ys.ravel(), 10 - 0.002 * xs.ravel(), np.ones(xs.size)))
    nx, ny = xs.shape[1], xs.shape[0]
    f = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            f += [[a, a + 1, a + nx], [a + 1, a + nx + 1, a + nx]]
    # The channel ends lie on the domain rectangle (a clip, not a shore): flow continues through them.
    rec, stats = w4.river_flow(v, np.array(f), [dict(line=LineString([(0, 0), (200, 0)]))], bounds=(0.0, -50.0, 200.0, 50.0))
    centre = np.abs(v[:, 1]) < 0.5
    bank = np.abs(v[:, 1]) > 4.9
    assert (rec[centre, 0] > 0.1).all() and np.abs(rec[centre, 1]).max() < 0.05
    assert np.linalg.norm(rec[bank, :2], axis=1).max() < 1e-6
    assert stats['flipped'] == 0
