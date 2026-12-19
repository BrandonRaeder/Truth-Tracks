import numpy as np
import pytest

from rfecho import materials as M


def ids(*names):
    return np.array([M.MATERIAL_IDS[n] for n in names])


def test_table_size_and_fields():
    assert M.N_MATERIALS >= 40
    for n, m in M.MATERIALS.items():
        assert m.confidence in ("literature", "semi-empirical", "estimate"), n
        assert m.source, n
        th = np.deg2rad(np.linspace(0, 89, 50))
        for band in "XCL":
            for pol in ("VV", "HH", "HV"):
                v = M.sigma0_curve(n, th, band, pol)
                assert np.all(np.isfinite(v)) and np.all(v >= 0), (n, band, pol)


@pytest.mark.parametrize("name,lo,hi", [
    ("asphalt_new", -30, -18), ("concrete_rough", -18, -10), ("grass_short", -14, -8),
    ("deciduous_canopy", -10, -5), ("water_harbour", -35, -22), ("water_calm", -45, -28),
    ("painted_steel", -3, 8), ("metal_roof_flat", -30, -18), ("bare_soil_dry", -19, -11),
])
def test_x_vv_42deg_plausible(name, lo, hi):
    v = float(M.sigma0_curve(name, np.deg2rad(42), db=True))
    assert lo <= v <= hi, v


def test_specular_lobe_smooth_surfaces():
    for n in ("water_calm", "metal_roof_flat", "glass"):
        near = float(M.sigma0_curve(n, 0.0, db=True))
        off = float(M.sigma0_curve(n, np.deg2rad(40), db=True))
        assert near > off + 30, n
        assert M.specular_fraction(ids(n), np.array([0.0]))[0] > 0.9
        assert M.specular_fraction(ids(n), np.array([np.deg2rad(40)]))[0] < 0.1


def test_physical_trends():
    th = np.deg2rad(42)
    assert M.sigma0_curve("bare_soil_moist", th) > M.sigma0_curve("bare_soil_dry", th)
    assert M.sigma0_curve("asphalt_rough", th) > M.sigma0_curve("asphalt_new", th)
    assert M.sigma0_curve("water_rough", th) > M.sigma0_curve("water_calm", th)
    assert M.sigma0_curve("deciduous_canopy", th, pol="HV") < M.sigma0_curve("deciduous_canopy", th)
    assert M.sigma0_curve("water_harbour", th, pol="HH") < M.sigma0_curve("water_harbour", th, pol="VV")


def test_sigma0_matches_curve_without_randomisation():
    th = np.deg2rad(np.array([10, 30, 42, 60], np.float32))
    for n in ("concrete_rough", "grass_short", "water_harbour"):
        mid = np.full(th.shape, M.MATERIAL_IDS[n])
        got = M.sigma0(mid, th, patch_variation=False, texture=False)
        np.testing.assert_allclose(got, M.sigma0_curve(n, th), rtol=0.02)


def test_deterministic_and_seed_dependent():
    rng = np.random.default_rng(0)
    mid = rng.integers(0, M.N_MATERIALS, 5000)
    th = rng.uniform(0, 1.2, 5000)
    xy = rng.uniform(-500, 500, (5000, 2))
    rgb = rng.integers(0, 256, (5000, 3), dtype=np.uint8)
    a = M.sigma0(mid, th, rgb=rgb, xy=xy)
    b = M.sigma0(mid, th, rgb=rgb, xy=xy)
    np.testing.assert_array_equal(a, b)
    c = M.sigma0(mid, th, rgb=rgb, xy=xy, seed=1)
    assert not np.array_equal(a, c)
    # crop/order stability with xy keys
    perm = rng.permutation(5000)[:1000]
    np.testing.assert_array_equal(M.sigma0(mid[perm], th[perm], rgb=rgb[perm], xy=xy[perm]), a[perm])


def test_patch_offsets_spatially_correlated():
    n = 2000
    x = np.arange(n) * 0.5
    xy = np.stack([x, np.zeros(n)], -1)
    mid = np.full(n, M.MATERIAL_IDS["concrete_rough"])
    db = M.sigma0(mid, np.full(n, 0.7), xy=xy, return_db=True)
    d = db - db.mean()
    r1 = np.corrcoef(d[:-1], d[1:])[0, 1]  # 0.5 m lag << 30 m corr length
    assert r1 > 0.95
    assert 0.6 < d.std() < 2.0  # patch_std 1.2 dB


def test_seed_field_patches():
    sf = np.repeat(np.arange(50), 20)
    mid = np.full(sf.size, M.MATERIAL_IDS["granite"])
    db = M.sigma0(mid, np.full(sf.size, 0.7), seed_field=sf, return_db=True).reshape(50, 20)
    assert np.allclose(db, db[:, :1])          # constant within a patch
    assert db[:, 0].std() > 1.0                 # varies between patches


def test_texture_unit_mean_and_shape():
    h = M.hash64(np.arange(200_000), salt=5)
    for nu in (0.7, 2.0, 10.0):
        g = M.gamma_texture(h, np.full(h.shape, nu))
        assert abs(g.mean() - 1) < 0.05, nu
        assert abs(g.var() - 1 / nu) < 0.25 / nu, nu


def test_colour_modulation():
    soil = np.full(2, M.MATERIAL_IDS["bare_soil_moist"])
    rgb = np.array([[60, 50, 40], [200, 180, 160]], np.uint8)
    off = M.colour_offset_db(soil, rgb)
    assert off[0] > off[1]                       # darker soil -> wetter -> brighter
    assert np.all(np.abs(off) <= 2.0 + 1e-6)
    cont = np.full(2, M.MATERIAL_IDS["painted_steel"])
    assert np.all(M.colour_offset_db(cont, np.array([[200, 30, 30], [30, 30, 200]], np.uint8)) == 0)
    th = np.full(2, 0.7)
    np.testing.assert_array_equal(M.sigma0(soil, th, rgb=rgb, colour_strength=0, texture=False),
                                  M.sigma0(soil, th, texture=False))


def test_backfacing_is_zero_and_names_accepted():
    out = M.sigma0(["asphalt", "concrete apron"], np.array([2.0, 0.5]))
    assert out[0] == 0 and out[1] > 0


@pytest.mark.parametrize("s,expect", [
    ("container_stack", "painted_steel"), ("concrete apron", "concrete_apron"),
    ("industrial roof", "metal_roof_flat"), ("ground_class:asphalt", "asphalt_new"),
    ("Water", "water_harbour"), ("Tree canopy", "deciduous_canopy"), ("STS crane", "steel_structure"),
    ("rail yard", "rail_track"), ("Corrugated metal roofs", "metal_roof_corrugated"),
    ("xyzzy-nonsense", "unknown"), ("basalt", "basalt"), ("parking lot", "vehicles"),
])
def test_resolve_material(s, expect):
    assert M.MATERIAL_NAMES[M.resolve_material(s)] == expect


def test_dihedral_rcs():
    lam = M.C0 / 9.8e9
    pk = M.dihedral_rcs(2.6, 12.0, lam, 0.0)
    assert np.isclose(pk, 8 * np.pi * 2.6 ** 2 * 12 ** 2 / lam ** 2)
    assert M.dihedral_rcs(2.6, 12.0, lam, np.deg2rad(1.0)) < 1e-2 * pk


def test_coherence_times():
    t = M.coherence_time_s(ids("water_harbour", "grass_short", "concrete_rough"))
    assert 0.005 <= t[0] <= 0.05 and 0.1 <= t[1] <= 1.0 and np.isinf(t[2])


def test_speed_1e6():
    import time
    n = 1_000_000
    rng = np.random.default_rng(1)
    mid = rng.integers(0, M.N_MATERIALS, n).astype(np.int16)
    th = rng.uniform(0, 1.5, n).astype(np.float32)
    xy = rng.uniform(0, 3000, (n, 2))
    M.sigma0(mid[:10], th[:10])
    t0 = time.perf_counter()
    M.sigma0(mid, th, xy=xy, rgb=rng.integers(0, 256, (n, 3), dtype=np.uint8))
    assert time.perf_counter() - t0 < 2.0
