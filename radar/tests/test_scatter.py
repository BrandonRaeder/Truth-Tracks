import os

import numpy as np
import pytest

from rfecho import cphd_io, scatter, scene

HEAD = os.environ.get("RFECHO_CPHD_HEAD", "/home/user/umbra/cphd_head.bin")


@pytest.mark.skipif(not os.path.exists(HEAD), reason="needs the Umbra CPHD header")
def test_crane_lattice_and_ship_drop():
    col = cphd_io.load_collect(HEAD)
    sc = scene.synthetic_port(120, origin_llh=tuple(col.iarp_llh))
    base = sc.origin_llh[2]
    sc.legend[7], sc.legend[8] = "crane_steel", "ship_steel"
    sc.dtm = np.full(sc.dsm.shape, base + 3.0, np.float32)
    sc.material[10:30, 10:14] = 7
    sc.dsm[10:30, 10:14] = base + 80
    sc.material[150:170, 40:100] = 8
    sc.dsm[150:170, 40:100] = base + 15
    S = scatter.generate(sc, col, density=2, remap={"water": "water_rough"}, top_offsets_db={"steel": -10})
    assert S.info["lattice"] > 0
    z = cphd_io.ecef_to_llh(S.pts)[2]
    assert z[S.kind == 4].max() > base + 40           # lattice spans the crane height
    assert z[S.kind == 1].max() < base + 30           # no 80 m crane walls, no ship walls above stacks
    S0 = scatter.generate(sc, col, density=2, drop=(), lattice=())
    assert S0.info["wall"] > S.info["wall"]


HEADS = [HEAD, os.path.join(os.path.dirname(__file__), "..", "runs", "houston", "head.cphd")]


@pytest.mark.skipif(not any(os.path.exists(h) for h in HEADS), reason="needs an Umbra CPHD header")
def test_bridge_over_water_multibounce():
    col = cphd_io.load_collect([h for h in HEADS if os.path.exists(h)][0])
    sc = scene.synthetic_port(120, origin_llh=tuple(col.iarp_llh))
    base = sc.origin_llh[2]
    names = {v: k for k, v in sc.legend.items()}
    wid = max(sc.legend) + 1
    sc.legend[wid], sc.legend[wid + 1] = "water_calm", "bridge_deck"
    sc.material[:] = wid
    sc.dsm[:] = base
    sc.dtm = np.full(sc.dsm.shape, base, np.float32)
    sc.water = np.ones(sc.dsm.shape, bool)
    sc.material[100:130, :] = wid + 1
    sc.dsm[100:130, :] = base + 30.0
    sc.water[100:130, :] = False
    S = scatter.generate(sc, col, density=2, drop=(), lattice=(), water_multibounce=True)
    z = cphd_io.ecef_to_llh(S.pts)[2]
    assert S.info["water_double"] > 0 and S.info["water_triple"] == S.info["water_double"]
    assert S.info["dihedral"] == 0                     # open below: no wall/water corner
    assert z[S.kind == 1].min() > base + 30 - 4.5      # deck walls only deck_thickness tall
    assert np.allclose(z[S.kind == 7], base, atol=0.5)   # double bounce at the water level
    assert z[S.kind == 8].max() < base - 1.0           # triple bounce mirrored below the water
    # water under and behind the deck is not shadowed by it
    S0 = scatter.generate(sc, col, density=2, drop=(), lattice=())
    assert S0.info["lit_fraction"] > 0.97
