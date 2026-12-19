"""MIT: actual hull/route spawn equivalence; no long wave-response fixture."""
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_fleet import ROOT,HZ,NavigableWater,digest,prepare
from fleet_assets import load_catalog,resolve
from spectral_seakeeping import plan_vessel_context,restore_planned_hull,forcing_parameters,RHO
from marine_dynamics import Vessel


def context_probe(job):
    """Pickle actual planned arrays, evaluate pressure and a short planar step.

    No OceanFluid/wave history or artificial shortened seakeeping warmup is
    used. Full parallel clip force/collision acceptance remains a later check.
    """
    index,context=job;hull=restore_planned_hull(context)
    cb=hull.mass/(RHO*hull.length*hull.beam*hull.draft)
    vessel=Vessel(hull.length,hull.beam,hull.draft,context['start'],context['yaw'],context['speed'],block_coefficient=cb)
    for _ in range(4):vessel.step(1/HZ,context['yaw'],context['speed'])
    forces=[hull.force(q,0,0,context['yaw'],None) for q in (np.zeros(3),np.array([.03,.01,-.005]))]
    state=np.r_[vessel.state,np.asarray(forces).reshape(-1)]
    metadata=json.dumps(hull.metadata(),sort_keys=True,allow_nan=False).encode()
    return index,hashlib.sha256(state.tobytes()+metadata).hexdigest()


class SpectralShipWorkers(unittest.TestCase):
    def scene(self,folder):
        bottom=folder/'bottom.npz';np.savez(bottom,navd88_m=np.full((101,101),-60.))
        return dict(origin=dict(latitude=47.5,longitude=-126,altitude_m=0),buildings=[],
            terrain=dict(west_m=-1500,east_m=1500,north_m=1500,south_m=-1500,width=101,height=101,heights_m=[-60.]*10201),
            coast=dict(status='resolved',water_surface_local_m=0,water_polygons=[[[-1500,-1500],[-1500,1500],[1500,1500],[1500,-1500]]]),
            terrain_bathymetry=dict(file=str(bottom),sha256=digest(bottom)))

    def test_actual_serial_plans_spawn_preserve_routes_hulls_rng_and_order(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ship_worker_plan_',dir=base) as temporary:
            scene=self.scene(Path(temporary));catalog,_=load_catalog();forcing=forcing_parameters(grid=64,wind_u10_mps=5)
            times=np.arange(4)/HZ;plans=[];next_rng=[];corridors=[];sequential=[]
            for mode in (1,2):
                water=NavigableWater(scene,0);rng=np.random.default_rng(42);occupied=[];contexts=[]
                for i,(model,role) in enumerate([('CargoShip','large_ship'),('Workboat','boat')]):
                    visual,_=resolve(catalog,model,role)
                    ctx=plan_vessel_context(water,times,visual,model,rng,occupied,HZ,forcing);contexts.append(ctx)
                    if mode==1:sequential.append(context_probe((i,ctx)))
                plans.append(contexts);next_rng.append(rng.random(5));corridors.append([(line.wkb,radius)for line,radius in occupied])
            np.testing.assert_array_equal(next_rng[0],next_rng[1]);self.assertEqual(corridors[0],corridors[1])
            for a,b in zip(*plans):
                self.assertEqual((a['model_id'],a['warmup'],a['reserve'],a['yaw'],a['speed'],a['radius']),(b['model_id'],b['warmup'],b['reserve'],b['yaw'],b['speed'],b['radius']))
                np.testing.assert_array_equal(a['start'],b['start'])
            with multiprocessing.get_context('spawn').Pool(processes=2) as pool:
                concurrent=list(pool.imap_unordered(context_probe,enumerate(plans[1]),chunksize=1))
            self.assertEqual(sorted(concurrent),sequential)

    def test_worker_bounds_and_non_spectral_guard_before_inputs(self):
        for value in (0,4,True,1.5):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'workers'):prepare('missing','unused',ship_workers=value)
        with self.assertRaisesRegex(ValueError,'spectral_pressure'):prepare('missing','unused',ship_workers=2)

if __name__=='__main__':unittest.main()
