"""Original MIT scene clearance/ASL override checks; actual JSBSim short clip."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_fleet import ROOT,aircraft_altitude_plan,prepare
from fleet_replay import load

class AircraftOceanAltitude(unittest.TestCase):
    def scene(self):
        return dict(origin=dict(latitude=47.5,longitude=-126,altitude_m=0),terrain=dict(west_m=-1000,east_m=1000,north_m=1000,south_m=-1000,width=3,height=3,heights_m=[-1800.]*9),buildings=[],coast=dict(water_surface_local_m=0))

    def test_water_baseline_land_default_and_explicit_layers(self):
        scene=self.scene();a=aircraft_altitude_plan(scene,0)
        self.assertEqual(a['command_altitude_asl_m'],180);self.assertEqual(a['clearance_baseline_local_m'],0)
        b=aircraft_altitude_plan(scene,1,aircraft_altitude_m=120);self.assertEqual(b['command_altitude_asl_m'],220)
        self.assertEqual(b['override_altitude_asl_m'],120)
        land=copy.deepcopy(scene);del land['coast'];land['origin']['altitude_m']=1000;land['terrain']['heights_m']=[250.]*9
        self.assertEqual(aircraft_altitude_plan(land,1)['command_altitude_asl_m'],1530)
        land['buildings']=[dict(height_m=50,footprint=[[-10,-10],[10,-10],[10,10],[-10,10]])]
        self.assertEqual(aircraft_altitude_plan(land,0)['clearance_baseline_local_m'],300)

    def test_override_invalid_or_below_surface_rejected_before_flight(self):
        scene=self.scene()
        for value in [True,float('nan'),float('inf'),-501,20001,99]:
            with self.subTest(value=value),self.assertRaises(ValueError):aircraft_altitude_plan(scene,0,aircraft_altitude_m=value)
        scene['coast']['water_surface_local_m']=40
        with self.assertRaisesRegex(ValueError,'100m'):aircraft_altitude_plan(scene,0,aircraft_altitude_m=120)
        with self.assertRaises(ValueError):prepare('missing','unused',aircraft_altitude_m=float('nan'))

    def test_actual_jsbsim_low_ocean_clip_and_saved_clearance(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='aircraft_ocean_',dir=base) as temporary:
            folder=Path(temporary);scene=folder/'scene.json';scene.write_text(json.dumps(self.scene()),encoding='utf-8')
            result=prepare(scene,folder/'clip',ships=0,aircraft=1,duration=.2,aircraft_altitude_m=120)
            values,_=load(folder/'clip/fleet.bin');alt=result['actors'][0]['altitude_plan']
            self.assertGreaterEqual(values[:,0,2].min(),100);self.assertAlmostEqual(values[0,0,2],120,places=6)
            self.assertAlmostEqual(alt['minimum_actual_altitude_asl_m'],values[:,0,2].min())
            self.assertGreater(np.linalg.norm(values[-1,0,:2]-values[0,0,:2]),5)
            self.assertEqual(result['scenario_metadata']['aircraft_altitude_override_asl_m'],120)

if __name__=='__main__':unittest.main()
