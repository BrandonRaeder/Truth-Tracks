import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_scene_switch_check import switch_build_states

class SwitchBuildTests(unittest.TestCase):
    def test_initial_and_previous_features_do_not_leak_into_an_unfeatured_scene(self):
        log='''TruthTracks: Loaded initial: 1 roads
TRUTHTRACKS_GRASS_APPEARANCE width=1
TRUTHTRACKS_OUTCROPS instances=99
TRUTHTRACKS_SHORE_OUTCROPS instances=77
TRUTHTRACKS_DEADWOOD_READY instances=66 native=0
TRUTHTRACKS_NATIVE_WIND instances=88
TRUTHTRACKS_HORIZON_READY components=3
TRUTHTRACKS_WETLAND_TREES instances=90
TRUTHTRACKS_OPEN_CONIFERS instances=99
TRUTHTRACKS_WETLAND_WATER_READY vertices=999 triangles=998 day=2026-07-20
TruthTracks: Loaded empty: 1 roads
TRUTHTRACKS_SWITCH_LOADED case=1 scene=empty components=2
TruthTracks: Loaded full: 1 roads
TRUTHTRACKS_GRASS_APPEARANCE width=1
TRUTHTRACKS_OUTCROPS instances=3
TRUTHTRACKS_SHORE_OUTCROPS instances=7
TRUTHTRACKS_DEADWOOD_READY instances=6 native=0
TRUTHTRACKS_NATIVE_WIND instances=4
TRUTHTRACKS_HORIZON_READY components=3
TRUTHTRACKS_WETLAND_TREES instances=11
TRUTHTRACKS_OPEN_CONIFERS instances=5
TRUTHTRACKS_WETLAND_WATER_READY vertices=50 triangles=48 day=2026-07-20
TRUTHTRACKS_SWITCH_LOADED case=2 scene=full components=2
TruthTracks: Loaded empty: 1 roads
TRUTHTRACKS_SWITCH_LOADED case=3 scene=empty components=2'''
        self.assertEqual(switch_build_states(log),[
            {'scene':'empty','outcrops':0,'shore_outcrops':0,'deadwood':0,'wind':0,'appearance':False,'wet_field':False,'wet_film':False,'horizon':False,'wetland_trees':0,'open_conifers':0,'wetland_water_triangles':0,'terrain_mode':None},
            {'scene':'full','outcrops':3,'shore_outcrops':7,'deadwood':6,'wind':4,'appearance':True,'wet_field':False,'wet_film':False,'horizon':True,'wetland_trees':11,'open_conifers':5,'wetland_water_triangles':48,'terrain_mode':None},
            {'scene':'empty','outcrops':0,'shore_outcrops':0,'deadwood':0,'wind':0,'appearance':False,'wet_field':False,'wet_film':False,'horizon':False,'wetland_trees':0,'open_conifers':0,'wetland_water_triangles':0,'terrain_mode':None}])

    def test_native_wind_does_not_imply_native_terrain_and_mode_resets(self):
        log='''TruthTracks: Loaded a: roads
TRUTHTRACKS_TERRAIN_MODE mode=runtime
TRUTHTRACKS_NATIVE_WIND instances=5
TRUTHTRACKS_SWITCH_LOADED case=1 scene=a
TruthTracks: Loaded b: roads
TRUTHTRACKS_TERRAIN_MODE mode=native
TRUTHTRACKS_SWITCH_LOADED case=2 scene=b
TruthTracks: Loaded c: roads
TRUTHTRACKS_SWITCH_LOADED case=3 scene=c'''
        self.assertEqual([s['terrain_mode'] for s in switch_build_states(log)],['runtime','native',None])

    def test_missing_or_mismatched_load_and_skipped_case_are_rejected(self):
        for log in ['TRUTHTRACKS_SWITCH_LOADED case=1 scene=a',
            'TruthTracks: Loaded a: roads\nTRUTHTRACKS_SWITCH_LOADED case=1 scene=b',
            'TruthTracks: Loaded a: roads\nTRUTHTRACKS_SWITCH_LOADED case=2 scene=a']:
            with self.subTest(log=log),self.assertRaises(ValueError):switch_build_states(log)

    def test_wet_field_and_renderer_state_reset_between_loads(self):
        log='''TruthTracks: Loaded wet: roads
TRUTHTRACKS_LAKE_WETNESS loaded=1 width=32 height=32 supported=40 film=1
TRUTHTRACKS_SWITCH_LOADED case=1 scene=wet
TruthTracks: Loaded dry: roads
TRUTHTRACKS_SWITCH_LOADED case=2 scene=dry
TruthTracks: Loaded prepared: roads
TRUTHTRACKS_LAKE_WETNESS loaded=1 width=32 height=32 supported=40 film=0
TRUTHTRACKS_SWITCH_LOADED case=3 scene=prepared'''
        states=switch_build_states(log)
        self.assertEqual([s['wet_field'] for s in states],[True,False,True])
        self.assertEqual([s['wet_film'] for s in states],[True,False,False])

if __name__=='__main__':unittest.main()
