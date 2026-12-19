"""CPU preparation and saved-binding corruption checks; no synthetic GPU proof."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from fleet_assets import load_catalog, resolve, ship_fleet_selection, validate_ship_membership, CATALOG
from fleet_replay import validate_bindings,load
from prepare_fleet import ROOT, prepare, digest,NavigableWater


class ShipFleetSelection(unittest.TestCase):
    def catalog(self):
        catalog, sha = load_catalog()
        catalog = copy.deepcopy(catalog)
        # A test-only second model in the SAME boat role exposes the old
        # homogeneous-role assumption, without admitting a new asset.
        catalog['models']['TestWorkboatVariant'] = copy.deepcopy(catalog['models']['Workboat'])
        return catalog, sha

    def scene(self, folder):
        bathymetry = folder/'bottom.npz'
        np.savez(bathymetry, navd88_m=np.full((101,101), -60., dtype=float))
        return dict(origin=dict(latitude=47.5,longitude=-125,altitude_m=0),buildings=[],
            terrain=dict(west_m=-1000,east_m=1000,north_m=1000,south_m=-1000,width=101,height=101,heights_m=[-60.]*10201),
            coast=dict(water_surface_local_m=0,water_polygons=[[[-1000,-1000],[-1000,1000],[1000,1000],[1000,-1000]]]),
            terrain_bathymetry=dict(file=str(bathymetry),sha256=digest(bathymetry)))

    def prepare_selection(self, folder):
        catalog, sha = self.catalog();scene = folder/'scene.json'
        scene.write_text(json.dumps(self.scene(folder)), encoding='utf-8')
        requested=['Workboat','TestWorkboatVariant','CargoShip']
        with patch('prepare_fleet.load_catalog', return_value=(catalog,sha)):
            spec=prepare(scene,folder/'clip',aircraft=0,duration=.1,static_water=True,ship_fleet=requested)
        return catalog,spec,scene,requested

    def test_real_preparation_mixed_same_role_counts_order_repeatability(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mixed_ship_test_',dir=base) as temporary:
            folder=Path(temporary);catalog,spec,scene,requested=self.prepare_selection(folder)
            self.assertEqual(spec['schema_version'],3)
            self.assertEqual((spec['ships'],spec['large_ships'],spec['aircraft']),(2,1,0))
            self.assertEqual([row['model_id'] for row in spec['ship_fleet']],requested)
            self.assertEqual(spec['actors'][0]['visual_model'],'CargoShip')
            self.assertEqual(len(validate_ship_membership(spec,catalog['models'])),3)
            with patch('prepare_fleet.load_catalog',return_value=(catalog,'0'*64)):
                again=prepare(scene,folder/'again',aircraft=0,duration=.1,static_water=True,ship_fleet=requested)
            self.assertEqual(spec['binary_sha256'],again['binary_sha256'])

    def test_per_actor_binding_rejects_substitution_missing_extra_role_and_counts(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mixed_ship_test_',dir=base) as temporary:
            folder=Path(temporary);catalog,spec,_,_=self.prepare_selection(folder)
            for mutation in ('substitute','missing','extra','role','count','order','actor_role','wrong_type'):
                bad=copy.deepcopy(spec)
                if mutation=='substitute':bad['ship_fleet'][0]['model_id']='TestWorkboatVariant'
                elif mutation=='missing':bad['ship_fleet'].pop()
                elif mutation=='extra':bad['ship_fleet'].append(copy.deepcopy(bad['ship_fleet'][0]))
                elif mutation=='role':bad['ship_fleet'][0]['role']='large_ship'
                elif mutation=='count':bad['ships']=1
                elif mutation=='order':bad['ship_fleet'][0]['request_index']=2
                elif mutation=='actor_role':bad['actors'][0]['fleet_role']='boat'
                else:bad['ship_fleet'][0]['actor_id']=[]
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                    validate_ship_membership(bad,catalog['models'])

    def test_saved_native_assignment_schema3_gate(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mixed_ship_test_',dir=base) as temporary:
            folder=Path(temporary);catalog,spec,_,_=self.prepare_selection(folder);clip=folder/'clip'
            (clip/'fleet_visuals.json').write_text(json.dumps(catalog),encoding='utf-8')
            spec['visual_catalog_sha256']=digest(clip/'fleet_visuals.json')
            assignments=[]
            for actor in spec['actors']:
                model=catalog['models'][actor['visual_model']]
                assignments.append(dict(id=actor['id'],model_id=actor['visual_model'],length_m=model['length_m'],beam_m=model['beam_m'],root_scale=[1,1,1],propeller_active=False,
                    parts=[dict(name=n,mesh_path=p['path'],**{k:p[k] for k in ['position_flu_m','bounds_origin_cm','bounds_extent_cm']}) for n,p in model['parts'].items()]))
            manifest=dict(fleet_provenance=spec,fleet_visual_catalog_sha256=spec['visual_catalog_sha256'],fleet_visual_assignments=assignments,fleet_articulations=[])
            self.assertEqual(validate_bindings(clip,manifest)['schema'],3)
            bad=copy.deepcopy(manifest);bad['fleet_visual_assignments'][1]['model_id']='CargoShip'
            with self.assertRaisesRegex(ValueError,'selection'):validate_bindings(clip,bad)

    def test_class_limits_and_explicit_selection_bounds(self):
        catalog,_=self.catalog()
        catalog['models']['Workboat'].update(length_m=450,beam_m=128)
        resolve(catalog,'Workboat','boat')
        catalog['models']['Workboat']['length_m']=450.001
        with self.assertRaisesRegex(ValueError,'length'):resolve(catalog,'Workboat','boat')
        catalog['models']['NASA_GlobalHawk']['length_m']=301
        with self.assertRaisesRegex(ValueError,'length'):resolve(catalog,'NASA_GlobalHawk','aircraft')
        catalog,_=self.catalog()
        self.assertEqual(len(ship_fleet_selection(catalog,['Workboat']*32)),32)
        for selection in ([],['Workboat']*33,['Aircraft'],['../Workboat'],[{}]):
            with self.subTest(selection=selection),self.assertRaises(ValueError):ship_fleet_selection(catalog,selection)

    def test_placement_radius_contains_full_hulls_and_rejects_unfit_or_invalid(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ship_radius_test_',dir=base) as temporary:
            folder=Path(temporary);scene=self.scene(folder);scene_file=folder/'scene.json'
            scene_file.write_text(json.dumps(scene),encoding='utf-8')
            spec=prepare(scene_file,folder/'clip',ships=1,large_ships=1,aircraft=0,duration=.1,static_water=True,placement_radius=300)
            values,_=load(folder/'clip/fleet.bin')
            self.assertEqual(spec['scenario_metadata']['placement_radius_m'],300)
            for index,actor in enumerate(spec['actors']):
                extent=actor['clearance_disc_radius_m']
                self.assertLessEqual(float(np.linalg.norm(values[:,index,:2],axis=1).max())+extent,300+1e-8)
            for radius in (49,100001,float('nan'),float('inf'),True):
                with self.subTest(radius=radius),self.assertRaisesRegex(ValueError,'Placement radius'):
                    NavigableWater(scene,0,placement_radius=radius)
            water=NavigableWater(scene,0,placement_radius=50)
            with self.assertRaisesRegex(ValueError,'placement radius'):
                water.route(150,24,7,12,np.random.default_rng(1),[])

    def test_optional_route_speed_and_proxy_operating_guard(self):
        from spectral_seakeeping import proxy_transit_speed
        speed,bounds,limit=proxy_transit_speed(dict(hydrodynamic_hull=dict(transit_speed_mps=1.3,transit_speed_bounds_mps=[.1,1.6],maximum_froude_prior=.25)),4.5)
        self.assertEqual((speed,bounds,limit),(1.3,[.1,1.6],.25))
        for value in (0,3,float('nan'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):proxy_transit_speed(dict(hydrodynamic_hull=dict(transit_speed_mps=value)),4.5)
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ship_speed_test_',dir=base) as temporary:
            scene=self.scene(Path(temporary));water=NavigableWater(scene,0,placement_radius=300)
            self.assertEqual(water.route(4.5,1.4,.16,12,np.random.default_rng(42),[],speed_mps=1.3)[2],1.3)
            self.assertEqual(water.route(18,5,1.5,12,np.random.default_rng(42),[])[2],3.)
            for value in (0,3,float('inf'),True):
                with self.subTest(value=value),self.assertRaisesRegex(ValueError,'Route speed'):
                    water.route(4.5,1.4,.16,12,np.random.default_rng(1),[],speed_mps=value)


if __name__=='__main__':unittest.main()
