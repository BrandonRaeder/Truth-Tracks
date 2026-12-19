"""MIT: cache corruption gates, actual planar dynamics and immutable copying."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from fleet_ship_cache import bound_file,source_gate,validate_plan,compact,canonical,audit_parent
from compose_cached_fleet import copied,compose
from marine_dynamics import Vessel
from ocean_fluid import depth_profile


class FleetShipCacheTests(unittest.TestCase):
    def fixture(self):
        hull=SimpleNamespace(length=18.,beam=5.,draft=1.5,mass=1025*18*5*1.5*.6,cg=np.array([.2,-.1,.3]))
        hull.metadata=lambda:dict(mass_kg=hull.mass,center_of_mass_m=hull.cg.tolist(),hull_sha256='1'*64)
        forcing=dict(grid=128,wind_u10_mps=8.,fetch_m=20000.,wind_from_deg=270.,seed=42)
        context=dict(hz=120,warmup=2/120,reserve=4.,speed=3.,start=np.array([25.,-10.]),yaw=.7,radius=15.,forcing=forcing,proxy=False)
        proof=dict(hull.metadata(),warmup_s=context['warmup'],integration_hz=120,ocean_forcing=forcing,
            fluid_sampler=dict(forcing,depths_m=depth_profile(14.5,.075,1.35).tolist(),field_hz=30,pressure_only=True))
        actor=dict(speed_command_mps=3.,clearance_disc_radius_m=15.,vertical_motion_reserve_m=4.)
        vessel=Vessel(18,5,1.5,context['start'],context['yaw'],3,block_coefficient=.6);planar=[]
        for i in range(10):
            if i:vessel.step(1/120,.7,3)
            if i>=2:planar.append(vessel.state[:3].copy())
        rotation=Rotation.from_euler('ZYX',[[p[2],.02,-.03] for p in planar]);cg=np.array([[p[0],p[1],hull.cg[2]] for p in planar])
        states=np.zeros((len(planar),13));states[:,:3]=cg-rotation.apply(np.tile(hull.cg,(len(planar),1)));states[:,6:10]=rotation.as_quat()
        return hull,context,actor,proof,states,np.arange(len(states))/120

    def checked(self,fixture):
        hull,*arguments=fixture
        with patch('spectral_seakeeping.restore_planned_hull',return_value=hull):return validate_plan(*arguments)

    def test_current_plan_recovers_actual_planar_warmup_and_rotated_CG(self):
        fixture=self.fixture();result=self.checked(fixture)
        self.assertLess(result['maximum_CG_xy_error_m'],1e-12)
        self.assertLess(result['maximum_yaw_error_rad'],1e-12)
        for index in [0,1]:
            altered=copy.deepcopy(fixture);altered[4][3,index]+=.001
            with self.assertRaises(ValueError):self.checked(altered)

    def test_route_loading_warmup_sampler_and_heading_mismatches_fail_closed(self):
        changes=[lambda f:f[1]['start'].__setitem__(0,26.),lambda f:f[1].update(yaw=.8),
            lambda f:f[3].update(warmup_s=.1),lambda f:f[3].update(mass_kg=1.),
            lambda f:f[3]['fluid_sampler'].update(field_hz=60),lambda f:f[2].update(speed_command_mps=4.)]
        for change in changes:
            fixture=self.fixture();change(fixture)
            with self.subTest(change=change),self.assertRaises(ValueError):self.checked(fixture)

    def test_source_set_checksums_and_parent_paths_are_strict(self):
        folder=ROOT/'Saved/Diagnostics';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            root=Path(temporary);p=root/'source.py';p.write_bytes(b'old force source');h=hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(source_gate({'source.py':h},['source.py'],root),{'source.py':h})
            with self.assertRaises(ValueError):source_gate({'source.py':h},['source.py','unrecorded.py'],root)
            p.write_bytes(b'changed force source')
            with self.assertRaises(ValueError):source_gate({'source.py':h},['source.py'],root)
            with self.assertRaises(ValueError):bound_file(root,'../outside',h,1024)

    def test_copied_histories_preserve_bytes_and_array_fingerprints_include_type_shape(self):
        folder=ROOT/'Saved/Diagnostics';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            root=Path(temporary);source=root/'parent.bin';source.write_bytes(bytes(range(64)));old=source.read_bytes();h=hashlib.sha256(old).hexdigest()
            copied(source,root/'child/copy.bin',h)
            self.assertEqual(source.read_bytes(),old);self.assertEqual((root/'child/copy.bin').read_bytes(),old)
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError):copied(source,root/'invalid.bin',h)
            self.assertFalse((root/'invalid.bin').exists())
        a=np.array([1.,2.],dtype='<f8')
        self.assertNotEqual(canonical(compact(a)),canonical(compact(a.reshape(1,2))))
        self.assertNotEqual(canonical(compact(a)),canonical(compact(a.astype('<f4'))))

    def test_composed_child_cannot_silently_truncate_original_parent_ancestry(self):
        folder=ROOT/'Saved/Diagnostics';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            parent=Path(temporary)
            (parent/'manifest.json').write_text('{"schema_version":3,"seakeeping_mode":"spectral_pressure","ship_history_reuse":{"passed":true}}')
            with self.assertRaisesRegex(ValueError,'original force-integration parent'):
                audit_parent(parent,ROOT/'data/scenes/open_ocean_alaska_extreme.json')

    def test_new_aircraft_never_enters_reused_ship_family_or_mutates_parent_bytes(self):
        # Isolate composition from the expensive physical gate (tested against
        # the actual parent separately). Exercise real binary/file writes and
        # family membership while replacing only aircraft generation/pressure.
        from fleet_assets import load_catalog
        from fleet_replay import load
        catalog,catalog_sha=load_catalog();raw_catalog=(ROOT/'data/assets/vehicles/fleet_catalog.json').read_bytes()
        folder=ROOT/'Saved/Diagnostics';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            base=Path(temporary);parent=base/'parent';parent.mkdir();output=base/'child'
            ships=[dict(id='ship_0000',**{'class':'ship'},visual_model='Workboat',fleet_role='boat'),
                   dict(id='ship_0001',**{'class':'ship'},visual_model='CargoShip',fleet_role='large_ship')]
            original=dict(schema_version=3,actors=ships+[dict(id='aircraft_0000',**{'class':'aircraft'},visual_model='Aircraft',fleet_role='aircraft')],
                ships=1,large_ships=1,aircraft=1,requested_models=dict(boat=None,large_ship=None,aircraft='Aircraft'),
                ship_fleet=[dict(actor_id=s['id'],model_id=s['visual_model'],role=s['fleet_role'],request_index=i) for i,s in enumerate(ships)],
                utc='2026-01-15T22:00:00Z',limitations=[],generator_sources={},backend_provenance=dict(installed_versions={}),
                seakeeping_environment_file='seakeeping_environment.json',sample_hz=120)
            (parent/'manifest.json').write_text(json.dumps(original));(parent/'fleet.bin').write_bytes(b'original immutable parent')
            (parent/'seakeeping_environment.json').write_text('{}')
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()}
            original['binary_sha256']=files['fleet.bin']
            states=np.zeros((3,3,13));states[:,:,9]=1;states[:,:,0]=[1.,2.,3.]
            checked=dict(manifest=original,states=states,times=np.arange(3)/120,rng=np.random.default_rng(42),
                catalog=catalog,catalog_sha=catalog_sha,parent_catalog_bytes=raw_catalog,files=files,report=dict(passed=True))
            poses=np.zeros((3,7));poses[:,0]=9;poses[:,6]=1;xml=b'<independent-test-model/>'
            metadata=dict(_flight_model_xml=xml,flight_model_xml_sha256=hashlib.sha256(xml).hexdigest(),flight_profile_id='generic_light_aircraft')
            with patch('compose_cached_fleet.audit_parent',return_value=checked),patch('prepare_fleet.aircraft_states',return_value=(poses,metadata)),patch('validate_spectral_pressure.validate',return_value=dict(passed=True)):
                manifest=compose(parent,output,ROOT/'data/scenes/open_ocean_alaska_extreme.json')
            replay,_=load(output/'fleet.bin',manifest['binary_sha256'])
            self.assertEqual(manifest['ship_history_reuse']['reused_ship_ids'],['ship_0000','ship_0001'])
            self.assertTrue(manifest['ship_history_reuse']['force_integration_reexecuted'] is False)
            self.assertEqual(replay[:,:2].tobytes(),states[:,:2].tobytes())
            self.assertFalse(np.array_equal(replay[:,2],states[:,2]))
            self.assertEqual((parent/'fleet.bin').read_bytes(),b'original immutable parent')
            self.assertEqual((output/'ship_cache_parent/manifest.json').read_bytes(),(parent/'manifest.json').read_bytes())


if __name__=='__main__':unittest.main()
