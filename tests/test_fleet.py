import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_fleet import prepare,NavigableWater,digest,water_levels,surface_attitude
from fleet_replay import load,at
from scipy.spatial.transform import Rotation
import copy
import csv
from fleet_assets import load_catalog,resolve
from flight_profiles import load as load_profile,validate as validate_profile
from fleet_replay import validate_bindings

class FleetTests(unittest.TestCase):
    def test_catalog_growth_keeps_bounded_ingestion_and_export_audit(self):
        import hashlib
        from unittest.mock import patch
        from fleet_assets import CATALOG_BYTE_LIMIT
        raw=json.dumps(dict(schema_version=1,models={'Test':{}})).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fleet_visuals.json'
            # Larger than the former1MiB ceiling, through the new4MiB bound.
            for size in [1024**2+1,CATALOG_BYTE_LIMIT]:
                data=raw+b' '*(size-len(raw));path.write_bytes(data)
                with patch('fleet_assets.CATALOG',path):
                    catalog,sha=load_catalog()
                self.assertEqual(set(catalog['models']),{'Test'})
                self.assertEqual(sha,hashlib.sha256(data).hexdigest())
            data+=b' ';path.write_bytes(data)
            with patch('fleet_assets.CATALOG',path),self.assertRaisesRegex(ValueError,'bounds'):
                load_catalog()
            sha=hashlib.sha256(data).hexdigest()
            manifest=dict(fleet_provenance=dict(schema_version=2,visual_catalog_sha256=sha),fleet_visual_catalog_sha256=sha)
            with self.assertRaisesRegex(ValueError,'catalog checksum'):
                validate_bindings(Path(tmp),manifest)

    def scene(self,folder,bottom=-30):
        path=folder/'bottom.npz';np.savez(path,navd88_m=np.full((101,101),bottom,dtype=float))
        terrain={'west_m':-500,'east_m':500,'north_m':500,'south_m':-500,'width':101,'height':101,'heights_m':[bottom]*10201}
        return {'origin':{'latitude':47.5,'longitude':-122.4,'altitude_m':0},'terrain':terrain,'buildings':[],
                'coast':{'water_surface_local_m':0,'water_polygons':[[[-500,-500],[-500,500],[500,500],[500,-500]]]},
                'terrain_bathymetry':{'file':str(path),'sha256':digest(path)}}

    def test_mixed_repeatability_and_coordinate_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)))
            first=prepare(scene,root/'first',ships=1,aircraft=1,large_ships=1,duration=.2,seed=-42,static_water=True)
            second=prepare(scene,root/'second',ships=1,aircraft=1,large_ships=1,duration=.2,seed=-42,static_water=True)
            self.assertEqual(first['binary_sha256'],second['binary_sha256'])
            values,step=load(root/'first/fleet.bin',first['binary_sha256'])
            self.assertEqual(values.shape[1],3)
            for actor in range(3):
                state=at(values,step,actor,.13);h=1e-6
                finite=(at(values,step,actor,.13+h)[:3]-at(values,step,actor,.13-h)[:3])/(2*h)
                np.testing.assert_allclose(finite,state[3:6],atol=1e-6)
                forward=Rotation.from_quat(state[6:10]).apply([1,0,0])
                # Yaw direction agrees with motion for both NED flight and ENU hull adapters.
                self.assertGreater(forward[:2]@state[3:5]/np.linalg.norm(state[3:5]),.99)
            self.assertGreater(values[0,2,2],100)
            self.assertLess(abs(values[:,0,2]).max(),.16)

    def test_depth_and_bounds_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);s=self.scene(root,bottom=-3);water=NavigableWater(s,0)
            water.for_hull(7);self.assertFalse(water.safe(np.array([[0,0]]),76)[0])
            water.for_hull(1.5);self.assertTrue(water.safe(np.array([[0,0]]),15)[0])
            self.assertFalse(water.safe(np.array([[1000,0]]),15)[0])
            with self.assertRaisesRegex(ValueError,'Cannot fit'):water.route(18,5,1.5,1000,np.random.default_rng(1),[])
            s['terrain_bathymetry']['sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'verified'):NavigableWater(s,0)

    def test_tide_coverage_and_continuity(self):
        scene={'origin':{'altitude_m':5},'coast':{'water_surface_local_m':-5},'coastal_tides':{'status':'ready','samples':[[0,1.0004],[10,2.0004]]}}
        np.testing.assert_allclose(water_levels(scene,'1970-01-01T00:00:00Z',np.array([0,5,10])),[1.0004,1.5004,2.0004])
        with self.assertRaisesRegex(ValueError,'cover'):water_levels(scene,'1970-01-01T00:00:00Z',np.array([0,11]))
        np.testing.assert_array_equal(water_levels(scene,'1970-01-01T00:00:00Z',np.array([0,11]),True),[0,0])

    def test_limits(self):
        for counts in [(33,0,0),(-1,1,0),(0,0,0)]:
            with self.assertRaises(ValueError):prepare('missing','unused',ships=counts[0],aircraft=counts[1],large_ships=counts[2])
        with self.assertRaisesRegex(ValueError,'512 MiB'):prepare('missing','unused',ships=16,aircraft=16,duration=3600)

    def test_selected_jet_has_own_geometry_profile_and_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)))
            result=prepare(scene,root/'clip',ships=0,aircraft=1,duration=.2,static_water=True,aircraft_model='NASA_GlobalHawk')
            actor=result['actors'][0];self.assertEqual(actor['visual_model'],'NASA_GlobalHawk')
            self.assertEqual((actor['length_m'],actor['beam_m']),(13.5,35.4))
            self.assertEqual(actor['flight_profile_id'],'hale_jet_prior_v1')
            model=result['flight_models'][0];self.assertEqual(digest(root/'clip'/model['model_xml_file']),model['model_xml_sha256'])
            self.assertEqual(actor['flight_profile'],model['profile'])
            values,step=load(root/'clip/fleet.bin',result['binary_sha256']);self.assertGreater(np.linalg.norm(values[0,0,3:6]),110)
            self.assertNotIn('Propeller',load_catalog()[0]['models'][actor['visual_model']]['parts'])

    def test_model_resolution_rejects_wrong_role_and_mismatched_physics(self):
        catalog,_=load_catalog()
        for model,role in [('NASA_GlobalHawk','boat'),('Workboat','aircraft'),('missing','aircraft'),('../Aircraft','aircraft')]:
            with self.assertRaises(ValueError):resolve(catalog,model,role)
        for field,value in [('beam_m',12),('height_m',float('nan')),('playback_ready',False)]:
            bad=copy.deepcopy(catalog);bad['models']['NASA_GlobalHawk'][field]=value
            with self.assertRaises(ValueError):resolve(bad,'NASA_GlobalHawk','aircraft')
        bad=copy.deepcopy(catalog);bad['models']['NASA_GlobalHawk']['parts']['Body']['position_flu_m']=[1,0,0]
        with self.assertRaises(ValueError):resolve(bad,'NASA_GlobalHawk','aircraft')

    def test_multi_axis_rotors_and_bounded_signed_speed(self):
        from fleet_articulations import validate_parts
        catalog,_=load_catalog();parts=catalog['models']['NASA_GlobalHawk']['parts']
        rotor=copy.deepcopy(catalog['models']['Aircraft']['parts']['Propeller'])
        for name,axis,rpm in [('Left',[1,0,0],1700),('Right',[1,0,0],-1700),('Main',[0,0,1],400),('Tail',[0,1,0],2200)]:
            parts[name]=dict(rotor,motion='rotor',axis_flu=axis,spin_rpm=rpm,phase_rad=.3)
        resolve(catalog,'NASA_GlobalHawk','aircraft')
        for field,value in [('axis_flu',[1,0,1]),('axis_flu',[0,0,0]),('axis_flu',[True,0,0]),('spin_rpm',float('nan')),('spin_rpm',0),('spin_rpm',10001),('spin_rpm',True),('phase_rad',7),('motion','static')]:
            with self.subTest(field=field,value=value):
                bad=copy.deepcopy(parts);bad['Left'][field]=value
                with self.assertRaises(ValueError):validate_parts(bad,True)
        for bad in [dict(parts,left=parts['Left']),dict(parts,propeller=parts['Left']),dict(Body=parts['Body'],**{'Rotor'+str(i):parts['Left'] for i in range(17)})]:
            with self.assertRaises(ValueError):validate_parts(bad,True)
        with self.assertRaises(ValueError):validate_parts(parts,False)

    def test_rotor_recording_matches_catalog_and_rejects_substitutions(self):
        from fleet_articulations import articulation_id
        # Synthetic native proof tests the acceptance boundary, not UE execution.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)));clip=root/'clip'
            spec=prepare(scene,clip,ships=0,aircraft=1,duration=.1,static_water=True,aircraft_model='NASA_GlobalHawk')
            catalog,_=load_catalog();model=catalog['models']['NASA_GlobalHawk'];actor=spec['actors'][0]
            base=catalog['models']['Aircraft']['parts']['Propeller']
            model['parts'].update(Left=dict(base,motion='rotor',axis_flu=[1,0,0],spin_rpm=-1700,position_flu_m=[1,3,0]),Main=dict(base,motion='rotor',axis_flu=[0,0,1],spin_rpm=400,phase_rad=.3,position_flu_m=[0,0,2]))
            (clip/'fleet_visuals.json').write_text(json.dumps(catalog));spec['visual_catalog_sha256']=digest(clip/'fleet_visuals.json')
            proof=dict(id=actor['id'],model_id=actor['visual_model'],length_m=model['length_m'],beam_m=model['beam_m'],root_scale=[1,1,1],propeller_active=True,
                parts=[dict(name=n,mesh_path=p['path'],**{k:p[k] for k in ['position_flu_m','bounds_origin_cm','bounds_extent_cm']}) for n,p in model['parts'].items()])
            rotors=[dict(id=articulation_id(actor['id'],n),parent_id=actor['id'],part_name=n,rpm=p['spin_rpm'],phase_rad=p.get('phase_rad',0),axis_flu=p['axis_flu'],pivot_flu_m=p['position_flu_m']) for n,p in model['parts'].items() if n!='Body']
            manifest=dict(fleet_provenance=spec,fleet_visual_catalog_sha256=spec['visual_catalog_sha256'],fleet_visual_assignments=[proof],fleet_articulations=rotors)
            self.assertEqual(validate_bindings(clip,manifest)['propellers'],2)
            for field,value in [('rpm',1700),('axis_flu',[0,1,0]),('phase_rad',.2),('pivot_flu_m',[2,3,0]),('parent_id','other'),('part_name','Main')]:
                bad=copy.deepcopy(manifest);bad['fleet_articulations'][0][field]=value
                with self.assertRaises(ValueError,msg=field):validate_bindings(clip,bad)
            bad=copy.deepcopy(manifest);bad['fleet_articulations'].append(copy.deepcopy(rotors[0]))
            with self.assertRaises(ValueError):validate_bindings(clip,bad)

    def test_all_available_aircraft_can_prepare_a_matching_clip(self):
        catalog,_=load_catalog()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)))
            for identifier,row in catalog['models'].items():
                if row.get('fleet_role')!='aircraft' or not row.get('playback_ready'):continue
                with self.subTest(model=identifier):
                    clip=prepare(scene,root/identifier,ships=0,aircraft=1,duration=.1,static_water=True,aircraft_model=identifier)
                    actor=clip['actors'][0]
                    self.assertEqual(actor['pose_reference'],row['reference'])
                    self.assertEqual(actor['flight_profile_id'],row['trajectory_profile'])
                    self.assertEqual(actor['visual_model'],identifier)
                    self.assertTrue(clip['audit']['passed'])

    def test_profile_validation_rejects_nonphysical_and_legacy_overrides(self):
        for field,value in [('mass_kg',float('nan')),('inertia_kg_m2',[1,1,10]),('accepted_speed_range_mps',[150,80]),('maximum_thrust_n',0),('wing_span_m',129)]:
            bad=load_profile('hale_jet_prior_v1');bad[field]=value
            with self.assertRaises(ValueError):validate_profile(bad)
        bad=load_profile('generic_light_aircraft');bad['mass_kg']=8000
        with self.assertRaisesRegex(ValueError,'Legacy'):validate_profile(bad)

    def test_visual_beams_remain_bounded_for_aircraft_and_ships(self):
        profile=load_profile('hale_jet_prior_v1');profile['wing_span_m']=97.5106
        validate_profile(profile)
        catalog,_=load_catalog();catalog['models']['Workboat']['beam_m']=129
        with self.assertRaisesRegex(ValueError,'beam'):resolve(catalog,'Workboat','boat')

    def test_recorded_bindings_reject_mesh_profile_and_xml_substitutions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)));clip=root/'clip'
            spec=prepare(scene,clip,ships=0,aircraft=1,duration=.1,static_water=True,aircraft_model='NASA_GlobalHawk')
            from fleet_assets import CATALOG
            (clip/'fleet_visuals.json').write_bytes(CATALOG.read_bytes());model=load_catalog()[0]['models']['NASA_GlobalHawk'];actor=spec['actors'][0]
            assignment={'id':actor['id'],'model_id':'NASA_GlobalHawk','length_m':model['length_m'],'beam_m':model['beam_m'],'root_scale':[1,1,1],
                'propeller_active':False,'parts':[dict(name=name,mesh_path=p['path'],**{k:p[k] for k in ['position_flu_m','bounds_origin_cm','bounds_extent_cm']}) for name,p in model['parts'].items()]}
            manifest=dict(fleet_provenance=spec,fleet_visual_catalog_sha256=spec['visual_catalog_sha256'],fleet_visual_assignments=[assignment],fleet_articulations=[])
            self.assertTrue(validate_bindings(clip,manifest)['actual_native_meshes_verified'])
            for mutation in ['mesh','scale','profile','articulation','xml_path']:
                bad=copy.deepcopy(manifest)
                if mutation=='mesh':bad['fleet_visual_assignments'][0]['parts'][0]['mesh_path']='/Game/Vehicles/Wrong'
                elif mutation=='scale':bad['fleet_visual_assignments'][0]['root_scale']=[2,2,2]
                elif mutation=='profile':bad['fleet_provenance']['actors'][0]['flight_profile']['mass_kg']*=2
                elif mutation=='articulation':bad['fleet_articulations']=[{'id':actor['id']+'_propeller'}]
                else:bad['fleet_provenance']['flight_models'][0]['model_xml_file']='../outside.xml'
                with self.assertRaises(ValueError,msg=mutation):validate_bindings(clip,bad)
            xml=clip/spec['flight_models'][0]['model_xml_file'];xml.write_bytes(xml.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'checksum'):validate_bindings(clip,manifest)

    def test_fast_aircraft_csv_clock_rounding(self):
        # Synthetic recorder output exercises the reader's clock precision;
        # this is not evidence of Unreal execution.
        from fleet_replay import validate_run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scene=root/'scene.json';scene.write_text(json.dumps(self.scene(root)));clip=root/'clip'
            spec=prepare(scene,clip,ships=0,aircraft=1,duration=.1,static_water=True,aircraft_model='NASA_GlobalHawk')
            spec['schema_version']=1;values,step=load(clip/'fleet.bin');tracks=[];poses=[]
            for frame in range(3):
                state=at(values,step,0,frame/30);common=dict(frame=str(frame),time_s=f'{frame/30:.9f}',target_id=spec['actors'][0]['id'])
                tracks.append(dict(common,**{'class':'aircraft'},**{key:f'{value:.6f}' for key,value in zip(['east_m','north_m','up_m','velocity_east_mps','velocity_north_mps','velocity_up_mps'],state[:6])}))
                poses.append(dict(common,**{key:f'{value:.12f}' for key,value in zip(['east_m','north_m','up_m','qx','qy','qz','qw','angular_east_rad_s','angular_north_rad_s','angular_up_rad_s'],np.r_[state[:3],state[6:]])}))
            with (clip/'fleet_poses.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=poses[0].keys());writer.writeheader();writer.writerows(poses)
            self.assertTrue(validate_run(clip,dict(fleet_provenance=spec,sample_hz=30),tracks)['passed'])
            tracks[1]['time_s']='0.0333334'
            # Keep identity fields equal, so the clock check is the failure.
            poses[1]['time_s']=tracks[1]['time_s']
            with (clip/'fleet_poses.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=poses[0].keys());writer.writeheader();writer.writerows(poses)
            with self.assertRaisesRegex(ValueError,'clock'):validate_run(clip,dict(fleet_provenance=spec,sample_hz=30),tracks)

if __name__=='__main__':unittest.main()
