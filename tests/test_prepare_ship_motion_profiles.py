"""Synthetic staging-contract rejection tests; no FBX geometry or GPU proof."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_ship_motion_profiles import ROOT,digest,plan,stage


class PrepareShipMotionProfiles(unittest.TestCase):
    def fixture(self,folder):
        body=ROOT/'data/assets/vehicles/original_fleet/Workboat.fbx'
        manifest=dict(schema_version=1,id='Ship_Test',asset_class='ship',passed=True,runtime_admission_allowed=True,
            parts={'Body':dict(file=body.relative_to(ROOT).as_posix(),sha256=digest(body))},
            rights=dict(license_id='CC0-1.0',conflicting_terms=False,third_party_rights_pending=False),
            pack_decision=dict(allowed=True,commercial_use=True),credits=dict(notice='Synthetic test fixture only'),
            ship_reference=dict(candidate_profile_asset_id='Source_Test',waterline_flu_m=0,source_hull_reference=['Hull'],draft_m=.6,hull_length_m=8,hull_beam_measured_m=2),
            geometry=dict(reference_bounds_flu_m=[[-4,-1,-.6],[4,1,.8]],dimensions_flu_m=[8,2,1.4]))
        profile=dict(asset_id='Source_Test',proposed_runtime_model_id='Ship_Test',verified_fields=[],vessel_class='generic_test',motion_gate='surface_only',initial_speed_command_mps=1.7,
            visual_scale=dict(length_overall_m=8),scenario_hull=dict(length_m=7.6,beam_m=1.9,draft_m=.6,block_coefficient=.5,length_basis='explicit prior',beam_basis='explicit prior',draft_basis='explicit prior'))
        manifest_file=folder/'manifest.json';profiles=folder/'profiles.json';report=folder/'conversion.json'
        manifest_file.write_text(json.dumps(manifest),encoding='utf-8');profiles.write_text(json.dumps(dict(models=[profile])),encoding='utf-8')
        report.write_text(json.dumps(dict(complete=True,errors=[],results=[dict(id='Ship_Test',passed=True,manifest=dict(file=manifest_file.relative_to(ROOT).as_posix(),sha256=digest(manifest_file)))])),encoding='utf-8')
        return manifest,manifest_file,profiles,report

    def test_explicit_nonadmitting_hash_bound_patch(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='motion_staging_test_',dir=base) as temporary:
            folder=Path(temporary);_,_,profiles,report=self.fixture(folder)
            with self.assertRaisesRegex(ValueError,'Explicit acceptance'):stage(report,profiles,folder/'output')
            result=stage(report,profiles,folder/'output',accept_scenario_proxies=True)
            self.assertFalse(result['runtime_admitted']);self.assertEqual(result['force_verification']['status'],'not_run; actual prepared clip required')
            row=result['models'][0];self.assertEqual(row['dimensions']['beam_m'],2)
            self.assertEqual(row['dimensions']['longitudinal_panels'],32)
            patch=json.loads((folder/'output/admission_patch.json').read_bytes())['models']['Ship_Test']
            self.assertEqual(patch['expected_body']['sha256'],digest(ROOT/row['prepared_fbx']))
            self.assertEqual(patch['hydrodynamic_hull']['sha256'],digest(ROOT/patch['hydrodynamic_hull']['file']))
            self.assertLess(row['proxy_bytes'],1024*1024)
            with self.assertRaisesRegex(ValueError,'new output'):stage(report,profiles,folder/'output',accept_scenario_proxies=True)

    def test_final_manifest_draft_rights_and_hash_guards(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='motion_staging_test_',dir=base) as temporary:
            folder=Path(temporary);original,manifest_file,profiles,report=self.fixture(folder)
            original_report=json.loads(report.read_bytes())
            for change in ('incomplete','stale_manifest','stale_fbx','old_draft','wrong_identity','rights_pending','no_attribution'):
                manifest=copy.deepcopy(original);control=copy.deepcopy(original_report)
                if change=='incomplete':control['complete']=False
                elif change=='stale_fbx':manifest['parts']['Body']['sha256']='0'*64
                elif change=='old_draft':manifest['ship_reference']['draft_m']=.45
                elif change=='wrong_identity':manifest['ship_reference']['candidate_profile_asset_id']='Other'
                elif change=='rights_pending':manifest['rights']['third_party_rights_pending']=True
                elif change=='no_attribution':manifest['rights']['license_id']='CC-BY-3.0'
                manifest_file.write_text(json.dumps(manifest),encoding='utf-8')
                control['results'][0]['manifest']['sha256']=digest(manifest_file) if change!='stale_manifest' else '0'*64
                report.write_text(json.dumps(control),encoding='utf-8')
                with self.subTest(change=change),self.assertRaises(ValueError):plan(report,profiles)

    def test_truncated_visual_requires_explicit_source_plane_proof(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='motion_staging_test_',dir=base) as temporary:
            folder=Path(temporary);original,manifest_file,profiles,report=self.fixture(folder)
            control=json.loads(report.read_bytes())
            original['geometry']['reference_bounds_flu_m'][0][2]=-.2
            original['ship_reference'].update(waterline_mode='explicit_source_plane',source_waterline_up_units=0,
                truncated_visual_hull=True,reference_visual_keel_depth_m=.2,origin_basis='Explicit synthetic source plane; not a measured waterline')
            def save(data):
                manifest_file.write_text(json.dumps(data),encoding='utf-8');control['results'][0]['manifest']['sha256']=digest(manifest_file);report.write_text(json.dumps(control),encoding='utf-8')
            save(original);self.assertEqual(plan(report,profiles)[0]['dimensions']['draft_m'],.6)
            for field,value in [('truncated_visual_hull',False),('waterline_mode','keel_plus_scenario_draft'),('reference_visual_keel_depth_m',.3),('source_waterline_up_units',1)]:
                changed=copy.deepcopy(original);changed['ship_reference'][field]=value;save(changed)
                with self.subTest(field=field),self.assertRaises(ValueError):plan(report,profiles)

    def test_explicit_underwater_beam_prior_keeps_visual_envelope(self):
        base=ROOT/'Saved/Diagnostics';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='motion_staging_test_',dir=base) as temporary:
            folder=Path(temporary);_,_,profiles,report=self.fixture(folder)
            data=json.loads(profiles.read_bytes());hull=data['models'][0]['scenario_hull'];hull.update(beam_m=1.4,beam_mode='explicit_underwater_prior',beam_basis='Unverified scenario underwater prior; selected visual envelope includes wider appendages')
            profiles.write_text(json.dumps(data),encoding='utf-8');row=plan(report,profiles)[0]
            self.assertEqual(row['dimensions']['beam_m'],1.4);self.assertEqual(row['visual_envelope_m'][1],2)
            hull['beam_mode']='published_hull_beam';profiles.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'unverified'):plan(report,profiles)


if __name__=='__main__':unittest.main()
