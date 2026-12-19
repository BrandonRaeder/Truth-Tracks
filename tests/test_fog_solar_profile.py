"""Original MIT negative provenance controls; no synthetic GPU proof."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from fog_solar_profile import prepare_profile, native_arguments, verify_native_profile


class FogSolarProfileTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / 'tmp/fog_solar_profile_tests'
        folder.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=folder)
        self.root = Path(self.temp.name)
        self.cache = self.root / 'Saved/cache'
        (self.cache / 'Private').mkdir(parents=True)
        # Policy tests use synthetic bytes, never copied proprietary shaders or
        # an ignored machine-local cache. Actual compiled rendering is tested
        # separately by the native HDR fixture.
        payloads={name:('unit fixture '+name).encode() for name in
                  ('ForwardLightingCommon.ush','BasePassPixelShader.usf','VolumetricFog.usf','TruthFogSolar.ush')}
        hashes={name:hashlib.sha256(data).hexdigest() for name,data in payloads.items()}
        self.pins=patch.dict('fog_solar_profile.PATCHES',hashes,clear=True)
        self.pins.start()
        self.addCleanup(self.pins.stop)
        manifest=dict(version='truthtracks_local_fog_solar_shader_mirror_v1',generation_passed=True,
            mapped=False,activated=False,proposed_virtual_mapping='/Engine/Private',
            engine_build=dict(MajorVersion=5,MinorVersion=8,PatchVersion=3,Changelist=58210709),
            generated_private_directory=str(self.cache/'Private'),original_helper_sha256=hashes['TruthFogSolar.ush'],
            generated_files={name:dict(bytes=len(data),sha256=hashes[name]) for name,data in payloads.items()})
        for name,data in payloads.items():(self.cache/'Private'/name).write_bytes(data)
        self.file = self.cache / 'manifest.json'
        self.file.write_text(json.dumps(manifest))
        helper = self.root / 'Plugins/TruthFogSolar/Shaders/TruthFogSolar.ush'
        helper.parent.mkdir(parents=True)
        helper.write_bytes(payloads['TruthFogSolar.ush'])
        self.profile = prepare_profile('Saved/cache', self.root)

    def tearDown(self):
        self.temp.cleanup()

    def marker(self, sha=None, cache=None):
        return '[2026.10.17-22.00.00:000][  0]LogTemp: Display: TruthFogSolar profile=1 manifest_sha256=' + (sha or self.profile['manifest_sha256']) + ' cache=' + str(cache or self.cache) + ' matched_extinction_scale=0.9609060278364028; radiometric acceptance pending\n'

    def test_default_off_and_actual_matching_profile_are_distinct(self):
        self.assertIsNone(prepare_profile(None, self.root))
        self.assertEqual(native_arguments(None), [])
        self.assertFalse(verify_native_profile('ordinary log', None, self.root)['enabled'])
        self.assertEqual(native_arguments(self.profile), ['-TTFogSolarShaderCache=' + self.cache.as_posix()])
        result = verify_native_profile(self.marker(), self.profile, self.root)
        self.assertTrue(result['native_startup_verified'])
        self.assertFalse(result['radiometry_verified'])
        self.assertEqual(result['actual_profile'], 1)

    def test_missing_wrongsha_duplicate_and_unsolicited_marker_fail(self):
        for text in ('no activation', self.marker('0' * 64), self.marker() * 2,
                     'LogTemp: Fatal: TruthFogSolar profile rejected: bad source'):
            with self.assertRaises(ValueError):
                verify_native_profile(text, self.profile, self.root)
        with self.assertRaisesRegex(ValueError, 'Unexpected native'):
            verify_native_profile(self.marker(), None, self.root)

    def test_cache_escape_and_missing_manifest_are_rejected(self):
        for cache in (self.root / 'outside', '', 'Saved/cache\nforged', 'Saved/cache"forged'):
            with self.assertRaises(ValueError):
                prepare_profile(cache, self.root)
        other = self.root / 'Saved/missing'
        other.mkdir()
        with self.assertRaisesRegex(ValueError, 'Missing/oversized'):
            prepare_profile(other, self.root)
        with self.assertRaises(ValueError):
            verify_native_profile(self.marker(cache=self.root / 'outside'), self.profile, self.root)

    def test_manifest_mutation_or_critical_shader_corruption_fails(self):
        self.file.write_bytes(self.file.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'changed after launch'):
            verify_native_profile(self.marker(), self.profile, self.root)
        shader = self.cache / 'Private/TruthFogSolar.ush'
        shader.write_bytes(shader.read_bytes() + b'corrupted')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            prepare_profile(self.cache, self.root)


if __name__ == '__main__':
    unittest.main()
