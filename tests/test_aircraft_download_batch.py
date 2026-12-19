import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from intake_aircraft_download_batch import collect,html_grant


class DownloadBatchTests(unittest.TestCase):
    def test_new_html_notice_does_not_invent_author(self):
        notice='<title>69242 - Plane - Downloaded from Blend Swap</title><article class="license"><h3>Released under <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0</a></h3></article>'
        r=html_grant({'69242 - LICENSE.html':notice})
        self.assertEqual(r['license_id'],'CC0-1.0');self.assertIsNone(r['author'])

    def test_loose_duplicate_and_missing_grant_remain_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);incoming=root/'incoming';incoming.mkdir()
            for name in ['Test plane.blend','Test plane (1).blend']:(incoming/name).write_bytes(b'BLENDER-v300model')
            report=collect(incoming,dict(results=[]),root)
            self.assertTrue(report['passed']);self.assertEqual(report['unique_new_models'],1)
            self.assertEqual(len(report['duplicates']),1)
            r=report['results'][0];self.assertIsNone(r['rights']['license_id']);self.assertFalse(r['runtime_admitted'])
            self.assertEqual((incoming/'Test plane.blend').read_bytes(),b'BLENDER-v300model')

    def test_archive_evidence_wins_and_baseline_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);incoming=root/'incoming';incoming.mkdir();model=b'BLENDER-v300model'
            with zipfile.ZipFile(incoming/'Aircraft.zip','w') as z:
                z.writestr('plane.blend',model)
                z.writestr('BLENDSWAP_LICENSE.txt','Thank you for downloading "Aircraft" by Author\nhttps://blendswap.com/blend/123\nhttps://creativecommons.org/licenses/by/3.0/')
            (incoming/'Aircraft.blend').write_bytes(model)
            result=collect(incoming,dict(results=[]),root)
            self.assertEqual(result['containers'],1);self.assertEqual(result['observed_grant_containers'],1)
            original=json.dumps(result)
            again=collect(incoming,result,root)
            self.assertEqual(again['unique_new_models'],0);self.assertEqual(json.dumps(result),original)

    def test_unsafe_archive_is_rejected_without_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);incoming=root/'incoming';incoming.mkdir()
            with zipfile.ZipFile(incoming/'Unsafe.zip','w') as z:z.writestr('../outside.blend',b'model')
            result=collect(incoming,dict(results=[]),root)
            self.assertFalse(result['passed']);self.assertEqual(result['unique_new_models'],0)
            self.assertFalse((root/'outside.blend').exists())

    def test_html_license_and_nonportable_evidence_name(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);incoming=root/'incoming';incoming.mkdir()
            notice='<title>Test &amp; Plane by Someone - 123 - Creative Commons License</title><div class="license"><a href="http://creativecommons.org/licenses/by-nc/3.0">Grant</a></div>'
            with zipfile.ZipFile(incoming/'Aircraft.zip','w') as z:
                z.writestr('plane.blend',b'model');z.writestr('123 - "Plane" / License.html',notice)
            result=collect(incoming,dict(results=[]),root)
            self.assertTrue(result['passed']);r=result['results'][0]
            self.assertEqual(r['rights']['license_id'],'CC-BY-NC-3.0')
            self.assertEqual(r['rights']['title'],'Test & Plane')
            evidence=next(f for f in r['files'] if f['file'].endswith('.html'))
            self.assertIn('"Plane"',evidence['archive_entry'])
            self.assertEqual((root/evidence['file']).read_text(),notice)
            self.assertFalse(r['source_redistribution_review_complete'])
