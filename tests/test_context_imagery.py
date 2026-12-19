import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import context_imagery as adapter


class ContextImageryTests(unittest.TestCase):
    def test_swiss_and_global_keep_their_provider_and_year(self):
        for profile,target,year_key in [('swiss_open','download_swiss','imagery_preferred_product_year'),('global_baseline','download_global','imagery_year')]:
            scene={'raster_profile':{'id':profile,year_key:2023}}
            with patch.object(adapter,target,return_value=('file',{})) as call,patch.object(adapter,'download_naip') as naip:
                self.assertEqual(adapter.download(scene,[1,2,3,4],4096,'cache'),('file',{}))
                call.assert_called_once_with('imagery',[1,2,3,4],4096,'cache',2023);naip.assert_not_called()

    def test_united_states_uses_dated_windows_without_modifying_finer_core(self):
        scene={'terrain':{'imagery_source':{'provider':'DRCOG DRAPP 2022','native_resolution_m':.0762}}};original=copy.deepcopy(scene)
        with patch.object(adapter,'download_naip',return_value=('dated',{'provider':'NAIP'})) as call,patch.object(adapter,'imagery_mosaic') as fallback:
            self.assertEqual(adapter.download(scene,[1,2,3,4],4096,'cache')[0],'dated');fallback.assert_not_called()
            call.assert_called_once_with([1,2,3,4],4096,'cache');self.assertEqual(scene,original)

    def test_fallback_records_loss_of_date_control_without_secret_error_text(self):
        for size,target in [(4096,'imagery_mosaic'),(2048,'download_service')]:
            meta={'provider':'USGS','sha256':'original'}
            with patch.object(adapter,'download_naip',side_effect=RuntimeError('https://source/?sig=secret')),patch.object(adapter,target,return_value=('fallback',meta)):
                path,result=adapter.download({},[1,2,3,4],size,'cache')
                self.assertEqual(path,'fallback');self.assertEqual(result['provider'],'USGS');self.assertNotIn('secret',str(result))
                self.assertIn('not pinned',result['source_selection_warning']['fallback']);self.assertNotIn('source_selection_warning',meta)

    def test_fallback_failure_and_programming_errors_are_not_hidden(self):
        with patch.object(adapter,'download_naip',side_effect=RuntimeError()),patch.object(adapter,'imagery_mosaic',side_effect=ValueError('coverage')):
            with self.assertRaisesRegex(ValueError,'coverage'):adapter.download({},[1,2,3,4],4096,'cache')
        with patch.object(adapter,'download_naip',side_effect=KeyError('schema')):
            with self.assertRaises(KeyError):adapter.download({},[1,2,3,4],4096,'cache')
        with self.assertRaises(ValueError):adapter.download({},[1,2,3,4],8192,'cache')

if __name__=='__main__':unittest.main()
