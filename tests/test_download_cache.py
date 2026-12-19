import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,MagicMock
from urllib.error import HTTPError
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from download_cache import DownloadCache


class CacheTests(unittest.TestCase):
    def test_transient_get_retry_then_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            cache=DownloadCache(folder,100)
            response=MagicMock();response.__enter__.return_value=response;response.read.return_value=b'valid';response.headers={}
            with patch('download_cache.urllib.request.urlopen',side_effect=[HTTPError('https://example.test',502,'temporary',{},None),response]) as request,patch('download_cache.time.sleep') as sleep:
                path,_=cache.fetch('https://example.test');self.assertEqual(path.read_bytes(),b'valid')
                cache.fetch('https://example.test');self.assertEqual(request.call_count,2);sleep.assert_called_once_with(1)
            cache.close()

    def test_permanent_and_exhausted_errors_are_not_cached(self):
        for status,attempts in [(404,1),(503,4)]:
            with tempfile.TemporaryDirectory() as folder:
                cache=DownloadCache(folder,100)
                with patch('download_cache.urllib.request.urlopen',side_effect=HTTPError('https://example.test',status,'failure',{},None)) as request,patch('download_cache.time.sleep'):
                    with self.assertRaises(HTTPError):cache.fetch('https://example.test')
                    self.assertEqual(request.call_count,attempts);self.assertIsNone(cache.get('https://example.test'))
                cache.close()

    def test_eviction_preserves_unmanaged_and_pinned_files(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = DownloadCache(folder, 8)
            unrelated = Path(folder) / 'scene.json'
            unrelated.write_text('preserve')
            a, _ = cache.put('a', b'1234')
            cache.pin('a')
            b, _ = cache.put('b', b'5678')
            c, _ = cache.put('c', b'abcd')
            self.assertTrue(a.exists() and c.exists() and unrelated.exists())
            self.assertFalse(b.exists())
            self.assertEqual(cache.stats()['managed_bytes'], 8)
            with self.assertRaises(ValueError):
                cache.put('too-large-with-pin', b'12345')
            self.assertTrue(a.exists() and c.exists())
            cache.close()

    def test_hash_verification_and_deduplication(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = DownloadCache(folder, 10)
            path, _ = cache.put('a', b'12345')
            cache.put('alias', b'12345')
            self.assertEqual(cache.stats()['managed_bytes'], 5)
            path.write_bytes(b'xxxxx')
            self.assertIsNone(cache.get('a'))
            cache.close()


if __name__ == '__main__':
    unittest.main()
