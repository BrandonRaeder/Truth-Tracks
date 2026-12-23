import hashlib
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call,mock_open,patch,MagicMock
from urllib.error import HTTPError
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import download_cache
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


    def test_streamed_hash_uses_bounded_chunks(self):
        opener = mock_open()
        handle = opener.return_value
        handle.read.side_effect = [b'ab', b'c', b'']
        with patch.object(Path, 'open', opener):
            digest = download_cache._file_sha256('unused', chunk_bytes=2)
        self.assertEqual(digest, hashlib.sha256(b'abc').hexdigest())
        self.assertEqual(handle.read.call_args_list, [call(2), call(2), call(2)])

    def test_get_does_not_read_whole_blob(self):
        payload = bytes(range(256)) * 4097
        with tempfile.TemporaryDirectory() as folder:
            cache = DownloadCache(folder, len(payload) + 1)
            try:
                path, _ = cache.put('a', payload)
                with patch('download_cache._file_sha256', wraps=download_cache._file_sha256) as streamed:
                    with patch.object(Path, 'read_bytes', side_effect=AssertionError('whole-file read')):
                        cached, _ = cache.get('a')
                streamed.assert_called_once()
                self.assertEqual(cached, path)
            finally:
                cache.close()


if __name__ == '__main__':
    unittest.main()
