import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_storage import deduplicate,digest,copy_verified,identity


class RunStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.cleanup)
        self.base=Path(self.temp.name);self.root=self.base/'source'/'Runs';self.root.mkdir(parents=True)
    def cleanup(self):
        assert Path(self.temp.name).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
        for p in Path(self.temp.name).rglob('*'):
            if p.is_file():p.chmod(stat.S_IREAD|stat.S_IWRITE)
        self.temp.cleanup()
    def run_folder(self,index,text):
        p=self.root/f'20261017T160000_{index:08x}';p.mkdir();(p/'scene.json').write_text(text);(p/'tracks.csv').write_text('unaltered tracks');return p
    def test_identical_snapshots_share_and_different_remain_separate(self):
        a=self.run_folder(1,'same');b=self.run_folder(2,'same');c=self.run_folder(3,'different')
        tracks=(b/'tracks.csv').read_bytes();before=digest(b/'scene.json');result=deduplicate(self.root)
        self.assertTrue(result['passed']);self.assertEqual(identity(a/'scene.json'),identity(b/'scene.json'));self.assertNotEqual(identity(a/'scene.json'),identity(c/'scene.json'));self.assertEqual(before,digest(b/'scene.json'));self.assertEqual(tracks,(b/'tracks.csv').read_bytes())
    def test_idempotent(self):
        self.run_folder(1,'same');self.run_folder(2,'same');deduplicate(self.root);result=deduplicate(self.root);self.assertEqual(result['duplicate_bytes_relinked'],0)
    def test_corrupt_cache_never_replaces_recording(self):
        a=self.run_folder(1,'same');deduplicate(self.root);obj=next(p for p in (self.root.parent/'RunSnapshots').glob('*.json') if not p.name.startswith('.'));obj.chmod(stat.S_IREAD|stat.S_IWRITE);obj.write_text('bad!');b=self.run_folder(2,'same')
        with self.assertRaises(ValueError):deduplicate(self.root,[b])
        self.assertEqual((b/'scene.json').read_text(),'same')
    def test_outside_run_is_rejected(self):
        outside=self.base/'20261017T160000_00000001';outside.mkdir()
        with self.assertRaises(ValueError):deduplicate(self.root,[outside])
    def test_copy_preserves_all_bytes_and_hardlinks_and_resumes(self):
        self.run_folder(1,'same');self.run_folder(2,'same');deduplicate(self.root)
        target=self.base/'destination'/'Runs';report=self.base/'copy.json';result=copy_verified(self.root,target,report)
        self.assertTrue(result['all_paths_bytes_equal']);self.assertEqual(identity(target/'20261017T160000_00000001/scene.json'),identity(target/'20261017T160000_00000002/scene.json'));copy_verified(self.root,target,report)
    def test_unowned_destination_is_refused(self):
        self.run_folder(1,'same');deduplicate(self.root);target=self.base/'destination'/'Runs';target.mkdir(parents=True);(target/'keep.txt').write_text('user data')
        with self.assertRaises(ValueError):copy_verified(self.root,target,self.base/'copy.json')
        self.assertEqual((target/'keep.txt').read_text(),'user data')
    def test_copy_without_cache_leaves_originals_and_attributes_untouched(self):
        a=self.run_folder(1,'same');b=self.run_folder(2,'same')
        before=[(identity(p/'scene.json'),(p/'scene.json').stat().st_mode,digest(p/'scene.json')) for p in (a,b)]
        target=self.base/'destination'/'Runs';result=copy_verified(self.root,target,self.base/'copy.json')
        self.assertIsNone(result['source_cache'])
        self.assertNotEqual(identity(a/'scene.json'),identity(b/'scene.json'))
        self.assertEqual(before,[(identity(p/'scene.json'),(p/'scene.json').stat().st_mode,digest(p/'scene.json')) for p in (a,b)])
        self.assertEqual(identity(target/a.name/'scene.json'),identity(target/b.name/'scene.json'))


if __name__=='__main__':unittest.main()
