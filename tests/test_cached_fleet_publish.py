"""MIT. Same-parent publication retry, strict errors and existing-output safety."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from compose_cached_fleet import publish_stage


def windows_denied(code):
    error=PermissionError('Simulated bounded Windows sharing/access denial')
    error.winerror=code
    return error


class CachedFleetPublishTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'Saved/Diagnostics',prefix='publish_test_')
        self.addCleanup(self.temp.cleanup)
        self.parent=Path(self.temp.name)
        self.stage=self.parent/'stage';self.stage.mkdir()
        (self.stage/'verified.bin').write_bytes(b'immutable verified payload')
        self.output=self.parent/'child'

    def test_transient_sharing_then_real_rename_preserves_payload(self):
        original=Path.rename;calls=[]
        def renamed(source,destination):
            calls.append((source,destination))
            if len(calls)==1:raise windows_denied(32)
            return original(source,destination)
        with patch.object(Path,'rename',new=renamed),patch('compose_cached_fleet.time.sleep') as sleep:
            publish_stage(self.stage,self.output,self.parent)
        self.assertEqual(len(calls),2);sleep.assert_called_once_with(.1)
        self.assertFalse(self.stage.exists())
        self.assertEqual((self.output/'verified.bin').read_bytes(),b'immutable verified payload')

    def test_permanent_and_unrelated_errors_are_not_hidden(self):
        with patch.object(Path,'rename',side_effect=windows_denied(5)) as rename,patch('compose_cached_fleet.time.sleep') as sleep:
            with self.assertRaises(PermissionError):publish_stage(self.stage,self.output,self.parent)
        self.assertEqual(rename.call_count,4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list],[.1,.25,.5])
        for error in (PermissionError('No Windows sharing/access code'),windows_denied(1314),OSError('Different failure')):
            with self.subTest(error=error),patch.object(Path,'rename',side_effect=error) as rename,patch('compose_cached_fleet.time.sleep') as sleep:
                with self.assertRaises(type(error)):publish_stage(self.stage,self.output,self.parent)
                rename.assert_called_once();sleep.assert_not_called()
        self.assertTrue(self.stage.is_dir());self.assertFalse(self.output.exists())

    def test_existing_or_late_destination_and_outside_parent_are_preserved(self):
        self.output.mkdir();(self.output/'prior.bin').write_bytes(b'prior output')
        with patch.object(Path,'rename') as rename:
            with self.assertRaises(FileExistsError):publish_stage(self.stage,self.output,self.parent)
            rename.assert_not_called()
        self.assertEqual((self.output/'prior.bin').read_bytes(),b'prior output')
        another=self.parent/'another_child'
        def appeared(source,destination):
            another.mkdir();(another/'prior.bin').write_bytes(b'late output')
            raise windows_denied(33)
        with patch.object(Path,'rename',new=appeared),patch('compose_cached_fleet.time.sleep'):
            with self.assertRaises(FileExistsError):publish_stage(self.stage,another,self.parent)
        self.assertEqual((another/'prior.bin').read_bytes(),b'late output')
        with self.assertRaises(ValueError):publish_stage(self.stage,self.parent.parent/'outside',self.parent)
        self.assertTrue((self.stage/'verified.bin').is_file())


if __name__=='__main__':unittest.main()
