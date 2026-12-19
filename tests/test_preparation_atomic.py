import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_location import replace_with_retry


class PreparationAtomicTests(unittest.TestCase):
    def test_transient_lock_retries_same_atomic_replace(self):
        with patch('prepare_location.os.replace',side_effect=[PermissionError(),PermissionError(),None]) as replace,patch('prepare_location.time.sleep') as sleep:
            replace_with_retry('staged','published')
            self.assertEqual(replace.call_count,3);self.assertEqual(sleep.call_count,2)
            self.assertTrue(all(c.args==('staged','published') for c in replace.call_args_list))

    def test_persistent_lock_is_bounded_and_other_errors_are_not_hidden(self):
        for error,count in [(PermissionError(),20),(FileNotFoundError(),1)]:
            with patch('prepare_location.os.replace',side_effect=error) as replace,patch('prepare_location.time.sleep'):
                with self.assertRaises(type(error)):replace_with_retry('staged','published')
                self.assertEqual(replace.call_count,count)


if __name__=='__main__':unittest.main()
