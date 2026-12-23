import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import labels_v1 as labels


def _attribute(name, kind, value):
    return name.encode() + b'\0' + kind.encode() + b'\0' + struct.pack('<i', len(value)) + value


class ExrMmapTest(unittest.TestCase):
    def test_mmap_matches_byte_parser_without_whole_file_read(self):
        channels = b'R\0' + struct.pack('<i', 2) + b'\0' * 16 + b'\0'
        header = b'\x76\x2f\x31\x01' + struct.pack('<I', 2)
        header += _attribute('channels', 'chlist', channels)
        header += _attribute('compression', 'compression', b'\0')
        header += _attribute('dataWindow', 'box2i', struct.pack('<4i', 0, 0, 1, 1)) + b'\0'
        rows = (np.array([1, 2], np.float32), np.array([3, 4], np.float32))
        chunks = [struct.pack('<ii', y, row.nbytes) + row.tobytes() for y, row in enumerate(rows)]
        first = len(header) + 16
        payload = header + struct.pack('<2Q', first, first + len(chunks[0])) + b''.join(chunks)
        reference = labels._read_exr_data(payload, 'memory.exr')['R']
        np.testing.assert_array_equal(reference, np.array([[1, 2], [3, 4]], np.float32))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'frame.exr'
            path.write_bytes(payload)
            with patch.object(Path, 'read_bytes', side_effect=AssertionError('whole-file EXR read')):
                actual = labels.read_exr(path)['R']
                empty = Path(folder) / 'empty.exr'
                empty.write_bytes(b'')
                with self.assertRaises(AssertionError):
                    labels.read_exr(empty)
        np.testing.assert_array_equal(actual, reference)


if __name__ == '__main__':
    unittest.main()
