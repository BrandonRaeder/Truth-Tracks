"""MIT. Reader for Unreal GPU ocean dumps (TTOSGPU1, UTruthOceanField::SaveGpuReferenceDump) and the height / slope field they
define: sum over the 4 FFT cascades of a wrapped bilinear lookup, node (i, j) of cascade c at ENU (i L_c / N, j L_c / N), exactly as
the water material samples it (TruthOceanSampling.ush). Heights only: the Unreal ocean has no horizontal (choppy) displacement."""
import struct
from pathlib import Path

import numpy as np


class Dump:
    def __init__(self, path):
        b = Path(path).read_bytes()
        assert b[:8] in (b'TTOSGPU1',), b[:8]
        n, count = struct.unpack_from('<II', b, 8)
        self.t_requested, self.t_native = struct.unpack_from('<dd', b, 16)
        self.lengths = np.array(struct.unpack_from('<4d', b, 32))
        mips = struct.unpack_from('<4I', b, 64)
        off = 80
        self.n = n
        self.f = np.frombuffer(b, '<f4', count=4 * n * n * 4, offset=off).reshape(4, n, n, 4).astype(np.float64)   # (cascade, row, col, rgba)

    def sample(self, e, n_, transpose=False, channel=0):
        """height (channel 0) or east / north slope (1, 2) at ENU points"""
        out = np.zeros(np.broadcast(e, n_).shape)
        for c in range(4):
            g = self.f[c, :, :, channel]
            if transpose:
                g = g.T
            L = self.lengths[c]
            x = np.asarray(e) / L * self.n
            y = np.asarray(n_) / L * self.n
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = x - x0, y - y0
            x0 %= self.n
            y0 %= self.n
            x1, y1 = (x0 + 1) % self.n, (y0 + 1) % self.n
            out += (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x1] * fx * (1 - fy) + g[y1, x0] * (1 - fx) * fy + g[y1, x1] * fx * fy)
        return out
