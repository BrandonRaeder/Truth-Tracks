#!/usr/bin/env python
"""Pack real_geo.npy (float16 dB) as a 16-bit PNG + json for transfer: dB = (v-1)*scale + offset, v=0 is NaN."""
import json, sys
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
d = np.load(src).astype(np.float32)
ok = np.isfinite(d)
off = float(np.floor(d[ok].min())) if ok.any() else 0.0
v = np.zeros(d.shape, np.uint16)
v[ok] = np.clip(np.round((d[ok] - off) / 0.01) + 1, 1, 65535).astype(np.uint16)
Image.fromarray(v).save(dst + ".png")
json.dump({"offset_db": off, "scale_db": 0.01, "zero_is_nan": True, "shape": list(d.shape),
           "grid": "scene ENU, row 0 north, 0.5 m"}, open(dst + ".json", "w"))
print(dst, off, float(np.nanmax(d)))
