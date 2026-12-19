#!/usr/bin/env python
"""Thin an exported points folder to a web-sized viewer bundle (<= ~14 MB): keeps strong points and every discrete
reflector first, fills the rest uniformly; copies viewer/points.html as index.html.
    python scripts/web_points.py runs/x/points OUT_DIR --title "..." [--n 850000]"""
import argparse, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--title", default=""); ap.add_argument("--n", type=int, default=850_000)
a = ap.parse_args()
m = json.load(open(os.path.join(a.src, "points.json"))); n = m["n"]
buf = open(os.path.join(a.src, m.get("bin", "points.bin")), "rb").read()
xyz = np.frombuffer(buf, "<f4", n * 3).reshape(n, 3)
k = np.frombuffer(buf, np.uint8, n, n * 12); b = np.frombuffer(buf, np.uint8, n, n * 13)
s0 = np.frombuffer(buf, "<f2", n, n * 14) if len(buf) >= n * 16 else np.full(n, np.nan, "<f2")
rng = np.random.default_rng(1)
pri = np.nonzero(((k >= 2) & (k != 3)) | (b >= 170))[0]
pri = rng.permutation(pri)[: a.n // 2]
rest = np.setdiff1d(np.arange(n), pri)
idx = np.sort(np.concatenate([pri, rng.choice(rest, min(len(rest), a.n - len(pri)), replace=False)]))
os.makedirs(a.dst, exist_ok=True)
with open(os.path.join(a.dst, "points_bin.wasm"), "wb") as f:
    for arr in (xyz[idx].astype("<f4"), k[idx], b[idx], s0[idx].astype("<f2")):
        f.write(arr.tobytes())
m.update(n=int(len(idx)), bin="points_bin.wasm", title=a.title or m.get("title", ""))
json.dump(m, open(os.path.join(a.dst, "points.json"), "w"), indent=1)
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "viewer", "points.html"),
            os.path.join(a.dst, "index.html"))
print(len(idx), os.path.getsize(os.path.join(a.dst, "points_bin.wasm")) / 1e6, "MB")
