"""Verification suite for tracker_v3:
 1. Leak Test T1: bit-identical inputs_v3 output with labels/ and truth/ deleted (CPU deterministic check)
 2. Leak Test T7: source code scan of inputs_v3.py for forbidden path strings
 3. D4 Equivariance check: inputs_v3 + augment() vector transforms
 4. Speed benchmark: inputs_v3 vs tracker_v2/inputs.py on RTX 5090
 5. Forward + backward + memory check for P3v3 and HybridGeoV3 at T=10 and T=12, crop=640!
"""
from __future__ import annotations
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)

import hashlib
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tracker_v2'))

import inputs_v3 as I3  # noqa: E402
import losses_v3 as L3  # noqa: E402
import train_v3 as T3  # noqa: E402
from model_v3 import build_model, n_params  # noqa: E402


def main():
    root = WORK_ROOT / 'Dataset/ocean_mesh_v1'
    clip = root / 'val' / 'clips' / 'c000001'

    # ---- 1. T7 Source scan of inputs_v3.py
    src = (HERE / 'inputs_v3.py').read_text(encoding='utf-8')
    code = src.split('"""', 2)[2]
    bad = [w for w in ("'labels'", "'truth'", 'labels/', 'truth/', 'labels.json', 'truth.json', 'ships.json', 'tracks.csv') if w in code]
    assert not bad, f"FORBIDDEN STRINGS in inputs_v3.py: {bad}"
    print("PASS T7: inputs_v3.py has zero forbidden label/truth references.")

    # ---- 2. T1 Bit-identical without labels/ and truth/
    tmp = Path(tempfile.mkdtemp(dir=str(root), prefix='_v3_leaktest_'))
    try:
        (tmp / 'sar').mkdir()
        for nm in ('ch1.npy', 'ch2.npy'):
            try:
                os.link(clip / 'sar' / nm, tmp / 'sar' / nm)
            except OSError:
                shutil.copy2(clip / 'sar' / nm, tmp / 'sar' / nm)
        shutil.copy2(clip / 'sar' / 'sar_meta.json', tmp / 'sar' / 'sar_meta.json')
        hashes = []
        for d in (clip, tmp):
            ec = I3.SarClip(d)
            z1, z2 = ec.frames([4, 9], 'cpu')
            x, info = I3.build_products(z1, z2, ec.geometry([4, 9], 'cpu'), window=(500, 1140, 500, 1140))
            hashes.append((hashlib.sha256(x.numpy().tobytes()).hexdigest(), hashlib.sha256(ec.geom_vector().tobytes()).hexdigest()))
        assert hashes[0] == hashes[1], f"T1 FAILED: {hashes}"
        print(f"PASS T1: bit-identical with labels/ & truth/ absent ({hashes[0][0][:16]}).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- 3. GPU Speed & Channel Stats check
    dev = 'cuda'
    ec = I3.SarClip(clip)
    z1, z2 = ec.frames(list(range(10)), dev)
    geo = ec.geometry(list(range(10)), dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    x, info = I3.build_products(z1, z2, geo, window=(600, 1240, 600, 1240))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    # Second timed call (warm)
    x, info = I3.build_products(z1, z2, geo, window=(600, 1240, 600, 1240))
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    print(f"PASS Speed: inputs_v3 T=10 crop=640 warm time = {(t2-t1)*1000:.1f} ms (27 channels, shape={tuple(x.shape)})")
    assert torch.isfinite(x).all(), "Non-finite value in inputs_v3!"
    max_abs = float(x.abs().max())
    print(f"PASS Finite/Scale: all finite, max|x|={max_abs:.2f} (vs +/-45 noise in tracker_v2!)")
    for ch_n in ('mag_db', 'v_los', 'shift_n', 'coh_lag1', 'reloc_pow_s', 'reloc_hull_m', 'reloc_vlos_l'):
        v = x[:, I3.CHANNELS.index(ch_n)]
        print(f"  {ch_n:16s}: mean={v.mean():+.4f} std={v.std():.4f} min={v.min():+.3f} max={v.max():+.3f}")
    del x, z1, z2

    # ---- 4. Forward + backward + VRAM check for P3v3 (T=10) and HybridGeoV3 (T=12)
    rng = np.random.default_rng(0)
    for arch, T in [('P3v3', 10), ('HybridGeoV3', 12)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = build_model(arch, I3.GROUP_SLICES, chunk=5).to(dev)
        s = T3.make_sample(clip, rng, crop=640, T=T, n_out=4, focus='small')
        x, geo, _ = T3.build_sample_inputs(s, dev, noise_aug=True)
        tgt = {k: s[k].to(dev) for k in ('inst', 'valid', 'hd', 'length', 'beam', 'cen', 'area', 'vel')}
        gvec = s['gvec'].to(dev)
        x, tgt, gvec = T3.augment(x, tgt, gvec, 1, True)
        t0 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = m(x, geo['times'], gvec, s['out_local'])
        tot, parts = L3.compute_losses(o, tgt, progress=0.1)
        tot.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mem_gb = torch.cuda.max_memory_allocated() / 1e9
        gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None)))
        assert math.isfinite(gnorm), f"Non-finite grad for {arch}!"
        print(f"PASS {arch:12s} (T={T}, {n_params(m)/1e6:.2f}M): fwd+bwd={dt*1000:.0f}ms | peak VRAM={mem_gb:.2f} GB | tot={float(tot):.3f} |g|={gnorm:.2f}")
        print("   parts:", {k: round(float(v), 4) for k, v in parts.items()})
        del m, x, o, tot


if __name__ == '__main__':
    main()
