#!/usr/bin/env python
"""Change-detection version of a full-scene VideoSAR run (made by run_videosar.py): each frame minus a running
temporal median of its neighbours, shown white on black, so what moves stands out and the static scene drops out.

    python scripts/vsar_change.py --work runs/videosar/alki --scene results/ue_packs/alki_static [--window 3]

1. Full-scene frames as dB of multilooked power (ml x ml box in linear power): work/frames/scene_db.npy (float16,
   frames x rows x cols). Re-formed from work/sig.npy on the form stage's scene grid if not there yet.
2. Background per frame: per-pixel median over the frames within +-window/2 s. A vehicle crosses any pixel in a
   fraction of that time, so the median keeps the static scene (its speckle drifts slowly as the aspect turns)
   and drops the movers.
3. Change |frame - background| in dB, mapped linearly to black..white between the black_pct and white_pct
   percentiles of the whole video (the static scene's residual is black, the strongest changes saturate white).
   -> work/frames/scene_change/fNNNN.png, work/videos/scene_change.mp4, and if work/frames/_composite exists, the
   composite with its VideoSAR panel replaced by the change frames -> work/videos/composite_change.mp4.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rfecho import cphd_io as cio, scene as scn, videosar as vs  # noqa: E402


def scene_db(a, form, gs):
    """(frames, rows, cols) float16 memmap of 10 log10(multilooked |I|^2)."""
    path = os.path.join(a.work, "frames", "scene_db.npy")
    shape = (form["frames"], *gs["shape"])
    if os.path.exists(path) and not a.reform:
        d = np.load(path, mmap_mode="r")
        if d.shape == shape:
            return d
    sc = scn.load_scene_pack(a.scene)
    colf = cio.load_collect(os.path.join(a.work, "head.cphd"))
    sig = np.load(os.path.join(a.work, "sig.npy"), mmap_mode="r")
    geo = vs.Geometry.from_collect(colf)
    plan = vs.plan_frames(geo, cpi_s=form["cpi_s"], step_s=form["step_s"])
    n, sp = gs["shape"][0], gs["spacing"]
    cen = (gs["x0"] + (gs["shape"][1] - 1) / 2 * sp, gs["y0"] - (n - 1) / 2 * sp)
    grid, shp, xs, ys = vs.ground_grid(sc, colf.srp, gs["extent_m"][0], sp, height="dtm", center_en=cen)
    if tuple(shp) != tuple(gs["shape"]) or abs(xs[0] - gs["x0"]) > 1e-6 or abs(ys[0] - gs["y0"]) > 1e-6:
        raise ValueError(f"re-made scene grid {shp} {xs[0]:.3f},{ys[0]:.3f} does not match form.json "
                         f"{gs['shape']} {gs['x0']:.3f},{gs['y0']:.3f}")
    out = np.lib.format.open_memmap(path + ".part", "w+", np.float16, shape)

    def on_frame(name, k, t, img):
        p = ndimage.uniform_filter(np.abs(img.reshape(shp)).astype(np.float32) ** 2, a.ml)
        out[k] = 10 * np.log10(np.maximum(p, 1e-30))

    t0 = time.perf_counter()
    vs.videosar_multi(sig, geo, plan, [("scene", grid, None)], on_frame, device=a.device)
    out.flush()
    del out
    os.replace(path + ".part", path)
    print(f"scene frames re-formed in {time.perf_counter() - t0:.1f}s -> {path}", flush=True)
    return np.load(path, mmap_mode="r")


def running_change(D, half, xp, rows=64):
    """|D[k] - median(D[k-half .. k+half])| for every frame (dB), float16 (frames, rows, cols)."""
    nf = D.shape[0]
    C = np.empty(D.shape, np.float16)
    for r0 in range(0, D.shape[1], rows):
        blk = xp.asarray(np.asarray(D[:, r0:r0 + rows], np.float32))
        for k in range(nf):
            k0, k1 = max(0, k - half), min(nf, k + half + 1)
            bg = xp.median(blk[k0:k1], axis=0)
            c = xp.abs(blk[k] - bg)
            C[k, r0:r0 + rows] = c.get() if xp is not np else c
    return C


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scene", required=True, help="the run's static scene pack (to re-make its grid)")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--window", type=float, default=3.0, help="running-median background span (s)")
    ap.add_argument("--ml", type=int, default=3, help="multilook box (pixels) before differencing")
    ap.add_argument("--black-pct", type=float, default=97.0)
    ap.add_argument("--white-pct", type=float, default=99.95)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--reform", action="store_true", help="re-form the dB frames even if scene_db.npy exists")
    a = ap.parse_args(argv)
    from PIL import Image

    form = json.load(open(os.path.join(a.work, "form.json")))
    gs = form["grids"]["scene"]
    D = scene_db(a, form, gs)
    xp = np
    if a.device == "gpu":
        import cupy as xp
    half = max(1, int(round(a.window / 2 / form["step_s"])))
    t0 = time.perf_counter()
    C = running_change(D, half, xp)
    sample = C[:: max(1, len(C) // 20), ::2, ::2].astype(np.float32)
    lo, hi = (float(np.percentile(sample, a.black_pct)), float(np.percentile(sample, a.white_pct)))
    hi = max(hi, lo + 1.0)
    print(f"change: background +-{half} frames, black {lo:.1f} dB, white {hi:.1f} dB "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    fdir = os.path.join(a.work, "frames", "scene_change")
    os.makedirs(fdir, exist_ok=True)
    for k in range(len(C)):
        g = np.clip((C[k].astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        Image.fromarray(g).save(os.path.join(fdir, f"f{k:04d}.png"))
    vdir = os.path.join(a.work, "videos")
    os.makedirs(vdir, exist_ok=True)
    W = min(2048, gs["shape"][1]) // 2 * 2
    enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(fdir, "f%04d.png"), "-vf", f"scale={W}:-2:flags=lanczos", *enc, "-crf", "16",
                    os.path.join(vdir, "scene_change.mp4")], check=True)
    meta = dict(window_s=a.window, half_frames=half, ml=a.ml, black_db=lo, white_db=hi, black_pct=a.black_pct,
                white_pct=a.white_pct, note="|frame - running median| of multilooked dB frames, white = change")
    json.dump(meta, open(os.path.join(a.work, "change.json"), "w"), indent=1)
    print(f"change video -> {os.path.join(vdir, 'scene_change.mp4')}", flush=True)

    comp = os.path.join(a.work, "frames", "_composite")
    if os.path.exists(os.path.join(comp, "f0000.png")):
        from PIL import ImageDraw

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from run_videosar import _fit, _font

        out = os.path.join(a.work, "frames", "_composite_change")
        os.makedirs(out, exist_ok=True)
        big, small = _font(30), _font(20)
        for k in range(len(C)):
            canvas = Image.open(os.path.join(comp, f"f{k:04d}.png")).convert("RGB")
            ch = _fit(Image.open(os.path.join(fdir, f"f{k:04d}.png")), 1080, 1080, bg=(0, 0, 0))[0]
            canvas.paste(ch, (960, 0))
            dr = ImageDraw.Draw(canvas)
            dr.text((972, 8), f"VideoSAR change detection  {form['cpi_s']} s CPI", fill=(255, 255, 255), font=big)
            dr.text((972, 1050), f"white = change vs the {a.window:g} s running median (static scene removed)",
                    fill=(220, 220, 220), font=small)
            canvas.save(os.path.join(out, f"f{k:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                        os.path.join(out, "f%04d.png"), *enc, "-crf", "18",
                        os.path.join(vdir, "composite_change.mp4")], check=True)
        print(f"composite -> {os.path.join(vdir, 'composite_change.mp4')}", flush=True)


if __name__ == "__main__":
    main()
