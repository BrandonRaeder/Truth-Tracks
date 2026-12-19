#!/usr/bin/env python
"""Truth Tracks Radar VideoSAR demo: a static Unreal scene pack plus moving bodies (ships, boats, cars, people,
aircraft, helicopter rotors) -> full-PRF phase history -> full-scene VideoSAR, moving-target (MBP) VideoSAR chips
that follow every target, and a side-by-side video with the Unreal line-of-sight and bird's-eye renders.

    python scripts/run_videosar.py --name alki --scene results/ue_packs/alki_static \
        --movers results/ue_packs/alki_movers.npz --source-head runs/texas/head.cphd --look-az 270 \
        --work runs/videosar/alki [--visual-dir results/ue_renders/alki] [--stages synth,form,cv,composite]

Stages (each reads what the previous one wrote to --work, so any can be re-run alone):
  synth      retarget the borrowed collect, synthesise static scene (decimated PRF + sinc upsampling) and movers
             (every pulse) with their radar shadows on the static scene (rfecho.mover_shadow), add thermal noise
             -> work/sig.npy + work/head.cphd
  form       one pass over the pulses: every 0.1 s block is range compressed once and backprojected onto the
             full-scene grid and onto a target-fixed chip per mover (truth-track MBP); 1.5 s CPI frames are sums of
             cached blocks -> work/frames/<grid>/fNNNN.png + work/videos/<grid>.mp4
  cv         blind constant-velocity MBP (velocity found by maximising sharpness, cued only by the track position)
             at key frames, next to stationary processing and truth-track MBP -> work/cv/<actor>_tNN.png
  composite  [LOS render | chips] [VideoSAR] [bird's-eye render] matched by time -> work/videos/composite.mp4

Visual renders: <visual-dir>/<los-prefix>_t{t:07.3f}.png and <bev-prefix>_t{t:07.3f}.png (default los / birdseye), t in seconds from the
first pulse of the collect (the mover-track clock). work/grid.json gives the VideoSAR grid (north-up, extent and
m/px) the bird's-eye render should match.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rfecho import cphd_io as cio, movers as mvs, moving_sim, realdata, regeom, scatter, scene as scn  # noqa: E402
from rfecho import umbra, videosar as vs  # noqa: E402
import run_sim  # noqa: E402

# chip size limits [m] and blind-search speed span [m/s] by class keyword (first match wins)
CLASSES = [("heli", 40.0), ("rotor", 40.0), ("air", 110.0), ("plane", 110.0), ("jet", 110.0), ("ship", 15.0),
           ("ferry", 15.0), ("tanker", 15.0), ("cargo", 15.0), ("boat", 22.0), ("car", 30.0), ("truck", 30.0),
           ("vehicle", 30.0), ("bus", 30.0), ("person", 3.0), ("people", 3.0), ("ped", 3.0)]
PRIORITY = ["ship", "ferry", "tanker", "cargo", "air", "plane", "jet", "heli", "rotor", "boat", "bus", "truck", "car",
            "vehicle", "person", "people", "ped"]


def cls_of(actor):
    return str(actor.get("cls", actor.get("class", ""))).lower()


def speed_span(actor):
    c = cls_of(actor)
    return next((v for k, v in CLASSES if k in c), 30.0)


def priority(actor):
    """Lower is shown first: big movers before small ones, anything parked last."""
    c = cls_of(actor)
    p = next((i for i, k in enumerate(PRIORITY) if k in c), len(PRIORITY))
    return p + (100 if str(actor.get("operation", "")).lower() == "parked" else 0)


def actor_radius(M, a):
    """Horizontal radius [m] of actor a's samples about its pivot (rotor samples about their hub)."""
    r = 0.0
    for bi, b in enumerate(M.bodies):
        if b.actor != a:
            continue
        p = M.pts[M.body == bi]
        if not len(p):
            continue
        rr = np.linalg.norm(p[:, :2], axis=1).max()
        if b.kind == "rotor":
            rr += np.linalg.norm(b.hub[:2])
        r = max(r, float(rr))
    return r


def actor_name(actor, a):
    s = str(actor.get("id", a))
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{a:02d}_{cls_of(actor) or 'actor'}_{s}")[:48]


# ------------------------------------------------------------------------------------------------ synth
def stage_synth(a, sc, M, meta):
    src = cio.load_collect(a.source_head)
    lat, lon, hae = sc.origin_llh
    col = regeom.retarget(src, lat, lon, hae, a.look_az)
    head = os.path.join(a.work, "head_full.cphd")
    cio.write_cphd(head, col, None, tropo="keep")
    col = cio.load_collect(head)
    tt = col.pvp["TxTime"] - col.pvp["TxTime"][0]
    i0 = int(np.searchsorted(tt, a.t_start))
    i1 = int(np.searchsorted(tt, a.t_start + a.duration)) if a.duration > 0 else col.num_vectors
    mover_t0 = float(tt[i0])

    # scene box (static pack + every mover's swept volume) -> fast-time decimation that keeps all of it in the window
    hs = sc.shape[0] * sc.res / 2
    lo = float(np.nanmin(sc.dtm if sc.dtm is not None else sc.dsm)) - sc.origin_llh[2]
    hi = float(np.nanmax(sc.dsm)) - sc.origin_llh[2]
    corners = [[x, y, z] for x in (-hs, hs) for y in (-hs, hs) for z in (lo, hi)]
    if M is not None:
        for k in range(M.pos.shape[0]):
            r = actor_radius(M, k) + 5.0
            p = M.pos[k]
            corners += [[x, y, z] for x in (p[:, 0].min() - r, p[:, 0].max() + r)
                        for y in (p[:, 1].min() - r, p[:, 1].max() + r) for z in (p[:, 2].min() - r, p[:, 2].max() + r)]
    corners = np.array([sc.enu_to_ecef(c) for c in corners])
    _, ss = umbra.auto_steps(col, sc.origin_ecef, corners, i0, i1)
    # static-scene pulse step from the static box only (movers are synthesised on every pulse)
    ps, _ = umbra.auto_steps(col, sc.origin_ecef, corners[:8], i0, i1)
    ps = max(1, min(ps, a.max_static_step))
    ns_used = col.num_samples // ss * ss
    colf = cio.decimate(col, pulse_step=1, sample_step=ss, pulse_slice=slice(i0, i1), sample_slice=slice(0, ns_used))
    colf = realdata.recentred(colf, sc.origin_ecef)
    half = 0.5 / colf.pvp["SCSS"] * 0.999
    for k1, k2 in (("TOA1", "TOA2"), ("TOAE1", "TOAE2")):
        if k1 in colf.pvp:
            colf.pvp[k1], colf.pvp[k2] = -half, half
    colf.xml = cio._sync_xml(colf)
    prf = (colf.num_vectors - 1) / (colf.pvp["TxTime"][-1] - colf.pvp["TxTime"][0])
    print(f"[{a.name}] look az {colf.azimuth_deg:.1f}, graze {colf.graze_deg:.1f}, {colf.num_vectors} pulses at "
          f"{prf:.0f} Hz ({(i1 - i0) / prf:.2f} s), {colf.num_samples} samples (step {ss}), static pulse step {ps}",
          flush=True)

    t = time.perf_counter()
    lst = lambda s: tuple(x for x in s.split(",") if x)
    S = scatter.generate(sc, colf, density=a.density, outer_halfwidth_m=0.0, seed=a.seed, drop=lst(a.drop),
                         lattice=lst(a.lattice), dihedral_len=0.5, dihedral_loss_db=-6, hardpoint_density=0.03,
                         hardpoint_rcs_db=0.0, facade_rcs_db=0.0, water_multibounce=True)
    print(f"static scatterers {len(S):,} ({time.perf_counter() - t:.1f}s); mover samples "
          f"{0 if M is None else len(M):,}", flush=True)
    sig, colf, info = moving_sim.synth_scene_with_movers(colf, S.pts, S.amps, M, sc, static_step=ps, device=a.device,
                                                         mover_t0=mover_t0, shadows=a.mover_shadows, eps=1e-6)
    print(f"synth {info}", flush=True)

    # thermal noise at a.nesz_db for one CPI image (resolution of the centre CPI, N = pulses per CPI)
    n_cpi = int(round(a.cpi * prf))
    mid = colf.num_vectors // 2
    sub = cio.decimate(colf, pulse_slice=slice(max(0, mid - n_cpi // 2), min(colf.num_vectors, mid + n_cpi // 2)))
    rg, az = run_sim.resolution(sub)
    var = 10 ** (a.nesz_db / 10) * rg * az * n_cpi * colf.num_samples
    rng = np.random.default_rng(a.seed + 99)
    for p in range(0, len(sig), 4096):
        blk = sig[p:p + 4096]
        blk += (np.sqrt(var / 2) * (rng.standard_normal(blk.shape, np.float32)
                                    + 1j * rng.standard_normal(blk.shape, np.float32))).astype(np.complex64)
    if getattr(a, "jam", None) or getattr(a, "jam_config", ""):
        from rfecho import interference

        jam = interference.from_cli(a, sig, colf, var, out_json=os.path.join(a.work, "jam.json"))
        info["interference"] = [{k: v for k, v in e.items() if k != "per_pulse_jnr_db"} for e in jam["emitters"]]
    np.save(os.path.join(a.work, "sig.npy"), sig)
    cio.write_cphd(os.path.join(a.work, "head.cphd"), colf, None, tropo="keep")
    info.update(mover_t0=mover_t0, sample_step=ss, pulses=[i0, i1], prf=prf, cpi_resolution_m=[rg, az],
                look_az=colf.azimuth_deg, graze=colf.graze_deg, n_static=len(S), n_mover_samples=len(M or []))
    with open(os.path.join(a.work, "synth.json"), "w") as f:
        json.dump(info, f, indent=1, default=float)
    return info


# ------------------------------------------------------------------------------------------------ form
def make_targets(a, sc, M, colf, geo, info):
    """[(name, grid, xform, meta)] for the full scene and every selected mover."""
    ext = a.extent or sc.shape[0] * sc.res
    cen = (sc.x0 + sc.shape[1] * sc.res / 2 - sc.res / 2, sc.y0 - sc.shape[0] * sc.res / 2 + sc.res / 2) \
        if a.center_pack else (0.0, 0.0)
    grid, shp, xs, ys = vs.ground_grid(sc, colf.srp, ext, a.spacing, height="dtm", center_en=cen)
    targets = [("scene", grid, None, dict(shape=shp, x0=float(xs[0]), y0=float(ys[0]), spacing=a.spacing,
                                          extent_m=[float(xs[-1] - xs[0] + a.spacing)] * 2))]
    if M is None or a.no_mbp:
        return targets
    tm = geo.t + info["mover_t0"]
    ic = len(tm) // 2
    order = sorted(range(M.pos.shape[0]), key=lambda k: (priority(M.actors[k]), k))
    keep = [k for k in order if not a.mbp_classes or any(c in cls_of(M.actors[k]) for c in a.mbp_classes.split(","))]
    keep = [k for k in keep if M.actor_active(tm[ic])[k]]         # skip vehicles outside the scene mid-collect
    for k in keep[:a.max_chips]:
        r = actor_radius(M, k)
        size = 2 * r * 1.3 + 6.0
        sp = float(np.clip(size / 320, a.chip_min_spacing, 0.5))
        P, R = M.actor_track(k, tm)
        z = vs.surface_heights(M, k, tm[ic], P[ic], size, sp) if a.chip_surface else None
        chip, cs = vs.chip_grid(P[ic], size, sp, sc, colf.srp, z=z)
        xf = vs.track_xform(sc, colf.srp, P, R, ic, rotate=True)
        asp = None if a.no_aspect_weights else vs.aspect_weights(sc, colf.srp, geo, P, R, ic)
        nm = actor_name(M.actors[k], k)
        targets.append((nm, chip, xf, dict(aspect=asp,actor=k, cls=cls_of(M.actors[k]), id=M.actors[k].get("id", k), shape=cs,
                                           operation=str(M.actors[k].get("operation", "")),
                                           size_m=size, spacing=sp, radius_m=r)))
        if (a.shadow_chips or a.fixed_shadow_at is not None) and any(c in cls_of(M.actors[k]) for c in ("air", "heli", "plane", "jet")):
            # the target's radar shadow on the ground: the pivot projected along the line of sight onto the DSM, a
            # ground-level chip that follows it (yaw only, so the chip stays horizontal)
            S_, Rz = shadow_track(sc, colf.srp, geo, P, R)
            if a.fixed_shadow_at is not None:
                # a stationary ground chip on the shadow point at mover time fixed_shadow_at (hovering / slow targets)
                j = int(np.argmin(np.abs(tm - a.fixed_shadow_at)))
                fs = a.fixed_shadow_size
                fsp = float(np.clip(fs / 320, a.chip_min_spacing, 0.5))
                chip, cs = vs.chip_grid(S_[j], fs, fsp, sc, colf.srp)
                targets.append((nm + "_shadowfix", chip, None, dict(aspect=None, actor=k, cls="shadowfix",
                                id=f"{M.actors[k].get('id', k)} shadow fixed", shape=cs, operation="", size_m=fs,
                                spacing=fsp, radius_m=r, center_enu=[float(x) for x in S_[j]],
                                at_t=float(tm[j]))))
            if not a.shadow_chips or not np.all(np.isfinite(S_[ic])):
                continue
            chip, cs = vs.chip_grid(S_[ic], size, sp, sc, colf.srp)
            xf = vs.track_xform(sc, colf.srp, S_, Rz, ic, rotate=True)
            targets.append((nm + "_shadow", chip, xf, dict(aspect=None, actor=k, cls="shadow", id=f"{M.actors[k].get('id', k)} shadow",
                                                            shape=cs, operation="", size_m=size, spacing=sp, radius_m=r)))
    return targets


def shadow_track(sc, origin_ecef, geo, P, R):
    """Ground point (N,3 ENU) where the line of sight through the pivot P meets the scene DSM at each pulse, and the
    yaw-only rotations (N,3,3) of R."""
    B = np.asarray(sc.enu_basis, np.float64)
    o = np.asarray(sc.origin_ecef, np.float64) - np.asarray(origin_ecef, np.float64)
    u = (geo.tx - o) @ B.T
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    dsm = np.asarray(sc.dsm, np.float64) - sc.origin_llh[2]
    dsm = np.where(np.isfinite(dsm), dsm, np.nanmin(dsm))
    zs = lambda x, y: dsm[np.clip(np.round((sc.y0 - y) / sc.res).astype(np.int64), 0, dsm.shape[0] - 1),
                          np.clip(np.round((x - sc.x0) / sc.res).astype(np.int64), 0, dsm.shape[1] - 1)]
    S_ = P.copy()
    for _ in range(4):
        S_ = P - u * ((P[:, 2] - zs(S_[:, 0], S_[:, 1])) / u[:, 2])[:, None]
    S_[:, 2] = zs(S_[:, 0], S_[:, 1])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.zeros_like(R)
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    return S_, Rz


def _db(img):
    return 20 * np.log10(np.abs(img) + 1e-30)


# PNG zlib level for frame images: lossless at any level; 1 encodes ~5x faster than PIL's default 6 for ~20% larger files
PNG_LEVEL = int(os.environ.get("RFECHO_PNG_LEVEL", "1"))
N_IO = max(2, min(16, (os.cpu_count() or 4)))           # worker threads for PNG / dB work (PIL and numpy drop the GIL)


def _save_png(arr_or_img, path):
    from PIL import Image

    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    im.save(path, compress_level=PNG_LEVEL)


def stage_form(a, sc, M):
    from PIL import Image

    info = json.load(open(os.path.join(a.work, "synth.json")))
    colf = cio.load_collect(os.path.join(a.work, "head.cphd"))
    sig = np.load(os.path.join(a.work, "sig.npy"), mmap_mode="r")
    geo = vs.Geometry.from_collect(colf)
    plan = vs.plan_frames(geo, cpi_s=a.cpi, step_s=a.step)
    targets = make_targets(a, sc, M, colf, geo, info)
    print(f"[{a.name}] {len(plan.starts)} frames ({a.cpi} s CPI every {a.step} s), grids: "
          + ", ".join(f"{n} {m['shape'][0]}x{m['shape'][1]}" for n, _, _, m in targets), flush=True)
    fdir = {n: os.path.join(a.work, "frames", n) for n, *_ in targets}
    for d in fdir.values():
        os.makedirs(d, exist_ok=True)
    shapes = {n: m["shape"] for n, _, _, m in targets}
    levels = {}
    chips = {n: [] for n, *_ in targets if n != "scene"}      # small: keep |img| and set levels at the end

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(N_IO)
    pending = []

    def write_scene(name, k, img):
        d = _db(img)
        lo, hi = levels[name]
        _save_png(np.clip((d - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), os.path.join(fdir[name], f"f{k:04d}.png"))

    def on_frame(name, k, t, img):
        img = img.reshape(shapes[name])
        if name in chips:
            chips[name].append(np.abs(img).astype(np.float32))
            return
        if name not in levels:                                 # display levels from the first frame
            d = _db(img)
            levels[name] = (float(np.percentile(d, 50) - 12), float(np.percentile(d, 99.9) + 3))
        pending.append(pool.submit(write_scene, name, k, img))  # dB + PNG off the GPU loop's thread

    t0 = time.perf_counter()
    vs.videosar_multi(sig, geo, plan, [(n, g, x, m.get("aspect")) for n, g, x, m in targets], on_frame, device=a.device)
    form_s = time.perf_counter() - t0

    def write_chip(name, fr):
        st = np.stack(fr)
        np.save(os.path.join(fdir[name], "mag.npy"), st)       # |img| per frame, for measurements
        d = _db(st)
        lo, hi = float(np.percentile(d, 40) - 6), float(np.percentile(d, 99.95) + 1)
        levels[name] = (lo, hi)
        for k, dk in enumerate(d):
            _save_png(np.clip((dk - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8),
                      os.path.join(fdir[name], f"f{k:04d}.png"))

    pending += [pool.submit(write_chip, name, fr) for name, fr in chips.items()]
    for f in pending:
        f.result()
    vdir = os.path.join(a.work, "videos")
    os.makedirs(vdir, exist_ok=True)
    # ffmpeg runs single-stream-ish on these small videos: encode them all at once
    jobs = [pool.submit(encode, fdir[name], os.path.join(vdir, f"{name}.mp4"), a.fps, 2048,
                        0 if name == "scene" else 480) for name, *_ in targets]
    for f in jobs:
        f.result()
    pool.shutdown()
    tm = (plan.t_center + info["mover_t0"]).tolist()
    meta = dict(frames=len(plan.starts), t=tm, cpi_s=a.cpi, step_s=a.step, form_s=form_s, levels_db=levels,
                grids={n: {k: (v if not isinstance(v, tuple) else list(v)) for k, v in m.items() if k != "aspect"}
                       for n, _, _, m in targets})
    with open(os.path.join(a.work, "form.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    g = meta["grids"]["scene"]
    with open(os.path.join(a.work, "grid.json"), "w") as f:
        json.dump(dict(note="VideoSAR grid in the scene-pack ENU frame, north-up, row 0 = north",
                       west_m=g["x0"] - g["spacing"] / 2, north_m=g["y0"] + g["spacing"] / 2,
                       width_px=g["shape"][1], height_px=g["shape"][0], m_per_px=g["spacing"],
                       frame_t=tm), f, indent=1)
    print(f"form {form_s:.1f}s for {len(plan.starts)} frames x {len(targets)} grids", flush=True)
    return meta


def encode(frame_dir, path, fps=10, max_w=2048, min_w=0, crf=16):
    import subprocess

    from PIL import Image

    f0 = sorted(glob.glob(os.path.join(frame_dir, "f*.png")))[0]
    w, h = Image.open(f0).size
    W = min(max_w, max(w, min_w))
    H = int(round(h * W / w / 2)) * 2
    W = W // 2 * 2
    flt = "neighbor" if W > w else "lanczos"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frame_dir, "f%04d.png"),
           "-vf", f"scale={W}:{H}:flags={flt}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
           "-movflags", "+faststart", path]
    subprocess.run(cmd, check=True)


# ------------------------------------------------------------------------------------------------ cv
def stage_cv(a, sc, M):
    from PIL import Image

    info = json.load(open(os.path.join(a.work, "synth.json")))
    colf = cio.load_collect(os.path.join(a.work, "head.cphd"))
    sig = np.load(os.path.join(a.work, "sig.npy"), mmap_mode="r")
    geo = vs.Geometry.from_collect(colf)
    plan = vs.plan_frames(geo, cpi_s=a.cpi, step_s=a.step)
    targets = make_targets(a, sc, M, colf, geo, info)[1:]
    out = os.path.join(a.work, "cv")
    os.makedirs(out, exist_ok=True)
    kf = np.arange(0, len(plan.starts), max(1, int(round(a.cv_every / a.step))))
    tm = geo.t + info["mover_t0"]
    res = []
    for name, _, _, m in targets:
        k = m["actor"]
        for f in kf:
            p0 = plan.starts[f] * plan.block
            p1 = p0 + plan.n_blocks * plan.block
            tc = 0.5 * (geo.t[p0] + geo.t[p1 - 1])
            ic = int(np.argmin(np.abs(geo.t - tc)))
            P, R = M.actor_track(k, tm)
            sp = m["spacing"]
            chip, cs = vs.chip_grid(P[ic], m["size_m"], sp, sc, colf.srp)
            coarse, _ = vs.chip_grid(P[ic], m["size_m"], sp * 2, sc, colf.srp)
            t1 = time.perf_counter()
            span = speed_span(M.actors[k])
            v, sh = vs.search_velocity(sig, geo, coarse, p0, p1, sc, span=span, steps=(9, 7, 7), shrink=0.3,
                                       device=a.device, pulse_stride=a.cv_stride, vz=0.0)
            search_s = time.perf_counter() - t1
            imgs = [vs.mbp(sig, geo, chip, p0, p1, vs.cv_xform(sc, [0, 0, 0], geo.t, tc), device=a.device),
                    vs.mbp(sig, geo, chip, p0, p1, vs.cv_xform(sc, v, geo.t, tc), device=a.device),
                    vs.mbp(sig, geo, chip, p0, p1, vs.track_xform(sc, colf.srp, P, R, ic), device=a.device)]
            v_true = (P[min(ic + 50, len(P) - 1)] - P[max(ic - 50, 0)]) / (tm[min(ic + 50, len(P) - 1)]
                                                                          - tm[max(ic - 50, 0)])
            d = [_db(i.reshape(cs)) for i in imgs]
            hi = max(float(np.percentile(x, 99.95)) for x in d) + 1
            lo = hi - 45
            tiles = [np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8) for x in d]
            sep = np.full((cs[0], 4), 255, np.uint8)
            Image.fromarray(np.concatenate([tiles[0], sep, tiles[1], sep, tiles[2]], 1)).save(
                os.path.join(out, f"{name}_t{tm[ic]:06.2f}.png"))
            r = dict(name=name, t=float(tm[ic]), v_found=v.tolist(), v_true=v_true.tolist(),
                     sharpness=[vs.sharpness(i) for i in imgs], search_s=search_s,
                     peak_db=[float(x.max()) for x in d])
            res.append(r)
            print(f"  cv {name} t={tm[ic]:.2f}: v {np.round(v[:2], 1)} (true {np.round(v_true[:2], 1)}), sharpness "
                  f"static/cv/track {r['sharpness'][0]:.2e}/{r['sharpness'][1]:.2e}/{r['sharpness'][2]:.2e} "
                  f"({search_s:.1f}s)", flush=True)
    with open(os.path.join(out, "cv.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


# ------------------------------------------------------------------------------------------------ composite
def _renders(d, prefix):
    out = {}
    for p in glob.glob(os.path.join(d, f"{prefix}_t*.png")):
        m = re.search(r"_t(-?[0-9.]+)\.png$", p)
        if m:
            out[float(m.group(1))] = p
    ts = np.array(sorted(out))
    return ts, [out[t] for t in ts]


def _fit(im, W, H, bg=(12, 12, 14)):
    from PIL import Image

    im = im.convert("RGB")
    s = min(W / im.width, H / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))),
                   Image.LANCZOS if s < 1 else Image.NEAREST)
    c = Image.new("RGB", (W, H), bg)
    c.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return c, s, (W - im.width) // 2, (H - im.height) // 2


def _font(size):
    from PIL import ImageFont

    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf",
              "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def composite_rank(a, m):
    """--composite-order keywords first (in that order), then the usual priority."""
    order = [c for c in a.composite_order.split(",") if c]
    hit = next((i for i, c in enumerate(order) if c in m["cls"]), len(order))
    return hit, priority({"cls": m["cls"], "operation": m.get("operation", "")})


def stage_composite(a, sc, M):
    import subprocess

    from PIL import Image, ImageDraw

    form = json.load(open(os.path.join(a.work, "form.json")))
    info = json.load(open(os.path.join(a.work, "synth.json")))
    gs = form["grids"]["scene"]
    chips = sorted([(n, m) for n, m in form["grids"].items() if n != "scene"],
                   key=lambda x: (composite_rank(a, x[1]), x[1]["actor"]))[:a.composite_chips]
    los_t, los_p = _renders(a.visual_dir, a.los_prefix) if a.visual_dir else (np.array([]), [])
    bev_t, bev_p = _renders(a.visual_dir, a.bev_prefix) if a.visual_dir else (np.array([]), [])
    print(f"composite: {len(los_p)} LOS and {len(bev_p)} bird's-eye renders, {len(chips)} chips", flush=True)
    out = os.path.join(a.work, "frames", "_composite")
    os.makedirs(out, exist_ok=True)
    import threading

    tls = threading.local()                                    # FreeType faces are not thread safe: one per thread

    def fonts():
        if not hasattr(tls, "big"):
            tls.big, tls.small = _font(30), _font(20)
        return tls.big, tls.small
    cot = 1 / np.tan(np.radians(info["graze"]))
    az = np.radians(info["look_az"])
    lay = np.array([np.sin(az), np.cos(az)]) * cot             # ground-plane layover per metre of height
    cols = [(255, 196, 0), (0, 200, 255), (255, 90, 90), (120, 255, 120), (230, 120, 255), (255, 255, 255)]
    chip_col = {m["actor"]: cols[i % len(cols)] for i, (_, m) in enumerate(chips[:6])}
    radius = np.array([actor_radius(M, k) for k in range(M.pos.shape[0])]) if M is not None else np.zeros(0)
    ft = np.asarray(form["t"], np.float64)
    tracks = [M.actor_track(k, ft)[0] for k in range(M.pos.shape[0])] if M is not None else []   # (frames,3) each
    other_col = (90, 255, 230)                                 # every other moving actor (road traffic etc.)

    def draw_truth(draw, t, s, ox, oy, layover, fi):
        """Truth boxes of every actor active at t on a panel showing the VideoSAR grid scaled by s, offset (ox, oy).
        layover: shift each box to where its height maps in the ground-plane radar image."""
        if M is None:
            return
        act = M.actor_active(t)
        for k in sorted(range(len(radius)), key=lambda k: k in chip_col):    # chip targets drawn last (on top)
            if not act[k] or (str(M.actors[k].get("operation", "")).lower() == "parked"):
                continue
            P = tracks[k][fi]
            e, nn = P[:2] + (lay * P[2] if layover else 0.0)
            cx = ((e - gs["x0"]) / gs["spacing"]) * s + ox
            cy = ((gs["y0"] - nn) / gs["spacing"]) * s + oy
            hw = max(radius[k] / gs["spacing"] * s + (4 if k in chip_col else 1.5), 3)
            draw.rectangle([cx - hw, cy - hw, cx + hw, cy + hw], outline=chip_col.get(k, other_col),
                           width=2 if k in chip_col else 1)

    def nearest(ts, ps, t):
        if not len(ts):
            return None
        i = int(np.argmin(np.abs(ts - t)))
        return ps[i] if abs(ts[i] - t) < 0.06 else None

    def blank(W, H, text):
        im = Image.new("RGB", (W, H), (12, 12, 14))
        ImageDraw.Draw(im).text((20, H // 2 - 15), text, fill=(150, 150, 150), font=fonts()[0])
        return im

    W1, H = 960, 1080

    def frame(k, t):
        big, small = fonts()
        canvas = Image.new("RGB", (W1 + 2 * 1080, H), (0, 0, 0))
        dr = ImageDraw.Draw(canvas)
        p = nearest(los_t, los_p, t)
        los = _fit(Image.open(p), W1, 540)[0] if p else blank(W1, 540, "radar line-of-sight render missing")
        canvas.paste(los, (0, 0))
        # chips mosaic 3 x 2
        tw, th = W1 // 3, 255
        for i, (n, m) in enumerate(chips[:6]):
            ci = Image.open(os.path.join(a.work, "frames", n, f"f{k:04d}.png"))
            tile = _fit(ci, tw - 4, th - 4)[0]
            x, y = (i % 3) * tw, 570 + (i // 3) * th
            canvas.paste(tile, (x + 2, y + 2))
            dr.rectangle([x + 1, y + 1, x + tw - 2, y + th - 2], outline=cols[i % len(cols)], width=2)
            dr.text((x + 8, y + 6), f"{m['cls']} {m['id']}", fill=cols[i % len(cols)], font=small)
        # VideoSAR with truth boxes (layover-shifted to where a point at that height maps in the ground image)
        sar = Image.open(os.path.join(a.work, "frames", "scene", f"f{k:04d}.png"))
        sim, s, ox, oy = _fit(sar, 1080, 1080)
        draw_truth(ImageDraw.Draw(sim), t, s, ox, oy, layover=True, fi=k)
        canvas.paste(sim, (W1, 0))
        p = nearest(bev_t, bev_p, t)
        if p:
            bev = Image.open(p)
            if a.bev_extent:                                   # crop to the VideoSAR grid's ground extent
                w0, e0, s0, n0 = map(float, a.bev_extent.split(","))
                mx, my = bev.width / (e0 - w0), bev.height / (n0 - s0)
                gw, gn = gs["x0"] - gs["spacing"] / 2, gs["y0"] + gs["spacing"] / 2
                ge, gso = gw + gs["shape"][1] * gs["spacing"], gn - gs["shape"][0] * gs["spacing"]
                bev = bev.crop((int(round((gw - w0) * mx)), int(round((n0 - gn) * my)),
                                int(round((ge - w0) * mx)), int(round((n0 - gso) * my))))
            bim, bs, box, boy = _fit(bev, 1080, 1080)
            if a.bev_extent and a.bev_boxes:                   # cropped to the radar grid: same mapping, no layover
                draw_truth(ImageDraw.Draw(bim), t, bs * bev.width / gs["shape"][1], box, boy, layover=False, fi=k)
            canvas.paste(bim, (W1 + 1080, 0))
        else:
            canvas.paste(blank(1080, 1080, "bird's-eye render missing"), (W1 + 1080, 0))
        dr.text((12, 8), f"Truth Tracks Radar  {a.name}  t = {t:5.2f} s", fill=(255, 255, 255), font=big)
        dr.text((W1 + 12, 8), f"VideoSAR  {form['cpi_s']} s CPI", fill=(255, 255, 255), font=big)
        dr.text((W1 + 1092, 8), "bird's-eye", fill=(255, 255, 255), font=big)
        if M is not None:
            dr.text((W1 + 12, 1050), "boxes: true positions (coloured = chips, cyan = other moving vehicles)",
                    fill=(220, 220, 220), font=small)
        dr.text((12, 544), "Moving-target backprojection, chip locked to each target's track", fill=(255, 255, 255),
                font=small)
        _save_png(canvas, os.path.join(out, f"f{k:04d}.png"))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(N_IO) as ex:
        for f in [ex.submit(frame, k, t) for k, t in enumerate(form["t"])]:
            f.result()
    path = os.path.join(a.work, "videos", "composite.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(out, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", path], check=True)
    print(f"composite -> {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scene", required=True, help="static scene pack (Unreal capture)")
    ap.add_argument("--movers", default="", help="<scene>_movers.npz (tt_radar_movers_v1)")
    ap.add_argument("--source-head", default="", help="CPHD whose geometry is borrowed (synth stage)")
    ap.add_argument("--look-az", type=float, default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("--stages", default="synth,form,cv,composite")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--t-start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds (0 = to the end of the collect)")
    ap.add_argument("--density", type=float, default=16.0)
    ap.add_argument("--drop", default="")
    ap.add_argument("--lattice", default="steel_structure")
    ap.add_argument("--nesz-db", type=float, default=-18.0)
    from rfecho import interference as _itf

    _itf.add_cli_args(ap)
    ap.add_argument("--max-static-step", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpi", type=float, default=1.5)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--extent", type=float, default=0.0, help="full-scene grid size (m), default the pack size")
    ap.add_argument("--center-pack", action="store_true", help="centre the grid on the pack, not its origin")
    ap.add_argument("--spacing", type=float, default=0.5)
    ap.add_argument("--no-mbp", action="store_true")
    ap.add_argument("--mbp-classes", default="", help="comma list of class keywords (default: every actor)")
    ap.add_argument("--max-chips", type=int, default=64)
    ap.add_argument("--chip-min-spacing", type=float, default=0.1)
    ap.add_argument("--no-aspect-weights", action="store_true",
                    help="plain time taper on the chips (default: weight pulses along the target's aspect path)")
    ap.add_argument("--chip-surface", action="store_true",
                    help="form each chip on the target's own top surface instead of a flat plane at pivot height")
    ap.add_argument("--cv-every", type=float, default=2.0, help="seconds between blind-velocity key frames")
    ap.add_argument("--cv-stride", type=int, default=4)
    ap.add_argument("--no-mover-shadows", dest="mover_shadows", action="store_false",
                    help="movers don't hide the static scene behind them (default: radar shadow + covered ground)")
    ap.add_argument("--fixed-shadow-at", type=float, default=None,
                    help="also add a stationary ground chip on each aircraft's shadow point at this mover time (s)")
    ap.add_argument("--fixed-shadow-size", type=float, default=60.0, help="fixed shadow chip size (m)")
    ap.add_argument("--visual-dir", default="")
    ap.add_argument("--los-prefix", default="los")
    ap.add_argument("--bev-prefix", default="birdseye")
    ap.add_argument("--bev-extent", default="", metavar="W,E,S,N",
                    help="ground extent (m, scene ENU) of the bird's-eye renders; crops them to the VideoSAR grid")
    ap.add_argument("--composite-chips", type=int, default=6)
    ap.add_argument("--composite-order", default="", help="comma list of class keywords shown first in the composite")
    ap.add_argument("--no-shadow-chips", dest="shadow_chips", action="store_false",
                    help="no ground chip following each aircraft's radar shadow")
    ap.add_argument("--no-bev-boxes", dest="bev_boxes", action="store_false",
                    help="don't draw truth boxes on the bird's-eye panel")
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    sc = scn.load_scene_pack(a.scene)
    M = None
    if a.movers:
        M, meta = mvs.load_movers(a.movers, seed=a.seed)
        print(f"[{a.name}] movers: {M.pos.shape[0]} actors, {M.n_bodies} bodies, {len(M):,} samples", flush=True)
    else:
        meta = {}
    timings = {}
    for st in a.stages.split(","):
        t = time.perf_counter()
        {"synth": lambda: stage_synth(a, sc, M, meta), "form": lambda: stage_form(a, sc, M),
         "cv": lambda: stage_cv(a, sc, M) if M is not None else None,
         "composite": lambda: stage_composite(a, sc, M)}[st]()
        timings[st] = time.perf_counter() - t
        print(f"== {st} {timings[st]:.1f}s", flush=True)
    with open(os.path.join(a.work, f"timings_{int(time.time())}.json"), "w") as f:
        json.dump(timings, f, indent=1)


if __name__ == "__main__":
    main()
