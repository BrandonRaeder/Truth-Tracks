"""MIT. Crowd v3 procedural skin/face/hand/eye detail atlas in the CC0 MakeHuman base-mesh UV layout (original work, CC0).

Tone-neutral masks only: the runtime material multiplies them with each agent's per-instance skin / hair / eye colours,
so one atlas serves every body, sex, age and skin tone (all MakeHuman bodies share the base topology and UV atlas).

Channels (8-bit, linear, sRGB off):
  R  skin luminance detail, 0.5 = neutral (low-frequency blotches, pores, under-eye shade, lip line, eyelid creases);
     on the eye helpers: iris fibre luminance (0.5 neutral) / sclera brightness
  G  skin redness (lips strong; cheeks, nose, ears, knuckles weak); on the eye helpers: iris mask
  B  eyebrow + lash-line mask (coloured with the hair colour); on the eye helpers: pupil mask
  A  >= 0.5 fingernail mask (0.5..1); < 0.5 hair-strand luminance for the hair shells (A*2)
Every feature is placed from 3D landmarks of the neutral MakeHuman body (eye joints, mouth/eyelid rims = mesh boundary
loops, finger bone tails, crown) and rasterised through the UV atlas; no image data from any source is used.

Usage: .venv/Scripts/python.exe tools/crowd_skin_atlas_v3.py [--size 2048] [--out Saved/AssetStaging/crowd_v3/T_CrowdV3_Detail.png]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import makehuman_macro as mh  # noqa: E402


def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (iz.astype(np.int64) * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFF).astype(np.float64) / 65535.


def noise3(p, seed=0):
    """Smooth value noise in [-1, 1] at integer lattice spacing (p in lattice units, (n,3))."""
    i = np.floor(p).astype(np.int64); f = p - i; u = f * f * (3 - 2 * f)
    out = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out * 2 - 1


def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def boundary_loops(faces, near, radius, P):
    """Body-mesh boundary vertices (edges used by one face) within `radius` of `near` (eyelid / mouth rims)."""
    count = {}
    for f in faces:
        for k in range(len(f)):
            e = (min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])); count[e] = count.get(e, 0) + 1
    vs = sorted({i for e, c in count.items() if c == 1 for i in e})
    vs = np.array([i for i in vs if np.linalg.norm(P[i] - near) < radius])
    return vs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--size', type=int, default=2048)
    ap.add_argument('--out', default='Saved/AssetStaging/crowd_v3/T_CrowdV3_Detail.png')
    a = ap.parse_args(); S = a.size
    V = mh.morph(.5, .5, .5, .5)
    _, faces, groups = mh.base(); UV, FUV = mh.base_uv()
    body_ids = np.unique([i for f, g in zip(faces, groups) if g == 'body' for i in f])
    floor = V[body_ids, 1].min(); P = mh.to_bake_frame(V, floor)
    J = lambda n: mh.to_bake_frame(mh.joint(V, n)[None], floor)[0]
    body_faces = [f for f, g in zip(faces, groups) if g == 'body']
    # Vertex normals (body).
    N = np.zeros_like(P)
    for f in body_faces:
        n = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])
        if len(f) == 4: n = n + np.cross(P[f[2]] - P[f[0]], P[f[3]] - P[f[0]])
        N[f] += n
    N /= np.maximum(1e-12, np.linalg.norm(N, axis=1))[:, None]
    # Rasterise triangles in UV space -> per-texel 3D position, normal, group.
    gid = {'body': 1, 'helper-l-eye': 2, 'helper-r-eye': 3}
    pos = np.zeros((S, S, 3)); nor = np.zeros((S, S, 3)); grp = np.zeros((S, S), np.int8)
    for f, fu, g in zip(faces, FUV, groups):
        if g not in gid: continue
        for tri in ((0, 1, 2), (0, 2, 3)) if len(f) == 4 else ((0, 1, 2),):
            vi = [f[t] for t in tri]; uv = UV[[fu[t] for t in tri]] * S; uv[:, 1] = S - uv[:, 1]
            x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int)
            x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(S - 1, x1), min(S - 1, y1)
            if x1 < x0 or y1 < y0: continue
            xx, yy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
            d = (uv[1, 0] - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[2, 0] - uv[0, 0]) * (uv[1, 1] - uv[0, 1])
            if abs(d) < 1e-12: continue
            w1 = ((xx - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[2, 0] - uv[0, 0]) * (yy - uv[0, 1])) / d
            w2 = ((uv[1, 0] - uv[0, 0]) * (yy - uv[0, 1]) - (xx - uv[0, 0]) * (uv[1, 1] - uv[0, 1])) / d
            w0 = 1 - w1 - w2; inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any(): continue
            jj, ii = (yy[inside] - .5).astype(int), (xx[inside] - .5).astype(int)
            W = np.stack([w0[inside], w1[inside], w2[inside]], 1)
            pos[jj, ii] = W @ P[vi]; nor[jj, ii] = W @ N[vi]; grp[jj, ii] = gid[g]
    mask = grp > 0; idx = np.nonzero(mask)
    p = pos[idx]; n = nor[idx]; n /= np.maximum(1e-9, np.linalg.norm(n, axis=1))[:, None]; g = grp[idx]
    R = np.full(len(p), .5); G = np.zeros(len(p)); B = np.zeros(len(p)); A = np.zeros(len(p))
    body = g == 1
    # ---------------------------------------------------------------- skin detail (all body texels)
    R += .055 * noise3(p / .03, 1) + .035 * noise3(p / .008, 2) + .022 * noise3(p / .0022, 3)
    head_top = P[body_ids][P[body_ids, 2].argmax()]
    eyes = {s: (J(f'eye.{s}____head'), J(f'eye.{s}____tail')) for s in ('L', 'R')}
    eye_r = .0115
    for s, (c, tail) in eyes.items():
        gaze = (tail - c); gaze /= np.linalg.norm(gaze); side = 1. if c[1] > 0 else -1.
        d = p - c
        # Eyelids (the MakeHuman body is closed over the eye ball): lash line just outside the ball radius in front, lid crease
        # and under-eye shade at larger radii.
        ball = float(np.median(np.linalg.norm(P[np.unique([i for f, gg in zip(faces, groups) if gg == ('helper-l-eye' if s == 'L' else 'helper-r-eye') for i in f])] - c, axis=1)))
        dist = np.linalg.norm(d, axis=1) - ball; front = smooth((d[:, 0] - .002) / .004)
        upper = (p[:, 2] > c[2] - .002)
        lash = smooth(1 - np.abs(dist - .0018) / .0016) * np.where(upper, 1., .45) * front * body
        B = np.maximum(B, .9 * lash)
        R -= .10 * smooth(1 - np.abs(dist - .0075) / .0025) * upper * front * body  # lid crease
        R -= .07 * smooth(1 - np.abs(dist - .012) / .007) * (p[:, 2] < c[2] - .006) * front * body  # under-eye shade
        # Eyebrow: arched band above the eye, medial start to lateral tail.
        u = (p[:, 1] - c[1]) * side  # + lateral
        h = .019 + .0055 * (1 - ((u - .008) / .023) ** 2)
        th = np.interp(u, [-.014, -.006, .02, .033], [.004, .0085, .006, .0025])
        inband = (u > -.016) & (u < .035) & (d[:, 0] > -.012) & (n[:, 0] > .15)
        brow = smooth(1 - np.abs(p[:, 2] - (c[2] + h)) / np.maximum(1e-4, th * .85)) * smooth((u + .016) / .006) * smooth((.035 - u) / .006)
        hairs = .65 + .35 * noise3(np.column_stack((u / .0009, (p[:, 2] - c[2]) / .0035, p[:, 0] / .01)), 4)
        B = np.maximum(B, np.where(inband & body, np.clip(brow * hairs, 0, 1) * .95, 0))
        # Cheek redness below/lateral of the eye.
        cheek = c + np.array([.005, side * .012, -.035])
        G = np.maximum(G, .28 * np.exp(-np.sum(((p - cheek) / np.array([.02, .022, .02])) ** 2, 1)) * body)
        # Eye helper texels: iris / pupil / sclera from the angle to the gaze axis.
        e = g == (2 if s == 'L' else 3)
        if e.any():
            de = p[e] - c; de /= np.maximum(1e-9, np.linalg.norm(de, axis=1))[:, None]
            ang = np.degrees(np.arccos(np.clip(de @ gaze, -1, 1)))
            ref = np.cross(gaze, [0, 0, 1.]); ref /= np.linalg.norm(ref); up = np.cross(ref, gaze)
            az = np.arctan2(de @ up, de @ ref)
            iris = smooth((30.5 - ang) / 2.5); pupil = smooth((9. - ang) / 1.6)
            fib = .5 + .22 * noise3(np.column_stack((az * 18, ang / 3, np.zeros(e.sum()))), 5) - .18 * smooth((ang - 22) / 8) * iris  # limbal ring
            R[e] = np.where(iris > 0, fib, .9 + .05 * noise3(p[e] / .002, 6)); G[e] = iris; B[e] = pupil; A[e] = 0
    # Lips from the MakeHuman orbicularis oris joints: mouth line between the lip landmarks, corners at oris03 tails.
    zl = (J('oris05____tail')[2] + J('oris03.L____tail')[2]) / 2; half = abs(J('oris03.L____tail')[1]) + .006
    mouth = np.array([J('oris05____head')[0], 0., zl])
    lat = np.abs(p[:, 1]) / half; dz = p[:, 2] - zl
    shape = np.sqrt(np.clip(1 - lat ** 2, 0, 1))
    top = .0105 * shape * (1 - .25 * np.exp(-(p[:, 1] / .004) ** 2)) + .0015; bot = .0115 * shape + .0015  # Cupid's bow dip
    lipv = np.where(dz > 0, dz / top, -dz / bot)
    lip = smooth((1 - lipv) / .25) * (lat < 1) * (p[:, 0] > mouth[0] - .02) * (n[:, 0] > .1) * body
    G = np.maximum(G, .9 * lip)
    R -= .18 * smooth(1 - np.abs(dz) / .0012) * (lat < .95) * (p[:, 0] > mouth[0] - .02) * body  # mouth line
    R += .03 * lip * noise3(p / .0012, 7)
    # Nose tip / ears / knuckles: weak redness.
    nose = P[body_ids][np.argmax(P[body_ids, 0] * (P[body_ids, 2] > mouth[2] + .015) * (P[body_ids, 2] < eyes['L'][0][2]))]
    G = np.maximum(G, .18 * np.exp(-np.sum(((p - nose) / .012) ** 2, 1)) * body)
    for s in ('L', 'R'):
        ear = J(f'temporalis02.{s}____head') if f'temporalis02.{s}____head' in mh.skeleton()['joints'] else None
        if ear is not None: G = np.maximum(G, .16 * np.exp(-np.sum(((p - ear) / .025) ** 2, 1)) * body)
    # Fingernails (dorsal tips) and knuckles.
    sk = mh.skeleton()['bones']; nails = 0
    for s in ('L', 'R'):
        for fi in range(1, 6):
            tip = J(sk[f'finger{fi}-3.{s}']['tail']); base3 = J(sk[f'finger{fi}-3.{s}']['head'])
            ax = tip - base3; L = np.linalg.norm(ax); ax /= max(1e-9, L)
            centre = tip - ax * min(.0075, L * .45)
            rad = .0068 if fi == 1 else .0058
            d = p - centre; along = d @ ax; perp = d - np.outer(along, ax)
            # Dorsal side: the half-space the knuckle (finger base) bulges toward = away from the palm (MakeHuman rest pose:
            # palms face down/inward); use the vertex normal direction relative to the finger axis.
            radial = perp / np.maximum(1e-9, np.linalg.norm(perp, axis=1))[:, None]
            dorsal_dir = np.cross(ax, np.array([0., -1. if s == 'L' else 1., 0.]))
            if fi == 1: dorsal_dir = np.cross(ax, np.array([1., 0., 0.])) * (1 if s == 'L' else -1)
            dorsal_dir /= max(1e-9, np.linalg.norm(dorsal_dir))
            if dorsal_dir[2] < 0 and fi != 1: dorsal_dir = -dorsal_dir
            m = smooth(1 - np.sqrt((along / (rad * 1.25)) ** 2 + (np.linalg.norm(perp, axis=1) / (rad * 1.6)) ** 2)) * smooth((radial @ dorsal_dir - .25) / .3) * body
            A = np.maximum(A, .5 + .5 * m) if m.max() > 0 else A
            nails += int((m > .5).sum())
            k1 = J(sk[f'finger{fi}-1.{s}']['head'])
            G = np.maximum(G, .14 * np.exp(-np.sum(((p - k1) / .009) ** 2, 1)) * body)
    A = np.where(A >= .5, A, 0.)
    # Hair strands for the hair shells (head texels): streaks radiating from the crown.
    v = p - head_top; az = np.arctan2(v[:, 1], v[:, 0] + .03)
    strands = .5 + .5 * noise3(np.column_stack((az * 140, -v[:, 2] / .05, np.zeros(len(p)))), 8) * .8 + .1 * noise3(p / .004, 9)
    A = np.where(A >= .5, A, .5 * np.clip(strands, 0, .999))
    R = np.clip(R, 0, 1); G = np.clip(G, 0, 1); B = np.clip(B, 0, 1)
    img = np.zeros((S, S, 4)); img[idx] = np.column_stack((R, G, B, A))
    # Gutter fill: copy nearest covered texel into empty space (no seams under filtering/mips).
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    img = img[iy, ix]
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(img * 255).astype(np.uint8), 'RGBA').save(out)
    meta = dict(file=out.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(out.read_bytes()).hexdigest(), size=S, covered_texels=int(mask.sum()),
                nail_texels=nails, generator=dict(file='tools/crowd_skin_atlas_v3.py', sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                channels=dict(R='skin luminance detail (0.5 neutral) / iris fibres, sclera', G='skin redness / iris mask', B='brow+lash mask / pupil mask',
                              A='>=0.5 fingernail mask; <0.5 hair strand luminance (x2)'), license='CC0-1.0 (original procedural texture)')
    (out.parent / 'detail_atlas.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
