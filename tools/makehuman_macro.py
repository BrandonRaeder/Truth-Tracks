"""MIT. Minimal reader for the CC0 MakeHuman base mesh, macro targets, default skeleton and weights (numpy only).

Re-implements the macro-modifier blend (gender x age x muscle x weight, plus the default equal ethnic mix that carries the
gender/age shape) from the published slider definitions; no MakeHuman code is used. Works in Blender's Python and .venv.
Coordinates returned in the crowd bake frame: metres, +x forward, +y left, +z up, soles at z=0.
"""
from __future__ import annotations

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Saved/AssetStaging/crowd_v2/makehuman/a8bc2d54ff0a/makehuman/data'
RACES = ('african', 'asian', 'caucasian')


@lru_cache(maxsize=1)
def base():
    verts, faces, groups, cur = [], [], [], None
    for line in (DATA / '3dobjs/base.obj').open(encoding='utf-8'):
        if line.startswith('v '): verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('g '): cur = line.split()[1]
        elif line.startswith('f '):
            faces.append([int(t.split('/')[0]) - 1 for t in line.split()[1:]]); groups.append(cur)
    return np.array(verts), faces, groups


@lru_cache(maxsize=1)
def base_uv():
    """(UV array [n_vt, 2], per-face corner vt indices aligned with base()[1]) from the CC0 base mesh UV atlas (v3 textures)."""
    uvs, face_uv = [], []
    for line in (DATA / '3dobjs/base.obj').open(encoding='utf-8'):
        if line.startswith('vt '): uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('f '):
            face_uv.append([int(t.split('/')[1]) - 1 if '/' in t and t.split('/')[1] else -1 for t in line.split()[1:]])
    return np.array(uvs), face_uv


@lru_cache(maxsize=None)
def target(name):
    V = base()[0]; T = np.zeros_like(V)
    for line in (DATA / 'targets/macrodetails' / (name + '.target')).open(encoding='utf-8'):
        if line.startswith('#') or not line.strip(): continue
        i, x, y, z = line.split(); T[int(i)] = (float(x), float(y), float(z))
    return T


def macro_weights(gender, age, muscle, weight):
    """MakeHuman slider semantics: gender 0 female..1 male; age 0 (1 y)..0.1875 (11 y)..0.5 (25 y)..1 (90 y); muscle/weight .5 = average."""
    if age < .1875 - 1e-9: raise ValueError('baby targets are not staged; use age >= 0.1875 (11 years)')
    if age < .5: young = (age - .1875) * 3.2; child = 1 - young; old = 0.
    else: old = age * 2 - 1; young = 1 - old; child = 0.
    g = {'female': 1 - gender, 'male': gender}; a = {'child': child, 'young': young, 'old': old}
    def tri(v): lo = max(0., 1 - 2 * v); hi = max(0., 2 * v - 1); return {'min': lo, 'average': 1 - lo - hi, 'max': hi}
    m, w = tri(muscle), tri(weight); out = {}
    for (gn, gv), (an, av), (mn, mv), (wn, wv) in itertools.product(g.items(), a.items(), m.items(), w.items()):
        if gv * av * mv * wv > 1e-6: out[f'universal-{gn}-{an}-{mn}muscle-{wn}weight'] = gv * av * mv * wv
    for r, (gn, gv), (an, av) in itertools.product(RACES, g.items(), a.items()):
        if gv * av > 1e-6: out[f'{r}-{gn}-{an}'] = gv * av / len(RACES)
    return out


def morph(gender, age, muscle, weight):
    V = base()[0].copy()
    for name, w in macro_weights(gender, age, muscle, weight).items(): V += w * target(name)
    return V


@lru_cache(maxsize=1)
def skeleton():
    return json.loads((DATA / 'rigs/default.mhskel').read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def weights():
    return json.loads((DATA / 'rigs/default_weights.mhw').read_text(encoding='utf-8'))['weights']


def to_bake_frame(V, floor):
    """MakeHuman decimetres (+X left, +Y up, +Z front) -> metres (+x forward, +y left, +z up)."""
    return np.column_stack((V[:, 2], V[:, 0], V[:, 1] - floor)) * .1


def joint(V, name):
    return V[skeleton()['joints'][name]].mean(0)


# MakeHuman bone -> TruthTracks 19-bone crowd rig (descendants inherit their ancestor's mapping).
BONE_MAP = {'root': 'pelvis', 'pelvis.L': 'pelvis', 'pelvis.R': 'pelvis', 'spine05': 'pelvis', 'spine04': 'spine', 'spine03': 'spine',
            'spine02': 'spine', 'spine01': 'spine', 'breast.L': 'spine', 'breast.R': 'spine', 'neck01': 'neck', 'neck02': 'neck', 'neck03': 'neck',
            'head': 'head'}
for _s, _o in (('L', 'left'), ('R', 'right')):
    BONE_MAP.update({f'clavicle.{_s}': f'clavicle_{_o}', f'shoulder01.{_s}': f'clavicle_{_o}', f'upperarm01.{_s}': f'upperarm_{_o}',
                     f'upperarm02.{_s}': f'upperarm_{_o}', f'lowerarm01.{_s}': f'forearm_{_o}', f'lowerarm02.{_s}': f'forearm_{_o}',
                     f'wrist.{_s}': f'hand_{_o}', f'upperleg01.{_s}': f'thigh_{_o}', f'upperleg02.{_s}': f'thigh_{_o}',
                     f'lowerleg01.{_s}': f'shin_{_o}', f'lowerleg02.{_s}': f'shin_{_o}', f'foot.{_s}': f'foot_{_o}'})


def crowd_bone(mh_bone):
    bones = skeleton()['bones']; b = mh_bone
    while b is not None and b not in BONE_MAP: b = bones[b]['parent']
    return BONE_MAP.get(b, 'spine')


def crowd_weights(n_verts):
    """Per-vertex {crowd_bone: weight} (top 4, normalised) from the MakeHuman default weights."""
    acc = [dict() for _ in range(n_verts)]
    for bone, rows in weights().items():
        cb = crowd_bone(bone)
        for i, w in rows:
            if i < n_verts: acc[i][cb] = acc[i].get(cb, 0.) + w
    out = []
    for d in acc:
        top = sorted(d.items(), key=lambda kv: -kv[1])[:4]; s = sum(w for _, w in top)
        out.append({k: w / s for k, w in top} if s > 1e-9 else {})
    return out


def landmarks(V):
    """Crowd-rig joints (bake frame, metres) and gait segment dimensions for a morphed MakeHuman body."""
    body = np.unique([i for f, g in zip(base()[1], base()[2]) if g == 'body' for i in f])
    floor = V[body, 1].min()
    J = lambda n: to_bake_frame(joint(V, n)[None], floor)[0]
    sk = skeleton()['bones']
    j = dict(pelvis=J(sk['spine05']['head']), neck=J(sk['neck01']['head']), head=J(sk['head']['head']), head_top=to_bake_frame(V[body][V[body, 1].argmax()][None], floor)[0])
    for s, o in (('L', 'left'), ('R', 'right')):
        j['hip_' + o] = J(sk[f'upperleg01.{s}']['head']); j['knee_' + o] = J(sk[f'lowerleg01.{s}']['head']); j['ankle_' + o] = J(sk[f'foot.{s}']['head'])
        j['shoulder_' + o] = J(sk[f'upperarm01.{s}']['head']); j['elbow_' + o] = J(sk[f'lowerarm01.{s}']['head']); j['hand_' + o] = J(sk[f'wrist.{s}']['head'])
        j['clavicle_' + o] = J(sk[f'clavicle.{s}']['head']); j['toe_' + o] = J(sk[f'toe3-1.{s}']['head']); j['hand_tip_' + o] = J(sk[f'finger3-3.{s}']['tail'])
    P = to_bake_frame(V[body], floor)
    foot = P[(P[:, 2] < .05) & (P[:, 1] > 0)]
    sym = lambda k, i: (abs(j[k + '_left'][i]) + abs(j[k + '_right'][i])) / 2
    L = lambda a, b: float(np.linalg.norm(j[a + '_left'] - j[b + '_left']) + np.linalg.norm(j[a + '_right'] - j[b + '_right'])) / 2
    rest = dict(hip_y=sym('hip', 1), hip_z=sym('hip', 2), thigh=L('hip', 'knee'), shin=L('knee', 'ankle'), ankle_h=sym('ankle', 2),
                heel_back=float(j['ankle_left'][0] - foot[:, 0].min()), ball_fwd=float(j['toe_left'][0] - j['ankle_left'][0]),
                shoulder_y=sym('shoulder', 1), shoulder_z=sym('shoulder', 2), upper_arm=L('shoulder', 'elbow'), forearm=L('elbow', 'hand'),
                neck_z=float(j['neck'][2]), head_z=float(j['head'][2]), pelvis_z=float(j['pelvis'][2]))
    rest = {k: round(float(v), 4) for k, v in rest.items()}
    return j, rest, floor, float(P[:, 2].max())
