"""Moving bodies (ships, boats, cars, people, aircraft, rotors) for echo synthesis.

Reads the Truth Tracks mover export (schema tt_radar_movers_v1: <scene>_movers.npz + .json), evaluates every
body's pose at each pulse time and turns its surface samples into point scatterers whose amplitude follows the
local incidence angle:

* diffuse: sigma0(material, theta) * sample area, a fixed random phase per sample (speckle that decorrelates with
  aspect through the geometry itself);
* specular: a narrow plate lobe 4 pi a^2 / lambda^2 * exp(-(theta / w)^2) for flat samples facing the sensor;
* edge / corner samples: dihedral / trihedral-like hard returns with a broad aspect lobe.

Back-facing samples (normal away from the sensor) are switched off. Occlusion between different parts of a body
is not modelled. The radar shadow a body casts on the static scene is modelled by ShadowedMovers: static scatterers
whose line of sight to the antenna passes through a body are cancelled pulse by pulse.

Frames: body-local FLU (+X forward, +Y left, +Z up) -> scene ENU via pose quaternion [w, x, y, z] and position;
scene ENU -> ECEF through the static scene pack (same origin). A rotor body's points are in rotor-local
coordinates about its hub: p_parent = hub + Rot(axis, phase0 + 2 pi f t) @ p_rotor.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from . import materials

C0 = 299_792_458.0


def quat_to_mat(q):
    """[..., 4] (w, x, y, z) -> [..., 3, 3] rotation matrices (normalised first)."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def axis_angle(axis, ang):
    """Rotation matrices [..., 3, 3] about unit `axis` (3,) by angles `ang` [...]."""
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    ang = np.asarray(ang, np.float64)[..., None, None]
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


@dataclass
class Body:
    name: str
    actor: int
    parent: int | None
    kind: str                    # "rigid" | "rotor"
    hub: np.ndarray              # (3,) in parent local (rotors)
    axis: np.ndarray             # (3,) in parent local (rotors)
    spin_hz: float = 0.0
    phase0: float = 0.0


class MoverSet:
    """All moving bodies of one scene with their trajectories.

    pts/nrm: (P,3) body-local samples; body: (P,) body index; mat: (P,) rfecho material id; edge: (P,) 0/1/2.
    times (T,), pos (A,T,3) ENU, quat (A,T,4)."""

    def __init__(self, pts, nrm, body, mat, edge, bodies, times, pos, quat, actors=None, spacing_m=0.35,
                 seed=0, active=None):
        self.pts = np.asarray(pts, np.float64)
        self.nrm = np.asarray(nrm, np.float64)
        self.body = np.asarray(body, np.int64)
        self.mat = np.asarray(mat, np.int64)
        self.edge = np.asarray(edge, np.uint8)
        self.bodies = list(bodies)
        self.times = np.asarray(times, np.float64)
        self.pos = np.asarray(pos, np.float64)
        self.quat = np.asarray(quat, np.float64)
        self.actors = actors or [{} for _ in range(self.pos.shape[0])]
        # (A,T) bool: False while an actor is outside the scene (its pose is clamped there); its samples are silent
        self.active = None if active is None else np.asarray(active, bool)
        self._body_actor = np.array([b.actor for b in bodies], np.int64)
        self.area = float(spacing_m) ** 2
        rng = np.random.default_rng(seed)
        self.phase = np.exp(2j * np.pi * rng.random(len(self.pts)))
        self._order = self._topo_order()

    def __len__(self):
        return len(self.pts)

    @property
    def n_bodies(self):
        return len(self.bodies)

    def _topo_order(self):
        done, order = set(), []
        while len(order) < len(self.bodies):
            for i, b in enumerate(self.bodies):
                if i not in done and (b.parent is None or b.parent in done):
                    done.add(i)
                    order.append(i)
        return order

    # ------------------------------------------------------------------ poses
    def actor_pose(self, t):
        """(R (A,3,3), T (A,3)) at time t (scalar), linear position and normalised-lerp quaternion."""
        tt = self.times
        x = np.clip((t - tt[0]) / (tt[-1] - tt[0]) * (len(tt) - 1), 0, len(tt) - 1 - 1e-9)
        i = int(x)
        f = x - i
        p = self.pos[:, i] * (1 - f) + self.pos[:, i + 1] * f
        q0, q1 = self.quat[:, i], self.quat[:, i + 1]
        q1 = np.where((np.sum(q0 * q1, -1) < 0)[:, None], -q1, q1)
        return quat_to_mat(q0 * (1 - f) + q1 * f), p

    def actor_active(self, t):
        """(A,) bool at time t (nearest pose sample)."""
        if self.active is None:
            return np.ones(self.pos.shape[0], bool)
        tt = self.times
        i = int(np.clip(np.round((t - tt[0]) / (tt[-1] - tt[0]) * (len(tt) - 1)), 0, len(tt) - 1))
        return self.active[:, i]

    def body_pose(self, t):
        """(R (B,3,3), T (B,3)): body-local -> scene ENU at time t."""
        Ra, Ta = self.actor_pose(t)
        R = np.empty((self.n_bodies, 3, 3))
        T = np.empty((self.n_bodies, 3))
        for i in self._order:
            b = self.bodies[i]
            if b.parent is None:
                Rp, Tp = Ra[b.actor], Ta[b.actor]
            else:
                Rp, Tp = R[b.parent], T[b.parent]
            if b.kind == "rotor":
                Rl = axis_angle(b.axis, b.phase0 + 2 * np.pi * b.spin_hz * t)
                R[i] = Rp @ Rl
                T[i] = Tp + Rp @ b.hub
            else:
                R[i], T[i] = Rp, Tp
        return R, T

    def body_pose_many(self, ts):
        """body_pose for many times at once: (R (K,B,3,3), T (K,B,3)) for ts (K,)."""
        ts = np.atleast_1d(np.asarray(ts, np.float64))
        tt = self.times
        x = np.clip((ts - tt[0]) / (tt[-1] - tt[0]) * (len(tt) - 1), 0, len(tt) - 1 - 1e-9)
        i = x.astype(np.int64)
        f = (x - i)[None, :, None]
        Ta = self.pos[:, i] * (1 - f) + self.pos[:, i + 1] * f                     # (A,K,3)
        q0, q1 = self.quat[:, i], self.quat[:, i + 1]
        q1 = np.where((np.sum(q0 * q1, -1) < 0)[..., None], -q1, q1)
        Ra = quat_to_mat(q0 * (1 - f) + q1 * f)                                    # (A,K,3,3)
        K = len(ts)
        R = np.empty((K, self.n_bodies, 3, 3))
        T = np.empty((K, self.n_bodies, 3))
        for j in self._order:
            b = self.bodies[j]
            if b.parent is None:
                Rp, Tp = Ra[b.actor], Ta[b.actor]
            else:
                Rp, Tp = R[:, b.parent], T[:, b.parent]
            if b.kind == "rotor":
                Rl = axis_angle(b.axis, b.phase0 + 2 * np.pi * b.spin_hz * ts)
                R[:, j] = Rp @ Rl
                T[:, j] = Tp + Rp @ b.hub
            else:
                R[:, j], T[:, j] = Rp, Tp
        return R, T

    def actor_active_many(self, ts):
        """(K,A) bool: actor_active at each of ts (K,)."""
        ts = np.atleast_1d(np.asarray(ts, np.float64))
        if self.active is None:
            return np.ones((len(ts), self.pos.shape[0]), bool)
        tt = self.times
        i = np.clip(np.round((ts - tt[0]) / (tt[-1] - tt[0]) * (len(tt) - 1)), 0, len(tt) - 1).astype(np.int64)
        return self.active[:, i].T

    def actor_track(self, a, t):
        """Pivot position (len(t),3) and rotation (len(t),3,3) of actor a at times t (for MBP)."""
        t = np.atleast_1d(np.asarray(t, np.float64))
        tt = self.times
        x = np.clip((t - tt[0]) / (tt[-1] - tt[0]) * (len(tt) - 1), 0, len(tt) - 1 - 1e-9)
        i = x.astype(np.int64)
        f = (x - i)[:, None]
        P = self.pos[a, i] * (1 - f) + self.pos[a, i + 1] * f
        q0, q1 = self.quat[a, i], self.quat[a, i + 1]
        q1 = np.where((np.sum(q0 * q1, -1) < 0)[:, None], -q1, q1)
        return P, quat_to_mat(q0 * (1 - f) + q1 * f)

    # ------------------------------------------------------------------ scattering
    def device_arrays(self, xp, band="X", pol="VV"):
        """Per-sample constant arrays on xp (numpy or cupy)."""
        lam = C0 / materials.BANDS_HZ[band]
        tab = materials._table_db(band, pol)                      # (n_mat, n_theta+1) dB
        s0 = 10 ** (tab.astype(np.float64) / 10)
        hard = self.edge.astype(np.float64)
        um, inv = np.unique(self.mat, return_inverse=True)            # per material, not per sample (436k calls)
        metal = np.array([materials.MATERIAL_NAMES[m].startswith(("metal", "steel", "vehicle", "container", "ship"))
                          or materials.is_hard_target(np.array([m]))[0] for m in um], bool)[inv.ravel()]
        # hard-point RCS at boresight [m^2]: corners ~ small trihedral, edges ~ short dihedral; metal much stronger
        a = 0.25
        tri = 4 * np.pi * a ** 4 / (3 * lam ** 2)                 # ~ 9 dBsm for a = 0.25 m at X
        dih = 8 * np.pi * (a * a) ** 2 / lam ** 2 / 4             # short dihedral, reduced
        rcs_hard = np.where(hard == 2, tri, np.where(hard == 1, dih, 0.0)) * np.where(metal, 1.0, 0.05)
        return dict(
            pts=xp.asarray(self.pts), nrm=xp.asarray(self.nrm), body=xp.asarray(self.body),
            s0tab=xp.asarray(s0.ravel()), ntheta=s0.shape[1], mat=xp.asarray(self.mat),   # linear sigma0 table
            rcs_hard=xp.asarray(rcs_hard), spec=xp.asarray(np.where(metal | (hard == 0), 1.0, 0.0)),
            phase=xp.asarray(self.phase), lam=lam, step=materials._TAB_STEP_DEG,
            spec_w=np.radians(3.0), hard_w=np.radians(25.0),
        )

    def sample_frames(self, xp, dev, t, enu_to_local, origin_local, normals=True):
        """Sample positions (P,3) and normals (P,3) (None when normals=False) in the synth local frame at time t."""
        R, T = self.body_pose(t)
        M = np.einsum("bij,jk->bik", np.transpose(R, (0, 2, 1)), enu_to_local)     # local->ECEF: p @ R^T @ B
        Tl = T @ enu_to_local + origin_local
        Mb = xp.asarray(M)[dev["body"]]
        Tb = xp.asarray(Tl)[dev["body"]]
        p = xp.einsum("pi,pij->pj", dev["pts"], Mb) + Tb
        return p, (xp.einsum("pi,pij->pj", dev["nrm"], Mb) if normals else None)

    def sample_active(self, t):
        """(P,) bool: the sample's actor is in the scene at time t."""
        return self.actor_active(t)[self._body_actor][self.body]

    def scatterers(self, xp, dev, t, tx_local, enu_to_local, origin_local):
        """Scatterer positions (P,3) in the synth local frame and complex amplitudes (P,) at time t.

        tx_local: (3,) antenna position in the synth local frame (ECEF minus synth origin);
        enu_to_local: (3,3) rows = ENU unit vectors in ECEF (scene.enu_basis); origin_local: scene ENU origin in the
        synth local frame."""
        p, n = self.sample_frames(xp, dev, t, enu_to_local, origin_local)
        los = xp.asarray(tx_local) - p
        los /= xp.linalg.norm(los, axis=1, keepdims=True)
        c = xp.clip(xp.sum(n * los, axis=1), -1.0, 1.0)
        front = c > 0
        th = xp.arccos(xp.clip(c, 0.0, 1.0))
        idx = xp.minimum((th * (180.0 / np.pi / dev["step"])).astype(xp.int64), dev["ntheta"] - 1)
        s0 = dev["s0tab"][dev["mat"] * dev["ntheta"] + idx]
        sig = s0 * self.area
        sig += dev["spec"] * 4 * np.pi * self.area ** 2 / dev["lam"] ** 2 * xp.exp(-(th / dev["spec_w"]) ** 2)
        sig += dev["rcs_hard"] * xp.exp(-(th / dev["hard_w"]) ** 2)
        amp = xp.where(front, xp.sqrt(sig), 0.0) * dev["phase"]
        if self.active is not None:
            on = self.actor_active(t)[self._body_actor].astype(np.float64)
            amp = amp * xp.asarray(on)[dev["body"]]
        return p, amp


def load_movers(path_npz, path_json=None, seed=0, actor_filter=None):
    """Load a tt_radar_movers_v1 export. actor_filter: optional callable(actor dict) -> bool to keep actors."""
    path_json = path_json or os.path.splitext(path_npz)[0] + ".json"
    with open(path_json) as f:
        meta = json.load(f)
    if meta.get("schema") != "tt_radar_movers_v1":
        raise ValueError(f"unexpected mover schema {meta.get('schema')}")
    z = np.load(path_npz)
    legend = {int(k): v for k, v in meta.get("material_legend", {}).items()}
    lut = np.array([materials.resolve_material(legend.get(i, "unknown")) for i in range(max(legend, default=0) + 1)])
    bodies = []
    for b in meta["bodies"]:
        bodies.append(Body(name=b.get("name", ""), actor=int(b["actor"]), parent=b.get("parent"),
                           kind=b.get("kind", "rigid"), hub=np.asarray(b.get("hub_offset_m", [0, 0, 0]), float),
                           axis=np.asarray(b.get("spin_axis", [0, 0, 1]), float), spin_hz=float(b.get("spin_hz", 0)),
                           phase0=float(b.get("phase0_rad", 0))))
    keep = np.ones(len(z["body_points"]), bool)
    if actor_filter is not None:
        ok = np.array([bool(actor_filter(a)) for a in meta["actors"]])
        keep = ok[np.array([bodies[i].actor for i in z["body_index"]])]
    return MoverSet(z["body_points"][keep], z["body_normals"][keep], z["body_index"][keep],
                    lut[z["body_material"][keep]], z["body_edge"][keep], bodies, z["times"], z["pos"], z["quat"],
                    actors=meta["actors"], spacing_m=meta.get("point_spacing_m", 0.35), seed=seed,
                    active=z["active"] if "active" in z.files else None), meta
