"""Move a real collect's geometry to another site: the antenna track relative to the scene reference point is
kept (graze, squint, range, aperture), rotated about the local vertical to a chosen look azimuth and carried to the
new reference point. Gives a realistic Umbra-like collect for simulating places without real data."""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import numpy as np

from . import cphd_io as cio


def _basis(llh):
    e, n, u = cio._enu_basis(llh[0], llh[1])
    return np.stack([e, n, u], 1)               # columns: ENU unit vectors in ECEF


def retarget(col: cio.Collect, lat, lon, hae, look_az_deg=None) -> cio.Collect:
    """Copy of `col` with every position/velocity PVP and the reference points moved to (lat, lon, hae).
    look_az_deg: azimuth (from north, clockwise) of the direction from the scene to the antenna at the reference
    pulse; default keeps the original."""
    src_llh = cio.ecef_to_llh(col.srp)
    B0, B1 = _basis(src_llh), _basis((lat, lon))
    O0, O1 = np.asarray(col.srp, float), cio.llh_to_ecef(lat, lon, hae)
    d = 0.0 if look_az_deg is None else np.radians(look_az_deg - col.azimuth_deg)
    # azimuth is clockwise from north, i.e. a rotation by -d about up in ENU
    c, s = np.cos(-d), np.sin(-d)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M = B1 @ Rz @ B0.T
    pos = lambda x: (np.asarray(x, float) - O0) @ M.T + O1
    vec = lambda x: np.asarray(x, float) @ M.T
    out = copy.copy(col)
    out.pvp = dict(col.pvp)
    for k in ("TxPos", "RcvPos", "SRPPos"):
        if k in out.pvp:
            out.pvp[k] = pos(out.pvp[k])
    for k in ("TxVel", "RcvVel"):
        if k in out.pvp:
            out.pvp[k] = vec(out.pvp[k])
    out.srp = pos(col.srp)
    root = ET.fromstring(col.xml)
    ET.register_namespace("", cio._ns(root))

    def set_xyz(path, v):
        e = cio._find(root, path)
        if e is not None:
            for tag, x in zip("XYZ", v):
                cio._set(e, tag, float(x))

    def get_xyz(path):
        e = cio._find(root, path)
        return None if e is None else cio._xyz(e)

    for path in ("SceneCoordinates/IARP/ECF", "ReferenceGeometry/SRP/ECF"):
        v = get_xyz(path)
        if v is not None:
            set_xyz(path, pos(v))
    for path in ("SceneCoordinates/ReferenceSurface/Planar/uIAX", "SceneCoordinates/ReferenceSurface/Planar/uIAY"):
        v = get_xyz(path)
        if v is not None:
            set_xyz(path, vec(v))
    ll = cio._find(root, "SceneCoordinates/IARP/LLH")
    if ll is not None:
        lla = cio.ecef_to_llh(get_xyz("SceneCoordinates/IARP/ECF"))
        for tag, x in zip(("Lat", "Lon", "HAE"), lla):
            cio._set(ll, tag, float(x))
    for path in ("ReferenceGeometry/Monostatic/AzimuthAngle", "ReferenceGeometry/Monostatic/ARPPos",
                 "ReferenceGeometry/Monostatic/ARPVel"):
        e = cio._find(root, path)
        if e is None:
            continue
        if path.endswith("AzimuthAngle"):
            e.text = repr(float((float(e.text) + np.degrees(d)) % 360))
        elif path.endswith("Pos"):
            set_xyz(path, pos(get_xyz(path)))
        else:
            set_xyz(path, vec(get_xyz(path)))
    corners = cio._find(root, "SceneCoordinates/ImageAreaCornerPoints")
    if corners is not None:                       # (ImageArea extents are relative to the IARP and stay)
        for p in list(corners):
            la, lo = float(cio._find(p, "Lat").text), float(cio._find(p, "Lon").text)
            nla, nlo, _ = cio.ecef_to_llh(pos(cio.llh_to_ecef(la, lo, src_llh[2])))
            cio._set(p, "Lat", float(nla))
            cio._set(p, "Lon", float(nlo))
    out.xml = ET.tostring(root, encoding="unicode")
    return out
