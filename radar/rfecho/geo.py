"""Curved-earth helpers shared by orbit.py, antenna.py and farclutter.py.

WGS84 throughout. The scene packs use a flat local ENU tangent plane, which is fine inside ~1 km but drops below the
ellipsoid as d^2 / (2 R): 2 cm at 500 m, 2 m at 5 km, 31 m at 20 km, 200 m at 50 km. Anything outside the main
scene (sidelobe and ambiguity clutter, open-ocean footprints of several km) goes through `surface_to_ecef`, which puts
points on the ellipsoid (plus a height above it) instead of on the tangent plane.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np

from .cphd_io import _enu_basis, ecef_to_llh, llh_to_ecef

A_WGS84 = 6378137.0
F_WGS84 = 1 / 298.257223563
E2_WGS84 = F_WGS84 * (2 - F_WGS84)
GM = 3.986004418e14            # m^3/s^2
J2 = 1.08262668e-3
OMEGA_E = 7.2921150e-5         # rad/s (IERS)
C = 299792458.0


def enu_basis(lat, lon):
    """(3, 3) rows e, n, u in ECEF."""
    return np.stack(_enu_basis(lat, lon))


def ellipsoid_normal(ecef):
    """Unit geodetic normal (ellipsoid 'up') at ECEF points [..., 3]."""
    lat, lon, _ = ecef_to_llh(ecef)
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def surface_to_ecef(origin_llh, east, north, height=0.0):
    """Tangent-plane offsets (east, north) [m] about origin_llh, dropped onto the WGS84 ellipsoid along its normal,
    then raised by `height` [m above the ellipsoid, HAE]. Horizontal distances match the tangent plane to
    ~d^3/R^2 (1 mm at 20 km). Returns ECEF [..., 3]."""
    lat0, lon0 = origin_llh[0], origin_llh[1]
    o = llh_to_ecef(lat0, lon0, 0.0)
    B = enu_basis(lat0, lon0)
    e = np.asarray(east, np.float64)
    n = np.asarray(north, np.float64)
    p = o + e[..., None] * B[0] + n[..., None] * B[1]
    lat, lon, _ = ecef_to_llh(p)
    return llh_to_ecef(lat, lon, np.broadcast_to(np.asarray(height, np.float64), lat.shape))


def curvature_drop_m(d_m, lat_deg=45.0):
    """Approximate drop of the ellipsoid below the tangent plane at horizontal distance d [m]."""
    r = A_WGS84 * (1 - F_WGS84 * np.sin(np.radians(lat_deg)) ** 2)
    return np.asarray(d_m) ** 2 / (2 * r)


# ----------------------------------------------------------------------------------------------- time / frames
def gmst_rad(t_utc: _dt.datetime) -> float:
    """Greenwich mean sidereal angle (IAU 1982), rad. Good to ~0.1 s of time, which is all we need for an
    ECI <-> ECEF rotation consistent with a real epoch (sun position, local time of the pass)."""
    if t_utc.tzinfo is not None:
        t_utc = t_utc.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    jd = (t_utc - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0 + 2451545.0
    T = (jd - 2451545.0) / 36525.0
    g = 67310.54841 + (876600 * 3600 + 8640184.812866) * T + 0.093104 * T ** 2 - 6.2e-6 * T ** 3
    return float(np.radians((g % 86400) / 240.0))


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sun_direction_eci(t_utc: _dt.datetime):
    """Unit vector to the sun in a mean-equator ECI frame (low-precision almanac, ~0.01 deg)."""
    if t_utc.tzinfo is not None:
        t_utc = t_utc.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    n = (t_utc - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    return np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])


def sun_elevation_deg(t_utc: _dt.datetime, ecef):
    """Sun elevation above the local horizon at an ECEF point (deg)."""
    s = rot_z(-gmst_rad(t_utc)) @ sun_direction_eci(t_utc)
    return float(np.degrees(np.arcsin(np.clip(s @ ellipsoid_normal(np.asarray(ecef)), -1, 1))))


__all__ = ["surface_to_ecef", "ellipsoid_normal", "curvature_drop_m", "gmst_rad", "rot_z", "sun_direction_eci",
           "sun_elevation_deg", "enu_basis", "llh_to_ecef", "ecef_to_llh"]
