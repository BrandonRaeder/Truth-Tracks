"""CPHD 1.x (FX domain) I/O for rfecho.

Phase convention (validated end to end with FastSAR 0.1.8 on the Umbra Port of LA collect, see
scripts/validate_points.py):

    delta_toa[p, k] = (|TxPos[p]-x_k| + |RcvPos[p]-x_k| - |TxPos[p]-SRPPos[p]| - |RcvPos[p]-SRPPos[p]|) / c   [s]
    f[p, n]         = SC0[p] + n * SCSS[p]                                                                  [Hz]
    signal[p, n]    = sum_k a_k * exp(SGN * 1j * 2*pi * f[p, n] * delta_toa[p, k])

with SGN the file's Global/SGN (-1 for Umbra). This is the CPHD 1.x standard model (the SRP has zero phase,
a scatterer farther than the SRP has phase SGN*2*pi*f*dTOA) and is what FastSAR's read_cphd expects.

Troposphere: real CPHD data contain the tropospheric delay; PVP TDTropoSRP gives it at the SRP and FastSAR
removes it (multiplies by exp(+j 2 pi f TDTropoSRP)) when nonzero. Purely geometric synthetic data must therefore
be written with TDTropoSRP = 0 (write_cphd's default tropo='zero'), or synthesised with
delta_toa(..., tropo=True) (adds TDTropoSRP[p]) and written with tropo='keep'.
"""
from __future__ import annotations

import copy
import dataclasses
import re
import xml.etree.ElementTree as ET

import numpy as np

C = 299792458.0
NS = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"


# ----------------------------------------------------------------------------------------------- XML helpers
def _ns(root):
    m = re.match(r"\{(.*)\}", root.tag)
    return m.group(1) if m else ""


def _q(ns, path):
    return "/".join(f"{{{ns}}}{p}" if ns else p for p in path.split("/"))


def _find(root, path):
    return root.find(_q(_ns(root), path))


def _ftext(root, path, default=None):
    e = _find(root, path)
    return default if e is None or e.text is None else float(e.text)


def _set(root, path, value):
    e = _find(root, path)
    if e is None:
        return False
    if isinstance(value, float):
        e.text = f"{value:.17E}"
    else:
        e.text = str(value)
    return True


def _xyz(e):
    ns = _ns(e) if e is not None else ""
    return np.array([float(e.find(_q(ns, k)).text) for k in "XYZ"])


def _pvp_layout(root):
    """[(name, word_offset, size_words, numpy dtype)] from the XML PVP block (incl. TxAntenna/RcvAntenna/AddedPVP)."""
    ns = _ns(root)
    pvp = root.find(_q(ns, "PVP"))
    out = []

    def add(name, el):
        off = int(el.find(_q(ns, "Offset")).text)
        size = int(el.find(_q(ns, "Size")).text)
        fmt = el.find(_q(ns, "Format")).text.strip()
        if "=" in fmt:
            parts = [p for p in fmt.split(";") if p]
            base = parts[0].split("=")[1]
            sub = ">" + {"F8": "f8", "F4": "f4", "I8": "i8", "U8": "u8"}[base]
            dt = np.dtype((sub, (len(parts),)))
        else:
            dt = np.dtype(">" + {"F8": "f8", "F4": "f4", "I8": "i8", "I4": "i4", "U8": "u8", "U4": "u4"}[fmt])
        out.append((name, off, size, dt))

    for el in pvp:
        tag = el.tag.split("}")[-1]
        if tag in ("TxAntenna", "RcvAntenna"):
            for sub in el:
                add(sub.tag.split("}")[-1], sub)
        elif tag == "AddedPVP":
            add(el.find(_q(ns, "Name")).text.strip(), el)
        else:
            add(tag, el)
    return out


def _pvp_dtype(root, nbytes):
    lay = _pvp_layout(root)
    return np.dtype({"names": [n for n, *_ in lay], "formats": [d for *_, d in lay],
                     "offsets": [8 * o for _, o, _, _ in lay], "itemsize": nbytes})


# ----------------------------------------------------------------------------------------------- Collect
@dataclasses.dataclass
class Collect:
    xml: str
    sgn: int
    num_vectors: int
    num_samples: int
    fxc: float
    fxbw: float
    srp: np.ndarray
    pvp: dict
    support: bytes = b""            # raw support block (copied through on write)
    header: dict = dataclasses.field(default_factory=dict)
    source: str = ""

    # --- geometry helpers
    @property
    def _root(self):
        return ET.fromstring(self.xml)

    def _mono(self, tag):
        return _ftext(self._root, f"ReferenceGeometry/Monostatic/{tag}")

    @property
    def graze_deg(self) -> float:
        v = self._mono("GrazeAngle")
        if v is not None:
            return v
        ref = self._ref_index
        arp = 0.5 * (self.pvp["TxPos"][ref] + self.pvp["RcvPos"][ref]) - self.srp
        up = self.srp / np.linalg.norm(self.srp)
        return float(np.degrees(np.arcsin(arp @ up / np.linalg.norm(arp))))

    @property
    def azimuth_deg(self) -> float:
        v = self._mono("AzimuthAngle")
        if v is not None:
            return v
        ref = self._ref_index
        lat, lon, _ = ecef_to_llh(self.srp)
        e, n, _ = _enu_basis(lat, lon)
        arp = 0.5 * (self.pvp["TxPos"][ref] + self.pvp["RcvPos"][ref]) - self.srp
        return float(np.degrees(np.arctan2(arp @ e, arp @ n)) % 360)

    @property
    def _ref_index(self) -> int:
        e = _find(self._root, "Channel/Parameters/RefVectorIndex")
        return int(e.text) if e is not None else self.num_vectors // 2

    @property
    def iarp_llh(self) -> np.ndarray:
        r = self._root
        ll = _find(r, "SceneCoordinates/IARP/LLH")
        if ll is not None:
            return np.array([_ftext(ll, "Lat"), _ftext(ll, "Lon"), _ftext(ll, "HAE")])
        return np.array(ecef_to_llh(self.iarp_ecef))

    @property
    def iarp_ecef(self) -> np.ndarray:
        return _xyz(_find(self._root, "SceneCoordinates/IARP/ECF"))

    @property
    def uIAX(self) -> np.ndarray:
        return _xyz(_find(self._root, "SceneCoordinates/ReferenceSurface/Planar/uIAX"))

    @property
    def uIAY(self) -> np.ndarray:
        return _xyz(_find(self._root, "SceneCoordinates/ReferenceSurface/Planar/uIAY"))

    def freqs(self, pulse_idx=None) -> np.ndarray:
        """f[p, n] = SC0[p] + n*SCSS[p] (Hz) for the given pulses (default all)."""
        sl = slice(None) if pulse_idx is None else pulse_idx
        return self.pvp["SC0"][sl, None] + np.arange(self.num_samples)[None, :] * self.pvp["SCSS"][sl, None]


# ----------------------------------------------------------------------------------------------- geodesy
_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)


def llh_to_ecef(lat, lon, h):
    lat, lon = np.radians(lat), np.radians(lon)
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - _E2) + h) * np.sin(lat)], -1)


def ecef_to_llh(ecef):
    x, y, z = np.moveaxis(np.asarray(ecef, np.float64), -1, 0)
    b = _A * (1 - _F)
    ep2 = (_A ** 2 - b ** 2) / b ** 2
    p = np.hypot(x, y)
    th = np.arctan2(z * _A, p * b)
    lat = np.arctan2(z + ep2 * b * np.sin(th) ** 3, p - _E2 * _A * np.cos(th) ** 3)
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(np.arctan2(y, x)), p / np.cos(lat) - n


def _enu_basis(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return e, n, u


def enu_to_ecef(enu, ref_ecef):
    """ENU offsets [..., 3] (m) about ref_ecef -> ECEF [..., 3]."""
    lat, lon, _ = ecef_to_llh(ref_ecef)
    e, n, u = _enu_basis(lat, lon)
    return np.asarray(ref_ecef) + np.asarray(enu, np.float64) @ np.stack([e, n, u])


# ----------------------------------------------------------------------------------------------- reading
def _parse_header(f):
    first = f.readline().decode().strip()
    if not first.startswith("CPHD/"):
        raise ValueError(f"not a CPHD file: {first!r}")
    kv = {"VERSION": first.split("/")[1]}
    while True:
        line = f.readline()
        if not line or line.startswith(b"\x0c"):
            break
        s = line.decode().rstrip("\n")
        if ":=" in s:
            k, v = s.split(":=", 1)
            kv[k.strip()] = v.strip()
    return kv


def load_collect(path) -> Collect:
    """Header + XML + support + PVP of a CPHD 1.x file (the signal block need not be present). Channel 0 only."""
    with open(path, "rb") as f:
        hdr = _parse_header(f)
        f.seek(int(hdr["XML_BLOCK_BYTE_OFFSET"]))
        xml = f.read(int(hdr["XML_BLOCK_SIZE"])).decode()
        support = b""
        if "SUPPORT_BLOCK_SIZE" in hdr:
            f.seek(int(hdr["SUPPORT_BLOCK_BYTE_OFFSET"]))
            support = f.read(int(hdr["SUPPORT_BLOCK_SIZE"]))
        root = ET.fromstring(xml)
        nb = int(_find(root, "Data/NumBytesPVP").text)
        ch = _find(root, "Data/Channel")
        nv = int(_find(ch, "NumVectors").text)
        nsmp = int(_find(ch, "NumSamples").text)
        pvp_off = int(_find(ch, "PVPArrayByteOffset").text)
        f.seek(int(hdr["PVP_BLOCK_BYTE_OFFSET"]) + pvp_off)
        raw = f.read(nv * nb)
    if len(raw) != nv * nb:
        raise ValueError(f"PVP block truncated: {len(raw)} of {nv * nb} bytes")
    arr = np.frombuffer(raw, _pvp_dtype(root, nb))
    pvp = {}
    for name in arr.dtype.names:
        a = np.asarray(arr[name])
        pvp[name] = a.astype(a.dtype.newbyteorder("=")) if a.dtype.kind != "f" else a.astype(np.float64)
    params = _find(root, "Channel/Parameters")
    srp = _xyz(_find(root, "ReferenceGeometry/SRP/ECF"))
    return Collect(xml=xml, sgn=int(_find(root, "Global/SGN").text), num_vectors=nv, num_samples=nsmp,
                   fxc=_ftext(params, "FxC"), fxbw=_ftext(params, "FxBW"), srp=srp, pvp=pvp, support=support,
                   header=hdr, source=str(path))


# ----------------------------------------------------------------------------------------------- decimation
def _sync_xml(col: Collect, ref_index: int | None = None) -> str:
    """Rewrite the XML fields that depend on the PVPs / array sizes."""
    root = ET.fromstring(col.xml)
    ET.register_namespace("", _ns(root))
    p = col.pvp
    _set(root, "Data/Channel/NumVectors", col.num_vectors)
    _set(root, "Data/Channel/NumSamples", col.num_samples)
    _set(root, "Global/Timeline/TxTime1", float(p["TxTime"].min()))
    _set(root, "Global/Timeline/TxTime2", float(p["TxTime"].max()))
    _set(root, "Global/FxBand/FxMin", float(p["FX1"].min()))
    _set(root, "Global/FxBand/FxMax", float(p["FX2"].max()))
    tmin = min(p["TOA1"].min(), p.get("TOAE1", p["TOA1"]).min())
    tmax = max(p["TOA2"].max(), p.get("TOAE2", p["TOA2"]).max())
    _set(root, "Global/TOASwath/TOAMin", float(tmin))
    _set(root, "Global/TOASwath/TOAMax", float(tmax))
    pr = "Channel/Parameters/"
    _set(root, pr + "FxC", float(0.5 * (p["FX1"].max() + p["FX2"].min())) if col.fxc is None else float(col.fxc))
    _set(root, pr + "FxBW", float(col.fxbw))
    _set(root, pr + "TOASaved", float((p["TOA2"] - p["TOA1"]).max()))
    if "TOAE1" in p:
        _set(root, pr + "TOAExtended/TOAExtSaved", float((p["TOAE2"] - p["TOAE1"]).max()))
    if ref_index is not None:
        _set(root, pr + "RefVectorIndex", int(ref_index))
    return ET.tostring(root, encoding="unicode")


def decimate(collect: Collect, pulse_step=1, sample_step=1, pulse_slice=None, sample_slice=None) -> Collect:
    """Keep pulses arange(N)[pulse_slice][::pulse_step] (original PVP times/positions untouched) and samples
    arange(Ns)[sample_slice][::sample_step] (truncated to a multiple of sample_step: NumSamples = n_sel // step).
    SC0 moves to the first kept sample, SCSS *= sample_step, FX1/FX2 = first/last kept frequency, TOA1/TOA2 (and
    TOAE1/TOAE2) are clipped to the new unambiguous window +-1/(2 SCSS), and the XML is updated to match."""
    col = copy.deepcopy(collect)
    pidx = np.arange(col.num_vectors)[pulse_slice if pulse_slice is not None else slice(None)][::pulse_step]
    sidx = np.arange(col.num_samples)[sample_slice if sample_slice is not None else slice(None)]
    nnew = len(sidx) // sample_step
    if len(pidx) < 2 or nnew < 2:
        raise ValueError("decimation leaves fewer than 2 pulses or samples")
    s0 = int(sidx[0])
    pvp = {k: np.ascontiguousarray(v[pidx]) for k, v in col.pvp.items()}
    sc0 = pvp["SC0"] + s0 * pvp["SCSS"]
    scss = pvp["SCSS"] * sample_step
    flast = sc0 + (nnew - 1) * scss
    pvp["SC0"], pvp["SCSS"] = sc0, scss
    pvp["FX1"] = np.maximum(pvp["FX1"], sc0)          # valid band stays inside the kept samples
    pvp["FX2"] = np.minimum(pvp["FX2"], flast)
    half = 0.5 / scss * 0.999
    for a, b in (("TOA1", "TOA2"), ("TOAE1", "TOAE2")):
        if a in pvp:
            pvp[a] = np.maximum(pvp[a], -half)
            pvp[b] = np.minimum(pvp[b], half)
    col.pvp = pvp
    col.num_vectors, col.num_samples = len(pidx), nnew
    col.fxc = float(0.5 * (pvp["FX1"].mean() + pvp["FX2"].mean()))
    col.fxbw = float((pvp["FX2"] - pvp["FX1"]).mean())
    old_ref = collect._ref_index
    ref = int(np.argmin(np.abs(pidx - old_ref)))
    col.xml = _sync_xml(col, ref_index=ref)
    col.header = {}
    return col


# ----------------------------------------------------------------------------------------------- model
def delta_toa(collect: Collect, pts_ecef, pulse_idx=None, tropo=False) -> np.ndarray:
    """(|TxPos-x| + |RcvPos-x| - |TxPos-SRP| - |RcvPos-SRP|)/c [s], float64, shape [P, K] (P = len(pulse_idx),
    K points). SRP is each pulse's SRPPos. tropo=True adds the PVP TDTropoSRP (mimics a real echo; then write
    with tropo='keep')."""
    sl = slice(None) if pulse_idx is None else pulse_idx
    tx = np.atleast_2d(collect.pvp["TxPos"][sl])
    rx = np.atleast_2d(collect.pvp["RcvPos"][sl])
    srp = np.atleast_2d(collect.pvp["SRPPos"][sl])
    x = np.atleast_2d(np.asarray(pts_ecef, np.float64))
    r = (np.linalg.norm(tx[:, None] - x[None], axis=-1) + np.linalg.norm(rx[:, None] - x[None], axis=-1)
         - (np.linalg.norm(tx - srp, axis=-1) + np.linalg.norm(rx - srp, axis=-1))[:, None])
    dt = r / C
    if tropo and "TDTropoSRP" in collect.pvp:
        dt = dt + np.atleast_1d(collect.pvp["TDTropoSRP"][sl])[:, None]
    return dt


# ----------------------------------------------------------------------------------------------- writing
def _align(n, a=64):
    return (n + a - 1) // a * a


def write_cphd(path, collect: Collect, signal, tropo="zero", classification="UNCLASSIFIED"):
    """Write a single-channel CPHD 1.1.0 (CF8) with the collect's XML, support arrays and PVPs and the signal
    [num_vectors, num_samples]. tropo='zero' writes TDTropoSRP = 0 (geometric synthetic data, see module doc);
    'keep' writes the collect's values. signal=None writes everything before the signal block (a header-only file
    as umbra.fetch_header makes, for simulating)."""
    if signal is not None:
        signal = np.asarray(signal)
    if signal is not None and signal.shape != (collect.num_vectors, collect.num_samples):
        raise ValueError(f"signal shape {signal.shape} != {(collect.num_vectors, collect.num_samples)}")
    col = copy.copy(collect)
    col.pvp = dict(collect.pvp)
    if tropo == "zero" and "TDTropoSRP" in col.pvp:
        col.pvp["TDTropoSRP"] = np.zeros(col.num_vectors)
    elif tropo not in ("zero", "keep"):
        raise ValueError("tropo must be 'zero' or 'keep'")
    if "SIGNAL" in col.pvp:
        col.pvp["SIGNAL"] = np.ones(col.num_vectors, np.int64)
    xml = _sync_xml(col)
    root = ET.fromstring(xml)
    ns = _ns(root)
    _set(root, "Data/SignalArrayFormat", "CF8")
    for tag in ("SignalArrayByteOffset", "PVPArrayByteOffset"):
        _set(root, f"Data/Channel/{tag}", 0)
    # compressed / multi-channel not supported
    if len(root.findall(_q(ns, "Data/Channel"))) != 1:
        raise ValueError("only single-channel collects are supported")
    xml_b = ('<?xml version="1.0" encoding="UTF-8"?>' + ET.tostring(root, encoding="unicode")).encode()
    nb = int(_find(root, "Data/NumBytesPVP").text)
    dt = _pvp_dtype(root, nb)
    pv = np.zeros(col.num_vectors, dt)
    for name in dt.names:
        if name in col.pvp:
            pv[name] = col.pvp[name]
    pvp_b = pv.tobytes()
    if signal is not None:
        sig = np.empty(signal.shape + (2,), ">f4")
        sig[..., 0] = signal.real
        sig[..., 1] = signal.imag
    sig_nbytes = col.num_vectors * col.num_samples * 8
    hdr_size = 1024
    xml_off = hdr_size
    sup_off = _align(xml_off + len(xml_b) + 2)
    nsup = int(_find(root, "Data/NumSupportArrays").text) if _find(root, "Data/NumSupportArrays") is not None else 0
    support = col.support if nsup else b""
    pvp_off = _align(sup_off + len(support)) if support else sup_off
    sig_off = _align(pvp_off + len(pvp_b))
    kv = [("XML_BLOCK_SIZE", len(xml_b)), ("XML_BLOCK_BYTE_OFFSET", xml_off)]
    if support:
        kv += [("SUPPORT_BLOCK_SIZE", len(support)), ("SUPPORT_BLOCK_BYTE_OFFSET", sup_off)]
    kv += [("PVP_BLOCK_SIZE", len(pvp_b)), ("PVP_BLOCK_BYTE_OFFSET", pvp_off),
           ("SIGNAL_BLOCK_SIZE", sig_nbytes), ("SIGNAL_BLOCK_BYTE_OFFSET", sig_off),
           ("CLASSIFICATION", classification), ("RELEASE_INFO", "")]
    head = ("CPHD/1.1.0\n" + "".join(f"{k} := {v}\n" for k, v in kv)).encode() + b"\x0c\n"
    assert len(head) <= hdr_size
    with open(path, "wb") as f:
        f.write(head.ljust(hdr_size, b"\0"))
        f.write(xml_b + b"\x0c\n")
        if support:
            f.seek(sup_off)
            f.write(support)
        f.seek(pvp_off)
        f.write(pvp_b)
        if signal is not None:
            f.seek(sig_off)
            f.write(sig.tobytes())
    return path
