"""EMI and jamming injection in the CPHD FX domain.

Every source is a ground (or airborne) emitter with a position, an antenna (rfecho.emitter_antenna.EmitterAntenna:
omni / tracking the satellite / fixed pointing / scanning) and a waveform. Per pulse p the one-way link

    P_rx(p) = P_tx * G_e(p) * G_r(p) * lambda^2 / ((4 pi R_p)^2 * L)

uses the radar receive antenna gain G_r towards the emitter (rfecho.antenna when present, else the CPHD AntPattern fit in
rfecho.emitter_antenna; this is
what makes main-lobe vs side-lobe jamming differ by 40-50 dB), the emitter gain towards the satellite G_e (which
depends on whether it tracks the satellite), the true slant range and Earth blockage (no signal when the satellite
is below the emitter's horizon).

Calibration. The FX-domain signal is in sqrt(RCS) units (|a|^2 = sigma m^2 for a point target), and thermal noise
has per-sample variance  noise_var = NESZ * A_res * N_pulses * N_samples  (same as run_sim --nesz-db). Each
source is scaled by its energy spectral density relative to thermal noise N0 = k T_sys in the bin's receive
window T_w = 1/SCSS:

    noise jammer (PSD J0 = P_rx/B)       ratio per bin = J0 / N0
    CW / narrowband tone (power P_rx)    peak-bin ratio = P_rx T_w / N0, sinc leakage to neighbours
    pulsed EMI (power P_rx, width tau,   ratio = P_rx tau / (B N0 T_w) inside its band; each frequency arrives at
      chirp rate K_i, band B)            its group delay tau_a + (f-f_i)/K_i - (f-f_c)/K_radar, and only the bins
                                         whose delay falls inside the TOA window are kept (stationary phase)
    impulsive EMI (peak P_rx, width tau) ratio = P_rx tau^2 / (N0 T_w), flat spectrum at a random delay
    repeater / DRFM false targets        coherent point-like returns at the emitter's two-way delay plus
                                         offsets: |a|^2 = 4 pi R^2 P_out G_e G_r / (P_t G0^2) (sim RCS units)

so jammer-to-noise and jammer-to-signal come out of the physics, not of a chosen JNR. The model is the FX domain
of a matched-filter receiver (CPHD FX convention); a deramp receiver would map interference differently.
Polarisation mismatch (default 3 dB, circular emitter into a linear radar) and extra losses are per emitter.

Configuration is a list of dicts (JSON); see PRESETS and `emitters_from_config`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from . import cphd_io as cio
from .emitter_antenna import EmitterAntenna, RadarAntenna, radar_rx_pattern

C = 299_792_458.0
KB = 1.380649e-23

KINDS = ("noise", "tone", "pulsed", "impulsive", "repeater")


@dataclass
class Emitter:
    kind: str = "noise"                 # noise | tone | pulsed | impulsive | repeater
    name: str = ""
    lat: float = float("nan")          # emitter position (deg, deg, m HAE) or ...
    lon: float = float("nan")
    h: float = 0.0
    offset_enu: tuple = None           # ... metres E,N,U from the scene reference point
    vel_enu: tuple = (0.0, 0.0, 0.0)   # m/s, constant velocity (ship / aircraft jammer)
    power_w: float = 100.0             # transmitter output power (W); repeater: saturated output power
    antenna: dict = field(default_factory=lambda: {"kind": "omni", "gain_dbi": 0.0})
    pol_loss_db: float = 3.0
    loss_db: float = 1.0               # cables, radome, atmosphere
    min_elev_deg: float = 0.0          # horizon / terrain mask
    # spectrum (Hz). f_center None = radar centre frequency
    f_center: float = None
    bandwidth: float = 50e6
    # noise jammer extras
    sweep_hz: float = 0.0              # swept-spot: centre sweeps +-sweep_hz/2 (sawtooth)
    sweep_period_s: float = 1e-3
    duty: float = 1.0                  # on fraction (blinking); period on_period_s
    on_period_s: float = 0.5
    # tone extras
    tones: list = None                 # list of offsets (Hz) from f_center; default [0]
    phase_noise_hz: float = 10.0       # Wiener phase-noise linewidth
    # pulsed EMI extras
    prf: float = 1000.0
    pulse_width: float = 10e-6
    chirp: float = None                # Hz/s; None -> bandwidth/pulse_width (up-chirp); 0 -> unmodulated pulse
    prf_jitter: float = 0.0            # fractional PRI jitter
    t0: float = None                   # first emission time (s); None -> random
    # impulsive extras
    rate_hz: float = 2000.0            # impulses per second (Poisson)
    # repeater extras
    false_ranges_m: list = None        # extra slant-range offsets of the false targets (m); default [0]
    false_dopplers_hz: list = None     # matching Doppler offsets (Hz); default 0
    repeater_gain_db: float = None     # linear-repeater gain; None -> saturated at power_w
    sensitivity_dbm: float = -80.0     # repeater needs this much of our pulse to trigger

    def ecef(self, col, t):
        """(P,3) ECEF position at times t."""
        if self.offset_enu is not None:
            ref = np.asarray(col.srp, float)
            base_enu = np.asarray(self.offset_enu, float)
        else:
            ref = cio.llh_to_ecef(self.lat, self.lon, self.h)
            base_enu = np.zeros(3)
        enu = base_enu[None] + np.asarray(self.vel_enu, float)[None] * (np.asarray(t) - float(np.mean(t)))[:, None]
        return cio.enu_to_ecef(enu, ref), ref


def _llh(ecef):
    lat, lon, h = cio.ecef_to_llh(np.asarray(ecef, float))
    return np.array([[float(lat), float(lon), float(h)]])


# ------------------------------------------------------------------------------------------- presets
PRESETS = {
    # broadband noise from a ground jammer that tracks the satellite (worst case for a SAR)
    "barrage_tracking": dict(kind="noise", power_w=100.0, bandwidth=1.2e9,
                             antenna={"kind": "tracking", "gain_dbi": 30.0, "jitter_deg": 0.2}),
    # same jammer with a fixed beam (does not track): only the pulses when the satellite is near its beam are hit
    "barrage_fixed": dict(kind="noise", power_w=100.0, bandwidth=1.2e9,
                          antenna={"kind": "fixed", "gain_dbi": 30.0, "az_deg": 90.0, "el_deg": 45.0}),
    # spot noise on part of the radar band
    "spot_tracking": dict(kind="noise", power_w=20.0, bandwidth=60e6, f_center_offset=50e6,
                          antenna={"kind": "tracking", "gain_dbi": 25.0}),
    # swept spot jammer
    "swept_spot": dict(kind="noise", power_w=20.0, bandwidth=30e6, sweep_hz=400e6, sweep_period_s=0.37,
                       antenna={"kind": "tracking", "gain_dbi": 25.0}),
    # unintentional narrowband RFI: a few carriers (e.g. X-band links / VSATs) from an omni-ish antenna
    "cw_rfi": dict(kind="tone", power_w=5.0, tones=[-120e6, 15e6, 180e6], antenna={"kind": "omni", "gain_dbi": 3.0}),
    # rotating ground / ship surveillance radar sharing the band: classic pulsed EMI
    "pulsed_scan_radar": dict(kind="pulsed", power_w=25e3, bandwidth=20e6, pulse_width=1e-6, chirp=0.0,
                              prf=1200.0, prf_jitter=0.02,
                              antenna={"kind": "scan", "gain_dbi": 30.0, "rpm": 24.0, "el_deg": 1.0}),
    # another SAR (same chirp family) illuminating the area: coherent-looking streaks
    "pulsed_other_sar": dict(kind="pulsed", power_w=2e3, bandwidth=300e6, pulse_width=40e-6, prf=4000.0,
                             antenna={"kind": "tracking", "gain_dbi": 40.0}),
    # broadband impulsive EMI (arcing, ignition, power-line corona)
    "impulsive": dict(kind="impulsive", power_w=1.0, pulse_width=5e-9, rate_hz=5e3,
                      antenna={"kind": "omni", "gain_dbi": 0.0}),
    # DRFM repeater placing false targets around itself
    "drfm_false_targets": dict(kind="repeater", power_w=10.0, false_ranges_m=[0.0, 40.0, 80.0, 120.0],
                               false_dopplers_hz=[0.0, 0.0, 0.0, 0.0], antenna={"kind": "tracking", "gain_dbi": 20.0}),
}


def emitters_from_config(cfg):
    """cfg: path to JSON, JSON string, a dict or a list of dicts. Each dict may name a preset ("preset": name)
    and override any Emitter field. f_center_offset (Hz) is relative to the radar centre frequency."""
    if isinstance(cfg, str):
        cfg = json.loads(open(cfg).read() if not cfg.lstrip().startswith(("[", "{")) else cfg)
    if isinstance(cfg, dict):
        cfg = cfg.get("emitters", [cfg])
    out = []
    for i, d in enumerate(cfg):
        d = dict(d)
        base = dict(PRESETS[d.pop("preset")]) if "preset" in d else {}
        base.update(d)
        off = base.pop("f_center_offset", None)
        e = Emitter(**base)
        e._f_offset = off
        e.name = e.name or f"{e.kind}{i}"
        out.append(e)
    return out


def parse_jam_arg(s):
    """CLI shorthand  PRESET@LAT,LON[,H]  or  PRESET@E,N[,U]m  (metres from the scene centre); extra
    key=value pairs after ';' override fields, e.g.  barrage_tracking@120,-900m;power_w=10"""
    head, *kvs = s.split(";")
    name, _, where = head.partition("@")
    d = {"preset": name}
    if where:
        if where.endswith("m"):
            v = [float(x) for x in where[:-1].split(",")]
            d["offset_enu"] = tuple(v + [0.0] * (3 - len(v)))
        else:
            v = [float(x) for x in where.split(",")]
            d["lat"], d["lon"] = v[0], v[1]
            if len(v) > 2:
                d["h"] = v[2]
    else:
        d["offset_enu"] = (0.0, 0.0, 0.0)
    for kv in kvs:
        k, _, v = kv.partition("=")
        d[k.strip()] = json.loads(v) if v.strip()[:1] in "[{" or _isnum(v) else v
    return d


def _isnum(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------- helpers
def radar_lfm_rate(col):
    m = re.search(r"<(?:\w+:)?TxWFParameters>.*?</(?:\w+:)?TxWFParameters>", col.xml or "", re.S)
    if m:
        k = re.search(r"<(?:\w+:)?LFMRate>([^<]+)<", m.group(0))
        if k and float(k.group(1)) != 0:
            return float(k.group(1))
        pl = re.search(r"<(?:\w+:)?PulseLength>([^<]+)<", m.group(0))
        if pl:
            return col.fxbw / float(pl.group(1))
    return col.fxbw / 50e-6


def radar_tx_power_w(col, default=400.0):
    m = re.search(r"<(?:\w+:)?TxWFParameters>.*?<(?:\w+:)?Power>([^<]+)<", col.xml or "", re.S)
    return 10 ** (float(m.group(1)) / 10) if m else default      # CPHD Power is in dBW


def noise_var_from_nesz(nesz_db, res_area_m2, n_pulses, n_samples):
    return 10 ** (nesz_db / 10) * res_area_m2 * n_pulses * n_samples


def _cgauss(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64) * np.float32(np.sqrt(0.5))


def _band(f, fc, bw, edge=0.05):
    """Raised-cosine-edged rect of width bw around fc (amplitude^2 response)."""
    x = np.abs(f - fc) - bw / 2 * (1 - edge)
    w = bw * edge
    return np.where(x <= 0, 1.0, np.where(x >= w, 0.0, 0.5 * (1 + np.cos(np.pi * x / max(w, 1e-9)))))


# ------------------------------------------------------------------------------------------- main entry
def apply(sig, col, emitters, noise_var, tsys_k=650.0, seed=0, rx_ant=None, tx_ant=None, pulse_batch=256,
          progress=True):
    """Add every emitter's interference to `sig` (N, Ns complex64, in place). Returns a JSON-able label dict."""
    rng = np.random.default_rng(seed + 7_000)
    rx_ant = rx_ant or radar_rx_pattern(col, "rcv")
    tx_ant = tx_ant or radar_rx_pattern(col, "tx")
    pv = col.pvp
    npul, ns = sig.shape
    n = np.arange(ns)
    sgn = int(col.sgn)
    fc = float(col.fxc)
    lam = C / fc
    k_radar = radar_lfm_rate(col)
    n0 = KB * tsys_k
    rcv = pv["RcvPos"]
    tx = pv["TxPos"]
    srp = pv["SRPPos"]
    r0 = np.linalg.norm(srp - tx, axis=1) + np.linalg.norm(srp - rcv, axis=1)
    t_ref = pv["TxTime"] + r0 / C                       # arrival time of the SRP echo, per pulse
    sc0, scss = pv["SC0"], pv["SCSS"]
    tw = 1.0 / scss
    toa1 = pv.get("TOA1", -0.5 * tw)
    toa2 = pv.get("TOA2", 0.5 * tw)
    labels = {"model": "rfecho.interference v1", "tsys_k": tsys_k, "noise_var": float(noise_var),
              "rx_antenna": rx_ant.describe(), "emitters": []}

    for e in emitters:
        if e.kind not in KINDS:
            raise ValueError(f"unknown emitter kind {e.kind}")
        f_e = (fc + (getattr(e, "_f_offset", None) or 0.0)) if e.f_center is None else e.f_center
        pos, _ = e.ecef(col, t_ref)
        d = rcv - pos                                       # emitter -> satellite
        R = np.linalg.norm(d, axis=1)
        llh = _llh(pos.mean(0))[0]
        basis = np.stack(cio._enu_basis(llh[0], llh[1]))   # rows: E, N, U
        los_enu = (d / R[:, None]) @ basis.T
        elev = np.degrees(np.arcsin(np.clip(los_enu[:, 2], -1, 1)))
        visible = elev > e.min_elev_deg
        ant = EmitterAntenna(**{**e.antenna, "seed": seed})
        g_e = ant.gain_to(los_enu, t_ref - t_ref[0])
        g_r = rx_ant.gain_towards(col, pos.mean(0))       # (P,) dBi
        loss = e.pol_loss_db + e.loss_db
        p_rx = e.power_w * 10 ** ((g_e + g_r - loss) / 10) * lam ** 2 / (4 * np.pi * R) ** 2 * visible
        rdot = np.gradient(R, t_ref)
        dop_scale = 1.0 - rdot / C                          # received-frequency scale (one way)
        hit = np.zeros(npul, bool)
        jnr_bin = np.zeros(npul)                            # peak per-bin interference-to-noise ratio
        energy = np.zeros(npul)

        if e.kind == "noise":
            on = _duty(e, t_ref, rng)
            for a in range(0, npul, pulse_batch):
                b = min(npul, a + pulse_batch)
                f = sc0[a:b, None] + n[None] * scss[a:b, None]
                ctr = f_e + _sweep(e, t_ref[a:b])
                shape = _band(f, ctr[:, None] * dop_scale[a:b, None], e.bandwidth)
                ratio = (p_rx[a:b] / e.bandwidth / n0 * on[a:b])[:, None] * shape
                amp = np.sqrt(noise_var * ratio).astype(np.float32)
                live = ratio.max(1) > 0
                if live.any():
                    sig[a:b][live] += amp[live] * _cgauss(rng, (int(live.sum()), ns))
                jnr_bin[a:b] = ratio.max(1)
                energy[a:b] = (noise_var * ratio).sum(1)
                hit[a:b] = live
        elif e.kind == "tone":
            offs = e.tones or [0.0]
            pw = p_rx / len(offs)
            dt = np.diff(t_ref, prepend=t_ref[0])
            for fo in offs:
                f0 = (f_e + fo) * dop_scale
                ph0 = rng.uniform(0, 2 * np.pi)
                pn = np.cumsum(rng.standard_normal(npul) * np.sqrt(2 * np.pi * e.phase_noise_hz * np.maximum(dt, 0)))
                # coherent carrier: one-way delay plus the offset from the radar's reference carrier
                phase = 2 * np.pi * ((f_e + fo) - fc) * (t_ref - t_ref[0]) - 2 * np.pi * (f_e + fo) * R / C + ph0 + pn
                for a in range(0, npul, pulse_batch):
                    b = min(npul, a + pulse_batch)
                    f = sc0[a:b, None] + n[None] * scss[a:b, None]
                    k = np.sinc((f - f0[a:b, None]) * tw[a:b, None])
                    pk = pw[a:b] * tw[a:b] / n0
                    amp = np.sqrt(noise_var * pk)[:, None] * k
                    sig[a:b] += (amp * np.exp(1j * phase[a:b])[:, None]).astype(np.complex64)
                    jnr_bin[a:b] = np.maximum(jnr_bin[a:b], pk * (k ** 2).max(1))
                    energy[a:b] += (np.abs(amp) ** 2).sum(1)
                    hit[a:b] |= (pk * (k ** 2).max(1)) > 1e-3
        elif e.kind == "pulsed":
            ki = (e.bandwidth / e.pulse_width) if e.chirp is None else e.chirp
            pri = 1.0 / e.prf
            t0 = rng.uniform(0, pri) if e.t0 is None else e.t0
            jit = rng.standard_normal  # per-pulse PRI jitter, deterministic per emission index
            esd = p_rx * e.pulse_width / e.bandwidth / n0  # x 1/T_w per bin below
            for p in range(npul):
                if p_rx[p] <= 0:
                    continue
                # emissions whose arrival can overlap this pulse's TOA window
                te_lo = t_ref[p] + toa1[p] - R[p] / C - e.pulse_width - 2 * abs(e.bandwidth / k_radar)
                te_hi = t_ref[p] + toa2[p] - R[p] / C + e.pulse_width + 2 * abs(e.bandwidth / k_radar)
                k0, k1 = math.floor((te_lo - t0) / pri), math.ceil((te_hi - t0) / pri)
                if k1 - k0 > 400:
                    k1 = k0 + 400
                f = sc0[p] + n * scss[p]
                fi = f_e * dop_scale[p]
                inb = np.abs(f - fi) <= e.bandwidth / 2
                if not inb.any():
                    continue
                row = np.zeros(ns, np.complex128)
                for k in range(k0, k1 + 1):
                    jk = np.random.default_rng((seed, k & 0xFFFFFFFF)).standard_normal(2)
                    te = t0 + (k + e.prf_jitter * jk[0]) * pri
                    tau = te + R[p] / C + e.pulse_width / 2 - t_ref[p]        # pulse-centre arrival vs SRP echo
                    if ki != 0:
                        tg = tau + (f - fi) / ki - (f - fc) / k_radar
                        Phi = 2 * np.pi * (f * tau + (f - fi) ** 2 / (2 * ki) - (f - fc) ** 2 / (2 * k_radar))
                        keep = inb & (tg >= toa1[p]) & (tg <= toa2[p])
                    else:
                        # unmodulated pulse of width tau_i: sinc spectrum around fi, dispersed by our matched filter
                        tg = tau - (f - fc) / k_radar
                        Phi = 2 * np.pi * (f * tau - (f - fc) ** 2 / (2 * k_radar))
                        keep = inb & (tg >= toa1[p] - e.pulse_width / 2) & (tg <= toa2[p] + e.pulse_width / 2)
                    if not keep.any():
                        continue
                    if ki != 0:
                        mag = np.sqrt(noise_var * esd[p] / tw[p])
                    else:
                        spec = np.sinc((f - fi) * e.pulse_width)
                        mag = np.sqrt(noise_var * p_rx[p] * e.pulse_width ** 2 / (n0 * tw[p])) * spec
                    row += keep * mag * np.exp(sgn * 1j * Phi + 1j * 2 * np.pi * jk[1])
                if np.any(row):
                    sig[p] += row.astype(np.complex64)
                    hit[p] = True
                    jnr_bin[p] = (np.abs(row) ** 2).max() / noise_var
                    energy[p] = (np.abs(row) ** 2).sum()
        elif e.kind == "impulsive":
            lam_n = e.rate_hz * tw
            counts = rng.poisson(lam_n)
            for p in np.nonzero(counts)[0]:
                if p_rx[p] <= 0:
                    continue
                f = sc0[p] + n * scss[p]
                tau = rng.uniform(toa1[p], toa2[p], counts[p])
                pw = p_rx[p] * rng.exponential(1.0, counts[p])
                mag = np.sqrt(noise_var * pw * e.pulse_width ** 2 / (n0 * tw[p]))
                spec = np.sinc(np.outer(np.ones(counts[p]), (f - fc) * e.pulse_width))
                row = (mag[:, None] * spec * np.exp(sgn * 1j * 2 * np.pi * np.outer(tau, f)
                                                    + 1j * rng.uniform(0, 2 * np.pi, (counts[p], 1)))).sum(0)
                sig[p] += row.astype(np.complex64)
                hit[p] = True
                jnr_bin[p] = (np.abs(row) ** 2).max() / noise_var
                energy[p] = (np.abs(row) ** 2).sum()
        elif e.kind == "repeater":
            pt = radar_tx_power_w(col)
            g_t = tx_ant.gain_towards(col, pos.mean(0))
            p_in = pt * 10 ** ((g_t + g_e - e.pol_loss_db) / 10) * lam ** 2 / (4 * np.pi * R) ** 2 * visible
            trig = 10 * np.log10(np.maximum(p_in, 1e-30)) + 30 > e.sensitivity_dbm
            p_out = np.full(npul, e.power_w) if e.repeater_gain_db is None else np.minimum(
                e.power_w, p_in * 10 ** (e.repeater_gain_db / 10))
            g0 = 10 ** (tx_ant.gain0_dbi / 10) * 10 ** (rx_ant.gain0_dbi / 10)
            rcs_eq = 4 * np.pi * R ** 2 * p_out * 10 ** ((g_e + g_r - loss) / 10) / (pt * g0) * trig
            rngs = e.false_ranges_m or [0.0]
            dops = e.false_dopplers_hz or [0.0] * len(rngs)
            dt2 = (np.linalg.norm(tx - pos, axis=1) + R - r0) / C
            for dr, fd in zip(rngs, dops):
                a_amp = np.sqrt(rcs_eq / len(rngs))
                for a in range(0, npul, pulse_batch):
                    b = min(npul, a + pulse_batch)
                    f = sc0[a:b, None] + n[None] * scss[a:b, None]
                    tt = (dt2[a:b] + 2 * dr / C)[:, None]
                    ph = sgn * 2 * np.pi * f * tt + 2 * np.pi * fd * (t_ref[a:b] - t_ref[0])[:, None]
                    sig[a:b] += (a_amp[a:b, None] * np.exp(1j * ph)).astype(np.complex64)
            hit = trig.copy()
            jnr_bin = rcs_eq / noise_var
            energy = rcs_eq * ns
            labels.setdefault("false_targets", []).append(
                {"emitter": e.name, "range_offsets_m": list(map(float, rngs)), "doppler_offsets_hz": list(map(float, dops)),
                 "mean_rcs_eq_dbsm": float(10 * np.log10(np.mean(rcs_eq[trig]) + 1e-30)) if trig.any() else None})

        lab = {k: v for k, v in asdict(e).items() if v is not None}
        lab.update({
            "position_llh": [float(x) for x in llh],
            "f_center_hz": float(f_e),
            "visible_fraction": float(visible.mean()),
            "pulses_hit_fraction": float(hit.mean()),
            "rx_gain_dbi_mean": float(np.mean(g_r)),
            "rx_gain_rel_peak_db": float(np.mean(g_r) - rx_ant.gain0_dbi),
            "emitter_gain_dbi_min_max": [float(np.min(g_e)), float(np.max(g_e))],
            "slant_range_km_mean": float(R.mean() / 1e3),
            "p_rx_dbm_max": float(10 * np.log10(p_rx.max() + 1e-30) + 30),
            "jnr_per_bin_db_max": float(10 * np.log10(jnr_bin.max() + 1e-30)),
            "jnr_per_bin_db_median_hit": float(10 * np.log10(np.median(jnr_bin[hit]) + 1e-30)) if hit.any() else None,
            "interference_to_noise_energy_db": float(10 * np.log10(energy.sum() / (noise_var * npul * ns) + 1e-30)),
            "per_pulse_jnr_db": np.round(10 * np.log10(jnr_bin + 1e-30), 2).astype(float).tolist(),
        })
        labels["emitters"].append(lab)
        if progress:
            print(f"  {e.name}: {e.kind} at {llh[0]:.5f},{llh[1]:.5f}  Grx {lab['rx_gain_dbi_mean']:.1f} dBi "
                  f"({lab['rx_gain_rel_peak_db']:.1f} dB re peak), Gem {lab['emitter_gain_dbi_min_max']}, "
                  f"peak JNR/bin {lab['jnr_per_bin_db_max']:.1f} dB, hits {lab['pulses_hit_fraction']:.2f}, "
                  f"I/N {lab['interference_to_noise_energy_db']:.1f} dB", flush=True)
    return labels


def _duty(e, t, rng):
    if e.duty >= 1:
        return np.ones(len(t))
    ph = rng.uniform(0, e.on_period_s)
    return (((t - t[0] + ph) % e.on_period_s) < e.duty * e.on_period_s).astype(float)


def _sweep(e, t):
    if not e.sweep_hz:
        return np.zeros(len(t))
    x = (t / e.sweep_period_s) % 1.0
    return (x - 0.5) * e.sweep_hz


# ------------------------------------------------------------------------------------------- CLI glue
def add_cli_args(ap):
    """--jam PRESET@WHERE[;k=v...] (repeatable), --jam-config FILE.json, --tsys-k, --list-jam-presets."""
    g = ap.add_argument_group("EMI / jamming (rfecho.interference)")
    g.add_argument("--jam", action="append", default=[], metavar="PRESET@LAT,LON | PRESET@E,N[,U]m",
                   help="add an emitter from a preset, e.g. barrage_tracking@80,-40m;power_w=1 (repeatable). "
                        f"Presets: {', '.join(PRESETS)}")
    g.add_argument("--jam-config", default="", help="JSON list of emitter dicts (fields of interference.Emitter)")
    g.add_argument("--tsys-k", type=float, default=650.0, help="radar system noise temperature for J/N (K)")
    g.add_argument("--jam-seed", type=int, default=None)
    return g


def from_cli(a, sig, col, noise_var, out_json=None, progress=True):
    """Apply --jam / --jam-config to sig in place. Returns labels (or None when no emitter was asked for)."""
    cfg = [parse_jam_arg(s) for s in (a.jam or [])]
    jc = getattr(a, "jam_config", "")
    if jc:
        d = json.loads(jc if jc.lstrip().startswith(("[", "{")) else open(jc).read())
        cfg += d.get("emitters", [d]) if isinstance(d, dict) else list(d)
    if not cfg:
        return None
    seed = a.jam_seed if getattr(a, "jam_seed", None) is not None else getattr(a, "seed", 0)
    labels = apply(sig, col, emitters_from_config(cfg), noise_var, tsys_k=a.tsys_k, seed=seed, progress=progress)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(labels, f, indent=1, default=float)
    return labels
