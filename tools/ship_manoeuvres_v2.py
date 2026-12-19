"""MIT. Ocean dataset v2 ship manoeuvres and the kinematic planing model.

A manoeuvre acts only inside the recorded window (clock >= 0); the seakeeping pre-roll before it is straight at the
initial heading and speed. Types (heading offsets are relative to the initial heading yaw0, ENU, CCW positive):
  straight      constant heading and speed
  arc           constant-rate turn from t_on (rate_deg_s, signed)
  s_turn        heading offset amplitude_deg * sin(2 pi (t - t_on) / period_s) from t_on
  speed_change  straight, speed ramps v0 -> v1 from t_on with |dv/dt| <= accel_mps2 (optionally with an arc rate)
Displacement hulls follow these as autopilot / thrust COMMANDS (Clarke83 + rudder and thrust limits: the realised
path lags them); 'kinematic_planing_v1' craft follow the ideal path exactly, with a prescribed attitude:
  trim (bow up) vs length Froude number (hump peak near Fr 0.8, ~2.5 deg fully planing), dynamic rise of the hull
  with Fr, inward bank in turns (0.6 x the coordinated-turn angle atan(v r / g)), acceleration trim, and a heave /
  pitch response to the dominant sea at the encounter frequency. Not hydrodynamic: no planing lift, porpoising,
  spray or slamming loads.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.80665
MODEL = 'kinematic_planing_v1'
SPEED_MIN, SPEED_MAX = 0.5, 20.0
RAMP_S = 1.5


def speed_bins(lo=0.0, hi=SPEED_MAX, n=4):
    """Equal-width speed bins over the sampler range; centres are the mBP hypothesis speeds."""
    edges = np.linspace(lo, hi, n + 1)
    return edges.tolist(), ((edges[:-1] + edges[1:]) / 2).tolist()


def max_turn_rate(length, speed, planing):
    """rad/s: displacement hulls r' = r L / V <= 0.4 (and <= 3 deg/s); planing lateral acceleration <= 0.5 g, <= 12 deg/s."""
    if planing:
        return min(math.radians(12.0), 0.5 * G / max(speed, 1.0))
    return min(math.radians(3.0), 0.4 * max(speed, 0.3) / length)


def max_accel(length):
    return float(np.clip(8.0 / length, 0.02, 1.5))


def sample(rng, length, speed, v_range, planing, p_straight=0.5):
    """Draw one manoeuvre spec (dict) for a hull; ~p_straight straight, the rest arc / s-turn / speed change."""
    u = rng.uniform()
    rmax = max_turn_rate(length, speed, planing)
    t_on = float(rng.uniform(0.5, 4.0))
    sign = float(rng.choice([-1.0, 1.0]))
    m = dict(motion_model=MODEL if planing else 'clarke83_spectral_pressure', t_on=t_on, v0=float(speed))
    rest = (1 - p_straight) / 3
    if u < p_straight:
        m.update(type='straight', t_on=0.0)
    elif u < p_straight + rest:
        m.update(type='arc', rate_deg_s=sign * math.degrees(rmax) * float(rng.uniform(0.3, 1.0)))
    elif u < p_straight + 2 * rest:
        period = float(rng.uniform(6.0, 14.0))
        amp = min(math.degrees(rmax) * period / (2 * math.pi) * float(rng.uniform(0.4, 1.0)), 35.0)
        m.update(type='s_turn', period_s=period, amplitude_deg=sign * amp)
    else:
        a = max_accel(length)
        lo, hi = v_range
        dv = float(rng.uniform(0.3, 1.0)) * a * (10.0 - t_on) * float(rng.choice([-1.0, 1.0]))
        v1 = float(np.clip(speed + dv, max(lo, SPEED_MIN), hi))
        m.update(type='speed_change', v1=v1, accel_mps2=a,
                 rate_deg_s=(sign * math.degrees(rmax) * float(rng.uniform(0.2, 0.6)) if rng.uniform() < 0.3 else 0.0))
    return m


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def heading_offset(m, clock):
    """Commanded heading offset (rad) at simulation clock (s, 0 = start of the recorded window)."""
    t = np.maximum(np.asarray(clock, float) - m.get('t_on', 0.0), 0.0)
    kind = m.get('type', 'straight')
    tr = RAMP_S   # turn entry: the yaw rate ramps in linearly over RAMP_S (rudder / bank build-up, no rate step)
    if kind == 'arc' or (kind == 'speed_change' and m.get('rate_deg_s')):
        return np.radians(m['rate_deg_s']) * np.where(t < tr, t ** 2 / (2 * tr), t - tr / 2)
    if kind == 's_turn':
        return np.radians(m['amplitude_deg']) * np.sin(2 * math.pi * t / m['period_s']) * _smoothstep(t / tr)
    return np.zeros_like(t)


def speed_command(m, clock):
    v0 = m['v0']
    if m.get('type') != 'speed_change':
        return np.full_like(np.asarray(clock, float), v0)
    t = np.maximum(np.asarray(clock, float) - m['t_on'], 0.0)
    dv = m['v1'] - v0
    ramp = abs(dv) / m['accel_mps2']
    return v0 + dv * np.clip(t / max(ramp, 1e-6), 0, 1)


def ideal_path(m, yaw0, clock):
    """Ideal kinematics over clock (ascending, starting at 0): e, n relative to the recording start, heading, speed,
    yaw rate, longitudinal acceleration."""
    clock = np.asarray(clock, float)
    psi = yaw0 + heading_offset(m, clock)
    v = speed_command(m, clock)
    dt = np.diff(clock, prepend=clock[0])
    e = np.cumsum(v * np.cos(psi) * dt)
    n = np.cumsum(v * np.sin(psi) * dt)
    e -= e[0]
    n -= n[0]
    r = np.gradient(psi, clock) if len(clock) > 2 else np.zeros_like(clock)
    a = np.gradient(v, clock) if len(clock) > 2 else np.zeros_like(clock)
    return e, n, psi, v, r, a


def recorded_points(m, speed, recorded_s, step=0.25):
    """Recorded-window path for route planning, initial heading +x, starting at the origin."""
    mm = dict(m, v0=float(speed))
    t = np.arange(0.0, recorded_s + 0.1 + 1e-9, step)
    e, n, *_ = ideal_path(mm, 0.0, t)
    return np.column_stack([e, n])


def planing_attitude(length, beam, draft, v, r, a, clock, hs, tp, wave_from_rad, heading, seed):
    """Prescribed heave (m, + up), roll (rad, + = left side up), pitch (rad, + = bow down) arrays."""
    fr = v / math.sqrt(G * length)
    on = np.clip((fr - 0.3) / 0.3, 0, 1)
    trim = np.radians(2.5 * np.clip((fr - 0.3) / 0.7, 0, 1) + 3.0 * np.exp(-((fr - 0.8) / 0.35) ** 2) * on)
    trim = trim + np.radians(np.clip(a, -2, 2) * 0.6)                      # squat aft when accelerating
    rise = 0.25 * draft * np.clip((fr - 0.5) / 1.0, 0, 1)
    bank = -0.6 * np.arctan(v * r / G)                                     # into the turn (left turn: left side down)
    rng = np.random.default_rng(seed)
    wp = 2 * math.pi / max(tp, 1.0)
    kp = wp ** 2 / G
    beta = (wave_from_rad + math.pi) - heading                             # wave travel direction relative to heading
    # encounter frequency, capped at 1 Hz: a small hull does not follow shorter encounters (it bridges the crests)
    we = np.clip(np.abs(wp - kp * v * np.cos(beta)), 0.3, 2 * math.pi * 1.0)
    ph = rng.uniform(0, 2 * math.pi, 3)
    tcl = np.asarray(clock, float)
    hs_eff = min(hs, 0.6 * length / 8)
    heave_w = 0.35 * hs_eff * np.sin(np.cumsum(we) * np.gradient(tcl) + ph[0])
    pitch_w = 0.5 * np.arctan(math.pi * hs_eff * kp / (2 * math.pi)) * np.sin(np.cumsum(we) * np.gradient(tcl) + ph[1])
    roll_w = 0.3 * np.arctan(math.pi * hs_eff * kp / (2 * math.pi)) * np.sin(np.cumsum(we) * np.gradient(tcl) * 0.7 + ph[2])
    return rise + heave_w, bank + roll_w, -trim + pitch_w
