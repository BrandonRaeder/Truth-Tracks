# Orbits, antenna pattern and far clutter (rfecho add-on, Nov 2026)

Four new modules. None of the existing files changed. They have no dependencies beyond numpy and scipy, plus
rasterio for the DEM and land-cover download and pyproj for the geoid (optional).

| Module | What it does |
|---|---|
| `geo.py` | WGS84 curved-earth helpers. `surface_to_ecef(origin_llh, east, north, hae)` drops tangent-plane offsets onto the ellipsoid. Use it for anything beyond about 1 km: the tangent plane is 2 m too high at 5 km and 31 m too high at 20 km. Also GMST, the sun direction and the sun elevation. |
| `antenna.py` | Antenna patterns in CPHD direction-cosine space, and per-pulse antenna frames. |
| `orbit.py` | J2 LEO orbit on a rotating earth, Umbra-like spotlight pass design, and a full CPHD `Collect` built from the pass. |
| `farclutter.py` | Sidelobe clutter, range-ambiguity clutter and azimuth-ambiguity clutter from outside the scene, with its own FX synthesis. |

## orbit.py

```python
from rfecho import orbit, cphd_io as cio
ps = orbit.design_pass((lat, lon, hae), graze_deg=45, squint_deg=5, side="R", node="desc", alt_km=525,
                       epoch="2026-06-01T18:00:00Z")          # epoch = UTC at centre of aperture
col, info = orbit.build_collect(ps, duration_s=10, prf=6600, bandwidth_hz=636e6)   # Umbra-like defaults
ps = orbit.random_pass((lat, lon, hae), rng)                     # graze 30-60, squint +-25, alt 500-560, side/node random
pos, vel = ps.states_ecef(t_rel)                                 # ECEF state at any time relative to COA (e.g. optical frames)
```

**Orbit model**
- The orbit is circular and sun-synchronous by default (inclination 97.4–97.6°).
- It is propagated with two-body + J2 gravity (DOP853) and rotated to ECEF with GMST at the real epoch, so the pass is consistent with the sun position and local time.
- The pass solver finds the RAAN and argument of latitude that give the requested graze, squint, side and node.

**Squint convention.** Squint is measured in the scene's ground plane, from the zero-Doppler direction; positive means looking forward. Umbra's metadata uses a different convention: for the Port of LA collect, Umbra reports 19.7° and this definition gives 14.9°.

**Validation against the real Umbra-07 Port of LA pass**
- With the same graze, squint, side and epoch, the satellite lands within 2.2 km and 35 m/s of the real ARP.
- The range history curvature is 35.26 m/s² against 35.11 m/s² real.
- Twist, slope and layover agree to about 0.2°.

**What `build_collect` writes**
- Separate Tx and Rcv positions (RcvTime = TxTime + two-way delay).
- Spotlight antenna frames in TxACX/TxACY and RcvACX/RcvACY.
- aFDOP and the tropo delay (TDTropoSRP).
- Image area and corner points.
- XML from the Umbra-07 template with every geometry, timing and waveform field rewritten.
- The Umbra antenna table as the support block.

`info` holds the pass and waveform parameters (`native_prf_hz`, graze, squint, azimuth, slant range, sun elevation, LTAN, resolutions and so on). Keep `native_prf_hz` if you decimate in slow time afterwards.

For small scenes, pass `window_s` (the receive and FX window, which sets the sample count) or use `cio.decimate`.

## antenna.py

**Patterns.** `gain_db` returns absolute dBi; `gain_rel_db` returns dB relative to the peak.
```python
pat = antenna.AntennaPattern.umbra()                  # measured Umbra-07 table: 46.0 dBi, first null DC 0.0125
pat = antenna.AntennaPattern.from_collect(col, "tx")  # support array -> GainPoly -> Umbra fallback
pat = antenna.AntennaPattern.circular(3.0, 9.8e9, taper=1)
pat = antenna.AntennaPattern.rectangular(3.5, 0.7, 9.6e9)
g = pat.gain_db(dcx, dcy, front=None, freq=None)
```

**Frames and gains toward points**
```python
dcx, dcy, front = antenna.direction_cosines(col, pts_ecef, pulse_idx, side="tx" | "rcv")   # (P, K)
g2 = antenna.two_way_gain_db(col, pts_ecef, pulse_idx)     # two-way, 0 dB = boresight
```

**Frame source.** Frames come from the PVP ACX/ACY when they point at the SRP. Otherwise a spotlight frame is used: boresight on the SRP, ACY along the velocity. The fallback matters because collects moved with `regeom.retarget` keep stale ACX/ACY.

**Beyond the measured table (±0.05 DC, ±2.9°)**
- The mean sidelobe envelope is fitted to the table's outer ring and is never flatter than the ITU-R S.465 slope of −25 dB per decade.
- Floor −10 dBi; back lobe −10 dBi.

## farclutter.py

```python
from rfecho import farclutter as fc
far = fc.make_far_clutter(col, native_prf=info["native_prf_hz"], k_max=2, exclude_half_m=600,
                          landcover="worldcover")      # or "sea", "land", or callable(lat, lon)
sig_far, st = fc.synth_far(col, far, device="gpu")
signal = sig_main + sig_far
```

**Which cells are included.** Cells must be in an echo band and above the gain floor:
- Echo band: band k = 0 (the same pulse, outside the scene) or a range ambiguity k = ±1, ±2, where the echo is from the pulse sent k PRIs earlier (k > 0) or later (k < 0).
- Gain floor: two-way gain at COA above `floor_db` (default −70 dB) relative to the SRP.

**Placement and backscatter**
- Points sit on WGS84 at Copernicus GLO-30 heights plus the geoid.
- ESA WorldCover classes map to rfecho materials, with σ⁰ from the local incidence.
- Clutter gets speckle and K-texture.
- Built-up cells get Poisson bright scatterers: 60 per km², 18 ± 7 dBsm.
- `user_targets` lets you add ships or platforms.

**Synthesis, per pulse**
- Tx position at TxTime − k·PRI.
- Rcv position of the current pulse.
- Delay relative to the current SRP reference.
- Two-way gain, interpolated between 17 nodes along the aperture.
- A hard receive-window gate.

**Azimuth ambiguities** come out naturally at the native PRF. On a slow-time-decimated collect, pass `native_prf`: each point is then kept only while its Doppler, aliased at the native PRF, falls inside the decimated band. That is what the presum filter does to real data.

**Cost.** Same order as the main-scene synthesis per point and pulse, but with far fewer points: about 1.8 M for a 120 × 84 km footprint at 20 m near and 100 m far cells.
