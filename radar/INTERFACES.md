# rfecho module interfaces (prototype)

Python package at radar/rfecho. Pure numpy/scipy/finufft on CPU; optional cupy/cufinufft on GPU.
Coordinates: ECEF float64 metres for all geometry passed between modules. Scene-local ENU only inside scene.py.

## cphd_io.py
- `Collect` dataclass: xml (str, the CPHD XML), sgn (int), num_vectors, num_samples, fxc, fxbw, srp (3,) ECEF,
  pvp: dict[str, np.ndarray] with at least TxTime (N,), TxPos (N,3), RcvTime (N,), RcvPos (N,3), SRPPos (N,3),
  SC0 (N,), SCSS (N,), FX1, FX2, TOA1, TOA2 (N,), plus every other PVP field present.
  geometry helpers: graze_deg, azimuth_deg, iarp_llh, uIAX, uIAY.
- `load_collect(path)` reads header+XML+PVP from a CPHD file (works on a truncated file that has only header/XML/support/PVP).
- `decimate(collect, pulse_step=1, sample_step=1, pulse_slice=None, sample_slice=None) -> Collect`
- `write_cphd(path, collect, signal)` writes a valid CPHD 1.1 (CF8) readable by sarpy and FastSAR.
- `delta_toa(collect, pts_ecef, pulse_idx)` = (|TxPos-x| + |RcvPos-x| - |TxPos-SRP| - |RcvPos-SRP|)/c   [s], float64.
  FX-domain model: signal[p, n] = sum_k a_k * exp(SGN * 1j * 2*pi * f[p,n] * delta_toa[p,k]),  f[p,n] = SC0[p] + n*SCSS[p].
  (Validated with FastSAR, scripts/validate_points.py.) Troposphere: write_cphd(..., tropo='zero') (default) writes
  TDTropoSRP=0 for purely geometric synthesis; delta_toa(..., tropo=True) + write_cphd(..., tropo='keep') mimics real
  data (FastSAR removes TDTropoSRP, ~10.9 ns = 1.6 m slant for this collect). Extra helpers: enu_to_ecef, llh_to_ecef,
  ecef_to_llh, Collect.freqs(pulse_idx).

## synth.py (owner: main)
- `synth_fx(collect, pts_ecef, amps, eps=1e-9, device="cpu"|"gpu", pulse_batch=...) -> (N, Ns) complex64`

## materials.py
- `MATERIALS`: dict name -> MaterialSpec(sigma0 model params X-band VV/HH/HV, eps_r, rms_height_m, corr_len_m,
  specular params, texture shape (K-dist nu), coherence_time_s, hard_target flag, colour response).
- `sigma0(material_ids, local_incidence_rad, rgb=None, seed_field=None, band="X", pol="VV") -> linear sigma0 array`
  deterministic per-cell randomisation (hash of cell index + material) and optional modulation by optical colour within class.

## interference.py (EMI / jamming) + emitter_antenna.py
- `Emitter` dataclass (kind noise|tone|pulsed|impulsive|repeater, position lat/lon/h or offset_enu from SRP, vel_enu,
  power_w, antenna dict for `emitter_antenna.EmitterAntenna` kind omni|tracking|fixed|scan, band, PRF, ...).
  `PRESETS`, `emitters_from_config(list|json)`, `parse_jam_arg("barrage_tracking@80,-40m;power_w=1")`.
- `apply(sig, col, emitters, noise_var, tsys_k=650, seed=0) -> labels` adds interference in place in the FX domain.
  Scaled physically: one-way link with radar Rx gain toward the emitter (rfecho.antenna if present, else CPHD GainPoly
  fit), emitter gain toward the satellite, Earth blockage; ratio to thermal N0 = k*Tsys; noise_var is the per-sample
  thermal variance (NESZ * A_res * N * Ns). Labels: per emitter JNR per bin (max / per pulse), pulses hit, Rx gain re
  peak, I/N energy, false-target list for repeaters.
- CLI: `interference.add_cli_args(ap)` / `from_cli(a, sig, col, noise_var, out_json)`; wired into scripts/run_sim.py
  (writes <out>_jam.json) and scripts/run_videosar.py (writes work/jam.json). Use quotes: --jam "preset@E,Nm;k=v".
- Caveat: pulsed/impulsive hit statistics are drawn at the simulated (decimated) pulse times.
