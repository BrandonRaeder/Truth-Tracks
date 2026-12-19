---
name: sar-dataset
description: Generate SAR (radar) training data with the rfecho simulator - open-ocean ship clips with mesh-consistent returns and labels, paired optical+SAR ocean clips, or land SAR compared with a real Umbra collect. Use when asked for radar/SAR/VideoSAR data, ship datasets, or radar simulation runs.
---

# SAR dataset

You need the radar interpreter (`.venv-radar` or `TT_RADAR_PYTHON`) with cupy / cufinufft / mitsuba on a CUDA 12 GPU.
Run `truthtracks doctor` to check: the `py:cupy`, `py:finufft`, `py:mitsuba` and `gpu` rows must be ok.

## Open-ocean ships (`tools/ocean_mesh/mesh_gen.py`)
```
truthtracks sar ocean --out <dir> --split <name> --start 0 --count <N> [--stages plan,ocean,sar]
```
* `plan`: scenario, ship motion and placement (CPU). `ocean`: the Unreal GPU ocean surface for each sea (needs the
  compiled project). `sar`: echo synthesis, image formation and labels (GPU, about 2 minutes per clip on a
  high-end card; one job per GPU is fastest).
* Each clip holds two receive channels, per-frame images, labels as mask and outline from the posed mesh, and
  metadata. The noise floor is drawn per sea from -17 to -14 dB. A real Umbra-07 image measures about -12.8 dB (see
  the docstring).
* Splits share no seas between train, val and test. Keep it that way when you add splits.

## Paired optical + SAR (`tools/ocean_mesh/mesh_unreal.py`)
```
truthtracks sar ocean-rendered --out <dir> --ids 0,1 [--split unreal_pilot]
```
This renders the planned ships in Unreal (optical frames and ortho labels), then runs the radar stage on the same poses.

## Land site vs a real collect (`radar/scripts/run_site.py`)
```
truthtracks sar site --name <site> --cphd <Umbra CPHD key / URL / file> --work <dir> [--center LAT,LON]
```
Simulations used for comparison with real data must come from Unreal-built scenes made with the default generator
settings. Don't swap in raw lidar, and don't tune per site.

## Rules
* Optical frames are ground truth and comparison only. Tracker inputs are SAR.
* Report which checks ran (label IoU against Unreal, leak tests, brightness against the RCS curve) and which were
  deferred.
* Library entry points: `rfecho.cphd_io`, `rfecho.synth`, `rfecho.materials`, `rfecho.videosar`
  (`docs/design/INTERFACES.md`).
