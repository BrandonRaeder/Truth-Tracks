# Truth Tracks ocean dataset v2

Optical (1 m aperture pan video) + X-band SAR, 10 s passes of one LEO satellite over synthetic open ocean, with
ground truth in three optical geometries. Generator: `tools/ocean_dataset_v2.py` (extends the v1 tools, which are
unchanged). Output: `$TT_WORK_ROOT/Dataset/ocean_v2/{train,val,test}` plus `_pilot`.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Scene | SAR 600 x 600 m; optical 454-4346 m, ships within ~260 m | SAR image and frame stacks 1000 x 1000 m; optical footprint >= 1 km across (frame sized per clip, <= 4096 px); ships placed within ~485 m |
| Optics | Unreal default vignette (-48 % corners), 8-bit sRGB PNG, divided by a measured radial gain -> visible rings / banding | `-TTRawOptics`: vignette, grain, bloom, chromatic aberration, lens flare, eye adaptation and tone curve off; linear half-float EXR; no flat field. QA check `optical_no_rings` |
| Ground truth views | satellite view only | + nadir orthographic render (bird's eye, 0.25 m, same replay) + satellite view orthorectified onto the sea surface (0.5 m) |
| Ship speeds | <= ~5 m/s (v1 route model) / Froude-capped service range | per-type realistic ranges (`data/dataset/ocean_ship_speeds_v2.json`), 0.5-20 m/s, balanced over the four mBP speed bins |
| Ship motion | straight, constant speed | ~50 % straight; arcs, S-turns, speed changes (`tools/ship_manoeuvres_v2.py`); planing craft above their displacement limit use `kinematic_planing_v1` |
| mBP hypotheses | 5 / 8 / 12.5 / 20 m/s | centres of 4 equal bins over the sampler range: 2.5 / 7.5 / 12.5 / 17.5 m/s (from the config; in `scenario.json` `ships.mbp_speeds_mps`) |
| Change detection | frame - temporal median | + previous / next / symmetric (three-frame) at two strides, SAR coherent change |
| Splits | one set | train / val / test, disjoint seeds (1001 / 2002 / 3003), interleaved by byte deficit |
| Seeds | SAR clutter / noise streams shared by all clips of a seed; ship scatterers via Python `hash()` | per-clip streams (`[seed, sha256(clip), stream]`) |

## Layout of a clip (`<split>/clips/cNNNNNN/`)

```
scenario.json            sampled scene, geometry, sensors, ships (speeds, bins, manoeuvres, motion models), versions
ships.json               per ship: model, size, speed, motion_model, manoeuvre (+ tracking / planing metadata), yaw rate, poses 30 Hz
labels/labels.json       per ship per satellite frame: pose, velocity, boxes, visibility; SAR labels
labels/ortho_labels.json per ship per frame: plan-view footprint in ENU, ortho px and orthorect px (+ boxes)
labels/tracks.csv        ground-truth tracks; ue_run/labels/... label pass outputs (semantic / instance maps every 20th frame,
                         shapes/<frame>.json polygons + RLE masks + hull / footprint + SAR layover / shadow)
optical/raw/*.png        satellite pan, 16-bit PNG (12-bit DN + dark 64), one per frame (10 fps)
optical/ortho/*.png      nadir ortho ground truth, 16-bit, same DN scale, noise-free, 4096 px = 1024 m (0.25 m)
optical/orthorect/*.png  satellite pan orthorectified on the still-water plane, 2048 px = 1024 m (0.5 m)
optical/*_meta.json      sensor model, GSD, MTF, radiometry, grids, versions;  optical.mp4 / ortho.mp4 / orthorect.mp4 previews
sar/image.npy            focused 1 km image, complex64 [rows, cols] (~sigma0 amplitude; pixel 0.12-0.25 m by bandwidth)
sar/rd.npy               range-Doppler maps, float16 dB [block (0.1 s), doppler 128, range 256]
sar/collect_header.cphd, pvp.npz, sar_meta.json, sar_labels.json   (collect.cphd raw phase history for ~2 % of clips)
sar/frames/              static.npy + 16 mbp_*.npy (float16 dB [19 frames, 1333, 1333], 0.75 m, 1 s CPI / 0.5 s step),
                         change_median.npy, background_db.npy, change_{prev,next,sym}_s{1,2}.npy, change_coh_l{1,2}.npy,
                         change_coherent_change_l{1,2}.npy (float16), static_complex.npy (complex64), frames.json
qa.json                  checks (ships in both sensors, SAR contrast, optical / SAR same track, ortho frames, no rings, 1 km footprint)
```

## Storage format (ML loading)

Every stored SAR training array is an **uncompressed, C-contiguous `.npy`**, so `np.load(path, mmap_mode='r')` maps it
with no decoding and a DataLoader can slice single frames. Frame products have one fixed shape and dtype for every
clip of every split: `[19, 1333, 1333]` float16 (complex64 for `static_complex.npy`). The focused `image.npy` varies
with bandwidth (2402^2 to 8487^2 px for 1 km). Optical frames are 16-bit PNG (lossless, decoded per frame). The frame
size varies per clip with the grazing angle; the ortho / orthorect grids are fixed at 4096^2 / 2048^2.

v1, for reference: SAR frame products were `np.savez_compressed` `.npz` (float16 dB under key `frames_db`, zip-deflated:
every read decompresses the whole channel), `rd.npz` uint8, `image.npy` complex64; optical raw 16-bit PNG.

## Change channels

`tools/change_products_v2.py` defines them once for both sensors. For a stack `x[t]` (SAR: dB; optical: DN):

* `prev_s<k>[t] = x[t] - x[t-k]`, `next_s<k>[t] = x[t] - x[t+k]` (NaN where the neighbour does not exist)
* `sym_s<k>[t]` = `sign * min(|prev|, |next|)` where prev and next have the same sign, else 0. This is three-frame
  differencing: the ghost a two-frame difference leaves at the previous position cancels.
* `median[t] = x[t] - median_t(x)` (the v1 product; slow / stopped ships fold into the median)
* SAR only: `coh_l<k>` = 5 x 5 coherence of complex frames t and t+k, `coherent_change_l<k> = 1 - coh_l<k>`

SAR strides: 1 = 0.5 s (CPIs overlap 50 %, partly correlated speckle) and 2 = 1 s (independent CPIs). Stored as
`sar/frames/change_<channel>.npy`.

Optical strides: 1 = 0.1 s and 5 = 0.5 s. **Computed on load** from the lossless 16-bit frames, which is exact. Storing
them would add 1.2-3.4 GB per channel per clip. Use the loader:

```python
import sys; sys.path.insert(0, 'tools')
from ocean_v2_loader import Clip
c = Clip('$TT_WORK_ROOT/Dataset/ocean_v2/train/clips/c000000')
c.optical_change(12, 'sym', 5)                 # also 'prev', 'next', 'median'; geometry='orthorect' for the ground grid
c.sar_change('sym', 2); c.sar_change('coherent_change', 2); c.sar_static(complex_=True)
```

`python tools/ocean_v2_loader.py <clip> --materialize [--kinds sym,median --strides 1,5 --geometries raw,orthorect]`
writes the optical channels as float16 memory-mappable `.npy` under `optical/change/`; the loader reads that cache when
it exists. `python tools/ocean_v2_loader.py <clip>` checks the loader against `neighbour_change` run on the full stack (the SAR
code path).

## Ship motion

* Displacement hulls: Clarke83 planar manoeuvring (rudder +-30 deg at 5 deg/s, thrust limits) with incident-pressure
  heave / roll / pitch on the hull panels (as v1). It follows commanded heading / speed profiles, and `ships.json`
  `manoeuvre_tracking` records the heading error. Speeds are capped at Froude 0.45.
* `kinematic_planing_v1` (RHIB, runabout, patrol boat, motor yachts, fast attack craft above their displacement cap):
  the ideal path, with a prescribed attitude. Trim follows the length Froude number (hump near Fr 0.8, ~2.5 deg fully
  planing), dynamic rise, inward bank of 0.6 x the coordinated-turn angle, acceleration trim, and a heave / pitch
  response to the dominant sea at the encounter frequency (capped at 1 Hz). It is not hydrodynamic: no planing lift,
  porpoising, spray or slam loads.
* Turn entry ramps the yaw rate over 1.5 s. Turn rates: displacement r L / V <= 0.4 (<= 3 deg/s); planing lateral
  acceleration <= 0.5 g (<= 12 deg/s).
* Wakes are Unreal's steady Kelvin pattern for the current heading and speed. They have no turn history, so a turning
  ship's wake is approximate.

## Geometry conventions

* Scene ENU (m), origin at the scene centre; SAR image and frame grids are north-up, row 0 = north.
* Ortho / orthorect pixel (c, r) centre: `east = center_e + (c - (px-1)/2) gsd`, `north = center_n - (r - (px-1)/2) gsd`.
* In the orthorectified view, objects above the water lean away from the satellite (relief displacement height x
  cot(elevation)). The ortho render has none.

## Versions

Every clip's `scenario.json` has a `versions` block: dataset, optical_pipeline_version, optical render, ortho, orthorect,
SAR, SAR frames, change, fleet, labels, tracks, plus the sha256 of each generator script. Split manifests repeat them.
