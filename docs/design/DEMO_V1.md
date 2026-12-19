# TruthTracks v1.0 demo videos (preparation, 2026-10-19)

Separate videos per POV. Eye-level: four synchronised panels, raw video | tracks (IDs, trails, class colours, speed /
heading from the track products) | colourised depth with scale bar | ground-truth 2D (optionally 3D) boxes with class
labels. Drone and satellite: top row only (raw + tracks; `demo_compose_v1.py --panels auto`).

```
.venv/Scripts/python.exe tools/run_demo_v1.py --demo <name> --quality draft|final      # spec: data/demo_v1/demos_v1.json
```

`tools/run_demo_v1.py` (one demo spec -> MP4):
1. camera path v2: any `tools/dataset_rigs_v1.py` rig with an optional fixed point of interest and parameter overrides, or
   `static_look` (fixed camera at position / AGL looking at a target; CCTV / tripod);
2. optional airport operations fleet (`tools/prepare_airport_ops_v1.py`, below) bound with `--fleet`;
3. labelled render through `tools/run_dataset_export.py` under `tools/ue_lock.py --label demo` (crowd, lane traffic, wildlife
   `-TTWildlife=` appended to the emitted command until the export wrapper exposes it);
4. `tools/labels_v1.py`, `tools/track_export_v1.py --pov ...` (STANAG 4676 / MISB / MOT / COCO products), for the satellite
   POV `tools/satellite_video_v1.py post` (the one SkySat implementation: PAN frames `images/pan` + 11-bit `images/pan_raw`,
   satellite track products restricted to ground vehicles + aircraft; rigs `satellite_video_v1` and `skysat_video`);
5. `tools/demo_compose_v1.py` -> `reports/screenshots/progress/demo_<quality>_<demo>.mp4` (H.264 CRF 16) + single-panel
   variants (source resolution) + `.png` still + `_products.png` end card + `.json` sidecar.

## Layout, display and packaging (v1.0 polish, 2026-10-19)

* **Layouts** (`--layout auto`): 4 panels -> 2x2 grid + sidebar, 1920x1080. 2 panels fill the frame: sources >= 2:1
  (SkySat 2560x1080) are **stacked** one above the other with a compact right sidebar (2560x2008 for the KSAN clip,
  panels 2174 px wide = 85 % of native); narrower sources (16:9 drone) sit **side by side** with an info strip below
  (2560x~1100, panels 1267 px wide). Without `--size` the 2-panel canvas is 2560 wide and as tall as its content.
* **Track products on screen**: sidebar / strip section TRACK PRODUCTS (STANAG 4676, STANAG 4609 MPEG-TS, MISB ST 0601 /
  0903 KLV, CoT, GeoJSON / CSV, MOT / KITTI / COCO with this clip's counts from `tracks_v1/index.json`) and a closing
  card (`--end-card 4` s) with format, content counts, files and sizes, also saved as `<out>_products.png`.
* **Tracks panel declutter**: aircraft / vessels always tagged (ID only when space is short); moving tracks next, fastest
  first; small stationary targets (parking rows) one tag per ~70 px neighbourhood; displaced tags get leader lines;
  hairline trails and faint reticles for small / parked targets; no "0 km/h" on stationary tags.
* **SkySat display stretch** (`tools/satellite_video_v1.py`, step 5): the noon KSAN pan was washed out (0.3-99.7 % of
  the middle frame + gamma 2.2: median at 84 % grey). Now one clip-constant curve: 2-98 % over 12 frames spread across
  the clip, auto gamma putting the clip median at 50 % grey (0.58 for KSAN), 40 % blend with the clip CDF. Display video
  only: `images/pan_raw` (11-bit DN) is untouched (hash-checked). `satellite_video_v1.py display --run <run>` re-derives
  `images/pan` for an existing run, remuxes the STANAG 4609 TS (it carries the display video; KLV unchanged) and
  refreshes `tracks_v1/index.json` sizes / hashes / validation.
* **Packaging**: `tools/package_demo_v1.py [--dest $TT_WORK_ROOT/Demo/v1.0]` -> one folder per demo (main MP4,
  `panels/` single-panel MP4s + stills, end-card PNG, `tracks_v1/` copy incl. `klv/stanag4609.ts`, `metadata/`, a raw
  11-bit PAN sample for the satellite) + README per demo + top-level README / index.json. Demos whose final composite
  does not exist yet get a placeholder; re-run to fill them.

Demo specs are data (scene, POV, camera point, conditions, layers); no generator contains a location.

| demo | scene | POV | content |
|---|---|---|---|
| `airport_eye` | `newloc_sandiego_ksan_classes_v3_lanes_v1` (San Diego Intl, prepared with the standard location chain) | 6 m traffic camera on the landside road looking across the airfield | lane traffic + crowd, landing / departure / taxi / pushback / parked aircraft, helicopters |
| `airport_skysat` | `newloc_sandiego_ksan_r795_classes_v3_lanes_v1` (same airport, 795 m core: the SkySat frame needs a ~2 km core, below) | SkySat-class video stare (`satellite_video_v1` rig) | ground vehicles + aircraft only |
| `urban_drone` | `ecology_denver_classes_v3_lanes_v1` | drone orbit (tele) around a signalised junction | lane traffic, 3000-agent crowd, pigeons / cats (wildlife_v1) |
| `rural_drone` | `demo_konza_classes_v3` | drone orbit over pasture | cattle / sheep / horses / deer (wildlife_v1) |

(`airport_skysat` uses the `satellite_video_v1` rig of `tools/satellite_video_v1.py`; the dataset rig `skysat_video` builds
the same plan through `build_plan`.)

## SkySat footprint vs scene core (2026-10-19)

**Symptom.** In the first `airport_skysat` final the left ~18 % of the frame showed the blurry 10 m surroundings imagery
and coarse context terrain: the clip's per-frame core coverage (fraction of image pixels whose ground point lies on the
native 1 m terrain / 0.6 m imagery core) was 0.79 (min) / 0.80 (mean), no frame fully inside.

**Cause.** The SkySat frame is fixed (2560 x 1080 px x ~0.7 m GSD = ~1.8 x 0.8 km, plus image rotation over the stare and
the keystone of the 55 mm proxy: ~1.94 x 1.16 km bounding box over the clip) and the 600 m-radius location core is
1.50 x 1.50 km. No target / heading / off-nadir choice fits it (best: 0.82).

**Fix (generic).**
* `satellite_video_v1.build_plan(core_fit='auto')` (default; `plan --core-fit auto|report|off --core-margin 20`):
  projects a 33 x 15 pixel grid of every frame through the proxy camera onto the target plane and measures the fraction
  inside the core (`surroundings.core_bounds_m`, else terrain/imagery bounds) shrunk by the margin; moves the target the
  least distance that puts the clip footprint inside; if the requested geometry cannot fit, tries look azimuths (30 deg
  steps), the other pass direction, then smaller off-nadir angles (smaller GSD, less keystone) and keeps the first clean
  geometry, else the best worst-frame coverage (with a warning). `plan_doc.core_coverage` records requested / chosen
  geometry and coverage; `post` re-measures every rendered frame (margin 0) into `satellite_video.json core_coverage`;
  the demo runner copies it to `camera.json`.
* Larger core where the frame needs it: `tools/prepare_location.py` radius cap 600 -> 795 m (`MAX_RADIUS_M`: the 1 m core
  DEM / surface mask must stay <= 2017 samples / 4 M cells; `prepare_scene.py --osm-api` and the `generate_shrubs.py`
  budget follow). New scene version `newloc_sandiego_ksan_r795` (same origin / UTC, 1994 x 1985 m core) + full V3 chain
  (`reports/newloc_sandiego_ksan_r795_v3_chain.json`) + `prepare_lanes_v1.py --seed 7 --hour 12 --density-scale 1.3`.
  `airport_ops` is prepared per clip as before.
* Result on the r795 scene (spec target [100, 50], off-nadir 15, look 100, descending): no 15 / 10 deg geometry fits;
  chosen off-nadir 5 deg, look azimuth 160, descending, target [10.9, 50] (89 m shift): worst-frame core coverage 1.00
  with the 20 m margin (footprint bbox 1942 x 1157 m in a 1994 x 1985 m core). A final render of this plan
  (`Saved/Runs/20261020T004533_78DEAB66`, 600 RGB frames) shows only native core; labels / PAN / compose were stopped
  (demos deferred to the release pass), so `$TT_WORK_ROOT/Demo/v1.0/airport_skysat` still holds the earlier clip.


## Aerial / satellite shadows (2026-10-19, `Source/TruthTracks/TruthAerialShadows.cpp`)

**Symptom.** From the SkySat proxy camera (~2.7-3.4 km) tall-building shadows rendered as striped / dotted lattices
(Denver test clip, `demo_draft_skysat_test.png`); on the noon KSAN frame the effect is small because the shadows are short.

**Cause.** Not VSM resolution, proxies, bias or SMRT: UE 5.8 VSM applies the CSM "far shadow" rule
(`r.Shadow.Virtual.UseFarShadowCulling=1`, `ShadowSetup.cpp TestPrimitiveFarCascadeConditions`): a non-Nanite primitive
whose view depth exceeds the sun's dynamic shadow distance (200 m) is dropped from the clipmap unless it has
`bCastFarShadow`. Seen from km away every receiver is "far", so the procedural building walls / shadow proxies and room
shells stop casting and only the window-frame kit meshes around the facade openings remain: the lattice. A/B renders of the
Denver proxy view (1 s, 3840x1620, same seed) under `ue_lock`: `-TTNoShadowProxies` unchanged, VSM
`ResolutionLodBiasDirectional -2` unchanged, `SMRT.RayCountDirectional 0` unchanged (hard-edged lattice),
`UseFarShadowCulling 0` solid shadows, no VSM queue overflow in the log.

**Fix (generic, camera-height aware).** `TruthAerialShadows.cpp` traces the ground below the view camera every 1 m of
camera motion; above `-TTAerialShadowAglM` (default 60 m; 0 = off) it sets `r.Shadow.Virtual.UseFarShadowCulling 0` by
code priority (explicit console / `-ExecCmds` overrides win), with 20 % hysteresis, and logs
`TRUTHTRACKS_AERIAL_SHADOWS camera_agl_m=... far_shadow_culling=...`. Eye-level views keep the engine rule, which bounds the
far non-Nanite marking load that motivated `Clipmap.FirstCoarseLevel=16`. Validation: Denver proxy view (AGL 3316 m)
`reports/screenshots/progress/satshadow_denver_compare.png` (before / after); `airport_skysat` draft
(`--label satshadow`, AGL 2668 m, 0 overflow warnings, track validation passed) `demo_satshadow_airport_skysat*.{mp4,png}`;
ground regression `airport_eye` camera (9 m AGL, rule untouched) `satshadow_ground_eye_after.png` vs policy off
`satshadow_ground_eye_policy_off.png`: mean |diff| 0.013 / 255, 0.017 % of pixels > 8 (moving traffic only).

## Airport operations v1 (`tools/prepare_airport_ops_v1.py`, `data/airport_ops/airport_ops_v1.json`)

Mixed aircraft traffic on the scene's own OpenStreetMap aerodrome. Runways (designators matched to the centreline
bearing), taxiways / taxilanes (Dijkstra graph, runway edges penalised), parking positions (entry / stop ends), holding
positions, helipads and aprons are extracted from OSM API map tiles around the origin (cached; the subset with element
ids is kept as `<clip>/aeroway_v1.json`, ODbL). Operations: landing (3 deg final, cubic flare, touchdown 300-450 m past the
threshold, rollout at the category deceleration, exit and taxi-in to a stand), departure (line-up, takeoff roll, rotation,
lift-off, climb), taxi (stand <-> holding point / exit, curvature-limited speed profile, filleted turns), pushback,
parked, helicopter lift-off / time-reversed arrival from helipads (else aprons), light-aircraft / helicopter overflights.
Each actor's timeline is shifted so its event (touchdown, lift-off, closest approach to the focus point) falls in the clip;
actors that would overlap others (footprint discs + 6 m, 4 Hz) are resampled. Category priors (taxi speed, Vapp, Vr,
decelerations, pitch) cite generic sources in the JSON; model pools: airliner (A320, 777, 747-8), regional (Dash 8-400),
business (Learjet 75, Falcon 50), general aviation (DA20, G115, Saratoga, TBM 930, Caravan, DR400), helicopter (R44 x2,
R22, Griffon, Alouette) - all existing reviewed CC0/CC-BY fleet catalog entries (`data/assets/vehicles/fleet_catalog.json`).

Fleet clip: schema 4 (`aircraft_fleet`: one visual model per aircraft actor; native `FleetAircraftSelection` in
`TruthFleet.cpp`), otherwise identical to `prepare_fleet.py` clips (TTF1 120 Hz binary, flight-profile binding, catalog
hash). Labels: native fleet class `aircraft` (instance attribute `model=`), tracks in `tracks.csv` / `fleet_poses.csv`;
the manifest records `airport_operation` and `aircraft_category` per actor.

Limitations: scripted kinematics (no aerodynamics, wind, ATC); meshes carry no landing gear, so the lowest mesh point sits
at a category gear clearance above the rendered terrain; outside the scene core ground height is the clamped core edge;
rotors spin at catalog rpm (no start-up); no aircraft lights / jet blast.
