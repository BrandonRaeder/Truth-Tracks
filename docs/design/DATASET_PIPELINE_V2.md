# Dataset pipeline v2 (track products first, multi-clip sessions, content-aware framing)

Builds on [DATASET_PIPELINE_V1](DATASET_PIPELINE_V1.md) (rigs, camera path v2, labels v1.1, sensor effects, resumable runner).
v1 tools stay unchanged and reproduce v1 plans; v2 adds new tools next to them. Outputs live outside the repository
(default `$TT_WORK_ROOT\Dataset\v2`).

```
.venv/Scripts/python.exe tools/plan_dataset_v2.py --clips 48 --max-sites 6 --name pilot_v2          # CPU, ~25 min
.venv/Scripts/python.exe tools/run_dataset_v2.py --plan $TT_WORK_ROOT/Dataset/v2/plans/pilot_v2.json [--session-clips 8]
.venv/Scripts/python.exe tools/dataset_contact_sheet_v2.py --plan $TT_WORK_ROOT/Dataset/v2/plans/pilot_v2.json --label v2_pilot
```

## 1. Products: tracks first

The primary output of every clip is its tracks. `meta.json` starts with `products.tracks`, `clips.jsonl` records start with
`tracks`, and `index.json` (schema `truthtracks_dataset_index_v2`) starts with `track_products`:

* native ground-truth tracks of the run: `tracks.csv` (vehicles: 30 Hz ENU position, velocity, class, observed position),
  `crowd_tracks.csv` (pedestrians and cyclists: 30 Hz ENU position, velocity, heading, state, attributes), vehicle pose files,
  `labels/vehicle_states.csv` (lamps / brake / indicators per frame), `labels/boxes` (2D modal / amodal + 3D ENU boxes with track ids);
* **standard track products** ([TRACK_OUTPUTS_V1](TRACK_OUTPUTS_V1.md)): `run_dataset_v1.track_products` (used by the v1
  and v2 runners) calls `track_export_v1.export_run(clip/run, seed=clip seed, gt_scope='seen')` as a CPU post-process after
  labels_v1 / QA: STANAG 4676 (ground truth + simulated sensor), MISB ST 0601/0903 KLV + STANAG 4609 MPEG-TS, CoT,
  GeoJSON / CSV, MOT, KITTI, COCO-video in `run/tracks_v1/`. The POV and class filter come from the clip's rig via
  `meta.json` (`data/tracks/track_profiles_v1.json`: ground / drone / aerial / satellite; the satellite POV exports vehicles
  and aircraft only). `meta.tracks` (first key) holds POV, counts, the product list (path / bytes / sha256) and the
  round-trip validation verdict, which is part of the clip QA (`qa.tracks`). The index lists `track_products` first
  (products, POV, validation counts).
* additional exporters: `data/dataset/track_exports_v2.json` (hook, empty by default) - the v2 runner calls each listed exporter
  once per clip with `{python} {module} {run} {out} {clip_dir} {meta} {scene} {clip}` placeholders; outputs go to
  `clips/<clip>/tracks/<exporter>/`, status `ok` / `failed` / `unavailable` per clip and in the index.
  Re-run track exports for finished clips with `run_dataset_v2.py --plan P --post-only --repost`.
* The SkySat video rig (`skysat_video`, `tools/satellite_video_v1.py`, camera model `skysat_video_pan`) is in the rig catalogue
  (`data/dataset/rigs_v1.json`) as `explicit_only`: plan_dataset_v1 / v2 include it only when named in `--rigs`.
* labels (semantic, instance, depth, normals, flow, masks), RGB and sensor-effect RGB stay as additional products.

`dataset_contact_sheet_v2.py` adds `dataset_<label>_tracks.png`: the ground-truth tracks of every clip projected into its middle frame
(1.5 s trails; vehicles orange, humans cyan; targets hidden by the scene in the label depth are not drawn).

## 2. Multi-clip Unreal sessions (`tools/run_dataset_v2.py`, `Source/TruthTracks/TruthDatasetSession.cpp`)

* `run_dataset_export.py --emit-command` resolves a clip completely (weather v1/v2 conditions and masks, sky preset, exposure
  prior, crowd, camera path) and writes the exact Unreal argument list without rendering. The runner groups the pending clips of
  one scene (up to `--session-clips`, default 8) whose process-level arguments are identical (scene, resolution, frame rate,
  samples, labels, renderer options) and writes a session file (`truthtracks_dataset_session_v1`: clip ids + complete argument lists).
* One process starts with clip 0 and `-TTDatasetSession=<file>`. After each saved clip the runtime replaces the global command
  line with the next clip's argument list and re-applies every per-clip input exactly as `BeginPlay` / `StartRun` read it in a
  fresh process: members a fresh process would leave at their defaults are reset to the class defaults first (camera ISO /
  shutter / aperture / focal / focus, UTC, sky glow, street lights, fog, cloud preset + overrides, storm / rain, run count / seed /
  duration); the weather is rebuilt from the clip's `-TTWx*` inputs (vegetation buried by the previous snowpack is restored,
  camera white balance reset); `ApplyEnvironment` re-applies sun / moon / fog / clouds / storm / night sky / street lights; the
  label registry is reset so every clip renders its own label pass; crowd, lane traffic, camera path and labels are already
  per-run. Scene and image format must match (checked at runtime too). Fleet / connected-traffic clips stay single-clip.
* `-TTFastRecord`: the fixed 30 Hz recording (pure function of the step index) steps up to 0.5 s of simulation per engine tick
  instead of real time.
* A failed clip ends its session (exit 3); clips not reached return to `pending` without counting an attempt; a crowd crash or
  rejection makes the clip fall back to no crowd; the retry policy is v1's. Every clip is then validated exactly like a
  single-clip export (`run_dataset_export.py --validate-run <run> --validate-log <slice>`: scene start-up log + the clip's segment).
* Provenance: each run manifest has `dataset_session` (schema, session id, session-file sha256, clip index, `fresh_process`,
  `fast_record`, the clip's command-line sha256); `meta.json` has `session` (id, index, clips, wall); the session records are in
  `<root>/state/sessions/<id>.json` with the per-clip log slices.
* Replay contract, verified (`tools/check_dataset_session_v2.py`, `reports/dataset/session_replay_check_v2.json`): the same clip
  rendered fresh (v1 pilot, real-time recording) and as the second clip of a v2 session with fast recording has byte-identical
  `tracks.csv`, `motion_replay.bin`, `crowd_tracks.csv`, `image_samples.csv` (camera at every shutter sample) and
  `labels/label_samples.csv`; RGB PSNR 52.7-52.8 dB; semantic maps 99.998-100 % identical. (`pieces_*.csv` index components
  by per-process registry order and are compared by content only.)

## 3. Content-aware framing (`tools/dataset_rigs_v2.py`, `tools/plan_dataset_v2.py`)

* Interest map per scene (4 m cells, the scene's own data): buildings, landmarks (> 12 m and > 1.8 x local median height),
  rendered roads, lane-traffic trip paths weighted by time in scene, crowd walk-graph nodes + destinations, water edges, crown
  presence and crown edges, terrain relief; each smoothed (~36 m), normalised by its 95th percentile over the detailed core,
  weighted, plus a diversity term; x0.2 outside the detailed core.
* Drone / aerial points of interest ~ interest^2. Every rig generates up to 5 collision-free candidates; each is scored by
  what it frames (20 x 11 rays at start / middle / end marched through terrain + asphalt, building prisms, crowns and water to
  the first hit: mean interest at the hits x sky penalty x outside-core penalty, so dashcams heading out of the core and views
  of bare ground lose); the best candidate above the scene-relative threshold (0.8 x 40th percentile of the core interest;
  aerial footprints 0.6 x the core mean) is kept. Plans record `view`, `view_threshold`, `view_candidates`, `lighting`.
* Lighting-aware time of day: blue hour / night only when the framed view is lit (>= 4 street-light fixtures for ground rigs, >= 25 for drone / aerial views, of the scene
  street lighting + weather v2 supplement, or building density >= 0.35, within 150 m of the view centroid); polar day / night
  re-picks the month and then the time class; a resolved dark_twilight / night light class on an unlit view becomes golden /
  day. `--allow-dark` requests dark scenarios explicitly.
* `--max-sites N`: N sites chosen greedily for continent / biome / subregion diversity among the sites whose richest variant
  supports most rigs - several clips per scene, so the sessions amortise start-up.

## 4. QA policy v2 (`tools/dataset_qa_v2.py`) and fixes from the pilot_v1 review

| pilot_v1 failure | verdict | change |
|---|---|---|
| Nairobi van: GPU velocity vs box motion 2.9 px | **real bug** in `labels_v1` flow: moving instances used the rigid motion of their union box (body + steered / spinning wheels), instances entering the view got camera-only flow | per-piece rigid flow (each pixel follows its own piece: body, wheel, bike part), previous-frame pieces for entering instances; GPU velocity vs label flow now 0.005 px (cars 0.004) |
| close crowd people: VAT limb velocity vs rigid box 4.4 px | rigid boxes cannot represent limbs | flow of deforming bodies (person / rider) = renderer per-vertex velocity; root motion still checked against the crowd tracks; label_qa keeps union-box flow only as a diagnostic |
| close crowd people: normals front-facing 0.87 | **real bug** in the crowd VAT normals (not a threshold): 50-80 % of close person pixels face away and their mean normal does not follow the view direction (normal VAT frame does not match the position VAT / instance frame) | reported to the crowd pipeline; QA v2 checks front-facing on all other classes (> 0.99 in these clips) and records `crowd_vat_normals_back_facing` as a finding |
| Yellowknife dashcam front-facing 0.948 | same crowd-normal bug (back-facing pixels are people) | as above |
| Sossusvlei: 17 shrub pixels without instance | ratio of a tiny count | per frame <= 1 % of thing pixels OR <= 1e-4 of the image |
| night drone clips black (rural Nizwa, polar-night Longyearbyen) | content / planning | lighting-aware time of day (section 3) |
| Teide night snowfall 0.9 % unlabeled | real label gap (weather v2 street-lamp supplement / precipitation) | kept failing; labels pipeline |

## 5. Crowd runtime fixes

* `ATruthSimulation::LoadCrowd` array-index assertion (Siena, Nizwa, Ninh Binh, Denver, Nairobi lanes): the v1/v2 per-pose
  custom-data loop hung off the v4 bicycle block as its `else`, so a v4 crowd with no cyclists in the run indexed the
  `NumApps` VAT components as `NumApps x PosesPerApp`. Now `else if(!bV3)`.
* `TRUTHTRACKS_CROWD_INVALID` (Nizwa, Nairobi traffic_v3, Osaka, Namche): the binding check compares the crowd file's
  `scene.sha256` with the SHA-256 of the scene file the runtime loaded; the scenes had been regenerated by other pipelines
  after the crowd was prepared (the runtime check was right; at plan time they matched). Fixes: the 9 stale base-scene crowd
  files were regenerated (`prepare_crowd_v1.py`, now v4 layers); the v2 runner re-checks every crowd binding right before
  rendering and renders the clip without crowd (`fallbacks: stale_crowd`) instead of failing.
* All 19 `data/crowds/*_crowd_v1.json` files bind to their current scenes; the crowd loads in the session pilot.

## 6. Attribution v2 (`tools/dataset_attribution_v2.py`)

Traces what v1 could not resolve: the Unreal package's import sources (`RelativeFilename`, e.g.
`data/assets/buildings/brick_wall_001/color_4k.jpg`) and referenced packages (material -> parent / textures, mesh -> materials),
recursively; a source file resolves to the catalog record naming it or the catalog of its asset directory (including asset
manifests that name a project generator, e.g. `grass_forest/manifest.json` -> `tools/prepare_grass_tufts_blender.py`);
staging sources (`Saved/AssetStaging/<set>`, `data/rasters`) to the project tool that writes them; packages without any import
source to project-generated MIT work (authoring tool as evidence, or built in the editor from resolved packages). Material lists
truncated in `components.json` are reported as truncated references, not unresolved assets.

## Pilot `pilot_v2` (2026-10-19, `$TT_WORK_ROOT\Dataset\v2`)

48 clips x 3 s x 10 fps = 1440 frames at 960 x 540, 4 temporal samples, labels v1.1, track products v1 for every clip.
`--max-sites 6`: Denver (US), Siena (IT), Nizwa (OM), Alice Springs (AU), Nairobi traffic_v3 (KE), La Digue (SC); all 8 rigs
(5-8 each), 4 Koppen groups, 4 seasons x 12, 12 clips with rain, light classes day 22 / golden 8 / twilight 4 / blue 5 / night 9,
31 clips with crowds (crowd v4 loaded in every session clip that has one). Sheets: `reports/screenshots/progress/dataset_v2_pilot_{tracks,contact,layers,sensor}.png`.

* Track products: 48 / 48 clips with all 16 products (STANAG 4676 GT + sensor, MPEG-TS STANAG 4609 + ST 0601 / 0903 KLV,
  CoT, GeoJSON, CSV, MOT, KITTI, COCO), round-trip validation 48 / 48 passed; POV ground 20 / drone 17 / aerial 11.
* QA (policy v2, incl. track validation): 44 / 48 = 91.7 % (v1 policy: 87.5 %). Remaining failures, all real:
  2 night drone views rendered black although the planner rated them lit (11 fixtures within 150 m; the v2 rule now asks
  >= 25 fixtures for drone / aerial views); 1 van dashcam whose own flat roof filled 24 % of the frame within 0.3 m (mount
  moved to the front roof edge in dataset_rigs_v2; the re-render passes: near-geometry 0, QA pass); 1 car dashcam with a large
  uniform asphalt region (render check, kept).
* Attribution v2: 440 rendered assets resolved, 0 unresolved (v1 pilot: 175 unresolved paths); 24 scene sources.
* Throughput (Unreal wall, lock waits excluded):
  * same inputs, measured A/B (3 Denver crowd clips of this plan rendered fresh by `run_dataset_v1.py`, one process per
    clip, real-time recording): 108.6 s/clip; inside the 8-clip Denver session: 40.8 s/clip -> **2.66 x**.
  * pilot sessions (6 scenes, 6-9 clips each, clean sessions): 1367 s for 47 clips = 29.1 s/clip = **124 clips/h**;
    fresh-process estimate for the same clips from the session's own start-up / segment / shutdown times: 67.0 s/clip (2.30 x,
    a lower bound: fresh processes also render slower, Denver measured 108.6 vs estimated 89 s).
  * whole pilot incl. the two sessions cut short by the urban-paving GC bug (below) and one retry: 1687 s / 48 = 35.2 s/clip
    (102 clips/h). v1 pilot: 43.5 s/clip (83 clips/h) on lighter content (most v1 crowds had fallen back to no crowd).
  * per session clip: crowd init (3000 agents) 1.5-4.5 s, fast recording 2-4 s, RGB 7-17 s, labels 4-7 s; fixed per session:
    start-up + scene load 28-56 s, shutdown 3-6 s. The fixed part is paid once, so the gain grows with clips per scene
    (8 -> ~2.7 x, 16 -> ~3 x for Denver-class scenes).
* Runtime issue found by the sessions and fixed: `SaveUrbanPavingProvenance` rejected the second / third clip of Siena and Nizwa
  (`stage=bound_readback role=context_runtime recorded=None`): with ground class v3 the context ring renders the class
  material, so the urban-paving-bound context MID was referenced only weakly and garbage-collected between clips (a latent bug of
  any run where GC precedes the save). The urban paving, ground albedo and ground appearance bindings now hold their MIDs
  strongly (`TruthUrbanPaving.h`, `TruthGroundAlbedo.h`, `TruthGroundAppearance.h`); Siena then rendered 9 / 9 in one session.

## Known gaps
* Crowd VAT normals face away from the camera on close people (finding recorded; fix belongs to the crowd pipeline).
* Clips of one scene only share a session; plans should keep several clips per scene (`--max-sites`).
* MRQ warm-up (32 + 8 frames) is kept per clip for determinism / convergence; it is ~20 % of a session clip.
* The v1 pilot's per-scene throughput is not comparable to v2 content (crowds, weather v2); use the A/B numbers.
* SkySat video clips are planned only explicitly and post-processed by `tools/satellite_video_v1.py post --run`, not by session runs.
