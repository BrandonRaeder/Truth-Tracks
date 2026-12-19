# Track outputs v1 (STANAG 4676, MISB KLV / STANAG 4609, CoT, GeoJSON/CSV, MOT, KITTI, COCO-video)

The primary product of a TruthTracks clip is its **tracks**, for vehicles and people (boxes, depth and masks are
secondary). Every recorded run can produce them, whether it is a dataset clip or a single demo run:

```
.venv/Scripts/python.exe tools/track_export_v1.py <run_dir> [--formats stanag4676,klv,cot,geojson,csv,mot,kitti,coco]
    [--pov ground|drone|aerial|satellite] [--no-sensor] [--gt-scope all|seen] [--max-hz 10] [--seed 0] [--out DIR]
.venv/Scripts/python.exe tools/track_validate_v1.py <run_dir>/tracks_v1          # re-run the round-trip validation
.venv/Scripts/python.exe tools/misb_klv_v1.py                                     # KLV codec test vectors
```

Library call for the dataset runner, as a per-clip post-process after `labels_v1` (CPU only, no Unreal):

```python
from track_export_v1 import export_run
summary = export_run(clip_dir / 'run', formats=None, pov=None, sensor=True, seed=clip_seed, gt_scope='all')
# summary['products'] lists the track products first (STANAG 4676 GT, sensor, MPEG-TS, KLV, CoT, GeoJSON, CSV,
# MOT, KITTI, COCO) with path / bytes / sha256; summary['validation']['passed'] is the round-trip verdict.
```

The point of view (POV) comes from the clip's `meta.json` rig (`data/tracks/track_profiles_v1.json` `povs.*.rigs`).
If a run has no rig, it is `ground`. A run that holds a `satellite_video.json` is `satellite`. `--pov` overrides both.
The POV decides two things: which **class families** are exported, and the parameters of the simulated sensor.
The satellite POV exports **ground vehicles, aircraft and watercraft (ships, boats) only**: people, cyclists and animals never appear in its
boxes or tracks. Products are written to `<run>/tracks_v1/`. Its `index.json` gives the time base, the datums,
counts, filtered-out classes, products (track products first) and the validation report.

## Conventions (all products)

| item | rule |
|---|---|
| time | UTC = manifest `environment_utc` + simulation seconds. This is the same rule the native tide/sun code uses, and it is the scene clock. Report instants are the video-frame label times (mid-exposure, the instant the boxes describe), capped at `--max-hz` (10 Hz). Runs without images use the `tracks.csv` samples. |
| horizontal | WGS84 lat/lon from the **exact inverse of the scene's own local projection** (`tools/prepare_scene.py local_point`: east = dlon * N(lat0) cos(lat0), north = dlat * M(lat0) at the scene origin). Because of this, tracks land on the OSM features the scene was built from. It is not a true tangent-plane ENU. Inside the ~1 km core the two differ by millimetres to centimetres. |
| heights | `height_msl_m` = origin altitude (the scene's orthometric datum, usually EGM2008 and NAVD88 for US 3DEP scenes) + `up_m`. `height_hae_m` = msl + EGM2008 undulation at the origin, taken bilinearly from the public-domain NGA 2.5' grid (`cdn.proj.org/us_nga_egm08_25.tif`, read once per origin and cached in `data/tracks/geoid_egm2008_points_v1.json`). If the grid is unavailable, HAE = MSL, and `index.json` records this. GeoJSON and CoT carry HAE. ST 0601 carries both. |
| velocity | ENU m/s from the simulator. STANAG `LocalCartesianVelocity` velx/vely/velz = east/north/up. Course is degrees clockwise from true north, taken from velocity (body heading below 0.3 m/s). |
| identity | `target_id` is the simulator id (`vehicle_0007`, `crowd_00123`). `track_number` is a stable integer: 1-based over the sorted target ids, and the same number in STANAG, CoT, GeoJSON, CSV, MOT, KITTI, COCO and VMTI. Each track has a uuid5 of clip + target. Simulated-sensor tracks are numbered from 1001. |
| classes | Simulator classes `car, van, truck, bus, motorcycle` (lane traffic), `person, cyclist` (crowd, `cyclist` = crowd riders), `aircraft, ship` (fleet), and `animal` (reserved for wildlife). The per-class mapping to STANAG ObjectClassification, CoT type, MOT17 class and KITTI type is in `track_profiles_v1.json`. |
| security | Every message: UNCLASSIFIED, policy NATO, releasability `SYNTHETIC DATA - NOT REAL WORLD`. ST 0102 uses country code `//XX` (ISO 3166 user-assigned placeholder). |

## 1. STANAG 4676 (`stanag4676_gt.xml`, `sensor/stanag4676_sensor.xml`)

* **Schema availability:** I checked on 2026-10-19 and the official AEDP-12 / STANAG 4676 XSD is not openly available. It
  is NATO-distributed, sold through standards stores, and has no public copy. Messages are therefore written against a
  **documented reconstruction**, `stanag4676_reconstructed_v0_14.xsd`. It is generated from the single schema table in
  `tools/stanag4676_v1.py` and copied next to every message. Its structure, element names, namespace
  (`urn:int:nato:stanag4676:0.14`, `schemaVersion="0.14"`) and enumerations follow the open-source LocationTech GeoWave
  STANAG 4676 encoder/decoder (Apache-2.0). Where the GeoWave encoder and decoder disagree, the reconstruction follows
  the decoder: `numObjects` (not `numberofObjects`) and the `VideoInformation` item. **This is not validation against
  the official schema.** If the AEDP-12 XSD becomes available, run `java tools/XsdValidate.java <official.xsd> <msg.xml>`.
* Message layout: `TrackMessage` (stanagVersion, messageSecurity, msgCreatedTime, senderId) → one `tracks`
  (TrackEvent) per track (trackUUID, trackNumber, trackStatus INITIATING/MAINTAINING/TERMINATED, trackSecurity,
  trackComment, missionID, exerciseIndicator EXERCISE, simulationIndicator) → `items`:
  * `TrackPoint` per report instant: trackItemUUID/Security/Time/Source, `trackPointPosition` (lat, lon, HAE),
    speed, course and trackPointType. Inside it, `TrackPointDetail` holds the GeodeticPosition, the LocalCartesianVelocity
    and a CovarianceMatrixPositionVelocity in m² and (m/s)².
  * `TrackIdentityInformation` holds the identity: NEUTRAL for ground truth (civil traffic and pedestrians), UNKNOWN
    for the sensor.
  * `TrackClassificationInformation` holds the classification enum, the credibility and numObjects. The raw class goes
    in the item comment.
  * `TrackManagementInformation` holds the production area (camera ground footprint hull), trackSource,
    trackEnvironment (LAND/AIR/SURFACE), trackQuality (0-15), trackerID (system/sensor info), trackerType
    AUTOMATIC_TRACKER and alertIndicator.
* Ground truth uses `simulationIndicator=SYNTHESIZED` and `trackPointType=MEASURED`, with σ = 5 cm. That σ is the label
  pass's measured box-vs-track agreement, <= 1.2 cm median. The sensor variant uses `SIMULATED`, with
  `AUTOMATIC_ESTIMATED` points when detected and `AUTOMATIC_PREDICTED` points while coasting, and carries the filter
  covariance.
* Validation runs three checks. (1) A Python validator checks every message against the schema table: element order,
  cardinality, types, enumerations and ranges. (2) The JDK's `javax.xml.validation` checks the generated XSD, via
  `tools/XsdValidate.java`, no third-party code. (3) Every TrackPoint is parsed back and compared with the CSV, to 0 deg.

## 2. MISB KLV and STANAG 4609 motion imagery (`klv/`)

The KLV is implemented from the public MISB material: ST 0601 UAS Datalink LS, ST 0903 VMTI, ST 0102 security, ST 1201
IMAPB and SMPTE 336 KLV. The open-source jmisb implementation (MIT) and the published example values were used to
check the tag tables and encodings.

* `st0601.klv` holds one ST 0601.17 packet per video frame. It has a 16-byte UL, a BER length, BER-OID tags, the
  Precision Time Stamp (µs UTC, mid-exposure) first, and the checksum (tag 1) last. Contents:
  * mission id, platform tail and designation (rig), image source sensor and coordinate system (`WGS-84`);
  * sensor lat/lon, true altitude (MSL), ellipsoid height, and extended ellipsoid height (tag 104);
  * platform heading (direction of travel) and pitch/roll (0, because the gimbal is stabilised);
  * sensor relative azimuth/elevation/roll (the camera orientation relative to the platform heading), and H/V FOV;
  * slant range, ground range and target width (ground width of the frame);
  * frame centre lat/lon/MSL/HAE, and the four full-precision frame corners (82-89). The frame centre and corners come
    from the label depth, or a plane intersection when there is no depth. Sky corners are omitted;
  * platform ground speed, sensor north/east velocity, operational mode 3 (exercise), LS version 17;
  * an **ST 0102 security set** (tag 48);
  * the **ST 0903 VMTI set nested in tag 74**. One VTarget per visible target: target id = track number, centroid and
    bounding-box pixel numbers, centroid row/column, confidence, history, percentage of target pixels, the target
    location pack (lat/lon/HAE + σ), and a VTracker set (track UUID, status, start/end time, point count, ENU velocity).
* `st0903_vmti.klv`: the same VMTI frames as standalone ST 0903 packets (VMTI UL, checksum).
  `sensor/st0903_vmti_sensor.klv` holds the simulated tracker's VMTI: its track numbers and jittered boxes.
* `stanag4609.ts`: an MPEG-2 transport stream with the H.264 video (ffmpeg/libx264, no B-frames, one-second GOP), using
  the PAN frames for satellite clips. It also carries a **KLV elementary stream**: stream_type 0x06 with a `KLVA`
  registration descriptor in the PMT, and private_stream_1 PES packets whose PTS equals the PTS of the frame they
  describe. This is the STANAG 4609 / MISB ST 1402 carriage. ffmpeg cannot synthesise timed KLV PES from a file, so
  `misb_klv_v1.mux_klv_into_ts` remuxes the TS: it rewrites the PMT with a new CRC and places each KLV PES in front of
  its video frame.
* Round trip in `track_validate_v1.py`:
  * every packet is re-decoded (key, length, checksum) and every field is compared with the written value, within the
    tag's quantisation;
  * the VMTI targets must equal the written boxes;
  * the TS KLV demuxed by our parser and the stream extracted by ffmpeg (`-map 0:d -c copy -f data`) must both equal
    the sidecar `st0601.klv` byte for byte;
  * ffprobe must list `h264` video + `klv` data (`KLVA`).
  * The codec also passes the published test vectors (`python tools/misb_klv_v1.py`): 15 ST 0601 example field
    encodings, the ST 0601 checksum example (`060E 2B34 0200 81BB → B4FD`) and an ST 0903 location pack.

## 3. Other formats

| file | format |
|---|---|
| `cot_gt.cot`, `sensor/cot_sensor.cot` | Cursor-on-Target 2.0, one `<event>` per line and report: uid `TT-GT-<uuid>` / `TT-SIM-<uuid>`, type from the profile (`a-n-G-E-V-C` civil vehicle, `a-n-G` person, `a-n-A-C` aircraft ...), how `m-f` (`m-p` while coasting), time = start = state time, stale +5 s, point lat/lon/HAE with ce/le (CE90/LE90 from σ), `detail/track` speed and course, `detail/truthtracks` (variant, class, target, track number, MSL). |
| `tracks_gt.geojson`, `sensor/tracks_sensor.geojson` | RFC 7946 FeatureCollection, one LineString per track ([lon, lat, HAE]). Properties hold per-vertex `times_utc`, `speed_mps`, `course_deg`, `height_msl_m`, plus class, family, uuid and crowd attributes. |
| `tracks_gt_wgs84.csv`, `sensor/tracks_sensor_wgs84.csv` | One row per report: utc, time_s, track_number, target_id, uuid, class, lat, lon, MSL, HAE, ENU position, speed, course, ENU velocity, and `visibility` (label-based, empty when out of view). The sensor CSV adds `gt_target` (the GT target followed; empty for a false track), `type`, `sigma`, `report_utc` (= state time + latency) and `detected`. |
| `mot/gt/gt.txt` + `mot/seqinfo.ini` | MOTChallenge (MOT17 layout): `frame(1-based), id, left, top, width, height, 1, class, visibility`. The box is the amodal box clipped to the image. Classes are MOT17's: 1 pedestrian, 2 person on vehicle, 3 car, 5 motorbike, 6 other vehicle. Visibility = rendered pixels / (amodal area x the class's unoccluded fill, the 85th percentile per clip). `sensor/mot_sensor.txt` is the simulated tracker in the MOT results format. |
| `kitti_tracking.txt` | KITTI tracking labels: `frame id type truncated occluded alpha l t r b h w l x y z ry`. Camera coordinates are x right, y down, z forward, and the location is the bottom centre of the 3D label box. `occluded` is 0/1/2 from visibility > 0.8 / > 0.4. |
| `coco_video.json` | COCO-video / TAO style: videos, images (frame, UTC), annotations (`track_id` = `instance_id`, category, xywh amodal box, area, visibility, pixels, modal box, `target_id`) and categories (the POV's classes). |
| `satellite_frame_index.csv` | Satellite clips only. It uses the fields of Planet's public SkySat video frame index (name, datetime, gsd, sat_az, sat_elev, x/y/z_sat_eci km, q0..q3, bit_depth, geom) and adds off-nadir, look azimuth, slant range, sub-satellite point and band. |

Runs without a label pass take their image boxes from the projected oriented 3D boxes: the catalog length/width,
heading from the pose, no occlusion test. `index.json` then records `box_source = projected_3d_no_occlusion`.

## 4. Simulated sensor variant (`sensor/`, `tools/track_sensor_sim_v1.py`)

The `sensor/` products are **simulated tracker output, not ground truth**. Every file, message header and track
comment says so: `simulationIndicator=SIMULATED`, CoT `variant="simulated_sensor"`, and `sensor_model.json`.

* **Detection** (per frame and target): p = p_max x logistic((√(box area) - size50) / slope) x a visibility ramp. The
  visibility comes from the label pass: rendered instance pixels vs the unoccluded fill. This means range (box size),
  occlusion and truncation drive missed detections.
* **Geolocation error:**
  * a per-clip bias, with σ = max(bias_floor, bias_mrad x slant range);
  * per-detection noise of pixel_sigma x slant range / focal (px);
  * image boxes jittered by pixel_sigma.
* **Tracker:**
  * an alpha-beta (constant velocity) filter per hypothesis;
  * M-of-N confirmation, coasting with predicted points up to `coast_s`, then drop. A later re-detection gets a new
    track number, which is a **track break**;
  * **ID swaps**: when two same-family targets come within `swap_distance_m` while one is partly occluded, their
    assignments are exchanged with `swap_probability`, once per encounter;
  * persistent Poisson clutter that can become **false tracks**;
  * report **latency**;
  * covariance from the steady-state alpha-beta solution.
* Parameters are set per POV in `track_profiles_v1.json`: ground / drone / aerial / satellite. The output is
  deterministic for a given seed, and every row keeps the GT target it follows, so the variant can be scored.

## 5. Satellite video (Planet SkySat, video mode only) — `tools/satellite_video_v1.py`

| parameter (profile `platforms.skysat`) | value | source |
|---|---|---|
| orbit | 475 km, sun-synchronous; inclination 97.3 deg, which **I computed** for SSO at 475 km from J2 (Planet does not publish it) | Planet docs |
| video | **PAN only**, 30-120 s (60 s recommended maximum), nominal 30 fps, footprint about 1 x 2.5 km | Planet docs; 2018 product spec |
| frame | about 2560 x 1080 px (the scene format; the video is "comparable to a scene") | 2018 product spec |
| bands | PAN 450-900 nm; MS blue 450-515, green 515-595, red 605-695, NIR 740-900 nm | Planet docs / 2018 spec |
| GSD | basic pan 0.72 m, MS 1.0 m (SkySat-3..13, before the orbit was lowered); ortho 0.5 m (resampled). The model uses IFOV 1.44 µrad, derived from 0.72 m at ~500 km, so GSD = IFOV x slant range (/cos incidence along the look direction). That gives about 0.68 m at nadir from 475 km and about 0.9 m at 34 deg incidence. Planet's sample video frame GSD is 0.96 m. | 2018 spec |
| view angle | off-nadir up to ±25 deg. "Standard" quality needs < 20 deg | 2018 spec |
| metadata | the video frame index fields (sat az/elev, ECI position, attitude quaternion, GSD, geometry) | 2018 spec, Table 13 |

**Geometry.** A circular two-body orbit at 475 km passes the target. At mid-clip the spacecraft sees the target at the
requested off-nadir angle and look azimuth, and it stares at the target for the whole clip. Earth rotation is applied.
For 20 deg off-nadir over 30 s, the line of sight sweeps about 26 deg and the GSD is about 0.76 m. Unreal cannot render
from 475 km, so the image comes from a **range-scaled proxy camera**. It sits on the true line of sight at
D(t) = f_px x IFOV x R(t), about 10 km, with a 200 mm focal length on the 36 mm sensor (the renderer's maximum). The
pixel scale therefore equals SkySat's ground sampling every frame, and the look direction, convergence and image
motion match the orbit. The remaining difference is perspective: a 10 deg proxy field of view vs about 0.3 deg real,
so relief displacement varies slightly across the frame.

**Images.** The RGB frames are converted to SkySat PAN video: `images/pan_raw/` (16-bit PNG holding the 11-bit DN) and
`images/pan/` (8-bit display stretch). Band weights are band width x relative CMOS QE over the Planet B/G/R/NIR edges
(B .18, G .26, R .29, NIR .28). **The render has no NIR**: it is estimated as the semantic class's NIR/red reflectance ratio
x red (`labels/semantic`; vegetation 4-5, water 0.3, other 1.15), or from an excess-green vegetation mask without labels.
Then residual atmosphere above the proxy camera, diffraction + detector + aberration MTF, and 11-bit noise calibrated to
sigma 4.3 DN at DN 600 (d'Angelo et al. 2014). Model, parameters and sources: `satellite_video.json` `pan`, and
docs/DATASET_PIPELINE_V1.md "SkySat video rig" (spec table with citations). This is the one SkySat implementation: the
dataset rig `skysat_video` builds its plan with `build_plan`, and `tools/skysat_video_v1.py` is a wrapper for `post`.

**Metadata.**
* ST 0601 carries the spaceborne platform:
  * sub-satellite lat/lon;
  * the extended ellipsoid height (tag 104). Its range is -900 to 40,000 m, so 475 km is encoded as the ST 1201
    **"above maximum"** special value. The exact altitude is in `satellite_video.json` and the frame index. Tags 15 and
    75 are omitted because they cannot represent orbit heights;
  * ground-track heading, with platform pitch/roll 0 (local-level reference);
  * sensor relative elevation = -(90 deg - off-nadir) and relative azimuth = look azimuth - heading;
  * slant range (tag 21, valid to 5,000 km) and ground range;
  * Image Source Sensor `PAN`, plus the band identifier in the Active Wavelength List (tag 121, id 21) and Wavelengths
    List (tag 128: PAN 450-900, B/G/R/NIR as ids 22-25).
* STANAG 4676 and VMTI tracks contain only ground vehicles, aircraft and watercraft.

```
.venv/Scripts/python.exe tools/satellite_video_v1.py plan --scene <lanes scene> --out $TT_WORK_ROOT/Satellite/<name> [--off-nadir 20 --look-azimuth 100 --duration 30 --utc 2026-06-21T17:30:00Z]
.venv/Scripts/python.exe tools/ue_lock.py --label tracks -- .venv/Scripts/python.exe tools/satellite_video_v1.py render --plan <...>/satellite_plan.json
.venv/Scripts/python.exe tools/satellite_video_v1.py post --run <run> [--plan <...>/satellite_plan.json | --camera-path <clip camera_path.json>]
```

## Validation runs (2026-10-19)

All five runs pass the full round trip. The record is `reports/tracks/track_export_validation_v1.json`, and short
excerpts of every product are in `reports/tracks/samples/`. No new render was needed for the first four runs. The
satellite demo is one new 30 s render under `ue_lock`.

| run | POV | GT tracks / points | image boxes | sensor tracks (breaks / swaps / false) | checks |
|---|---|---|---|---|---|
| pilot `c5c2aff05835` (Alice Springs, pedestrian rig, crowd 430 + lane traffic, labels) | ground | 674 / 20,098 | 396 | 4 (2/0/0) | STANAG table + JDK XSD valid, 20,098 points round trip at 0 deg; 30 ST 0601 packets, 0 field mismatches, 396 VMTI targets; TS: ffprobe h264 + klv/KLVA, ffmpeg-extracted KLV = sidecar |
| pilot `cb761f537a61` (Nairobi, drone flyover, traffic v3) | drone | 162 / 4,860 | 1,480 | 52 (2/0/2) | all pass |
| pilot `c08e09a562b9` (Alki, aerial nadir 2.9 km) | aerial | 152 / 4,511 | 3,429 | 110 (8/0/1) | all pass. Projected 3D boxes agree with the label boxes to 0.012 px median |
| demo run `20261019T122952_26DE0AF1` (Denver, crowd 3,000 + traffic, labels) | ground | 3,397 / 33,963 | 437 | 39 (0/1/0) | all pass. The same run with `--pov satellite` drops 2,953 person + 8 cyclist tracks |
| satellite `20261019T153314_92A754CF` (Denver, SkySat video 30 s, 30 fps, 2560 x 1080, PAN) | satellite | 488 / 26,710 (2 Hz) | 323,513 (projected) | 476 (17/3/23) | all pass. 900 KLV packets (orbit height = ST 1201 above-max) and 900 KLV PES in the TS |

Satellite pass geometry: 20 deg off-nadir, look azimuth 100 deg, descending, heading 192 deg, slant range 508 km,
sat elevation 68.4 deg, GSD 0.76 m (cross 0.73 / along 0.79), footprint 1.87 x 0.85 km, and a 26 deg line-of-sight
sweep over 30 s. Preview: `reports/screenshots/progress/satellite_skysat_denver_tracks.png`. It shows the PAN frame
with GT boxes in green and simulated-tracker boxes and numbers in red.

## Sources

* STANAG 4676 / AEDP-12: the NATO ISR Tracking Standard. The AEDP-12 listing is on GlobalSpec
  (https://standards.globalspec.com/std/14507144/aedp-12). The schema is not public.
* LocationTech GeoWave, `extensions/formats/stanag4676` (Apache-2.0):
  https://github.com/locationtech/geowave/tree/master/extensions/formats/stanag4676. This is the source for the
  message structure, names and enumerations (NATO4676Encoder/Decoder and the model enums).
* MISB standards (ST 0601, ST 0903, ST 0102, ST 1201, ST 1402) are public at https://nsgreg.nga.mil/misb.jsp. The
  index page sits behind a human-verification challenge, which was not bypassed. Field definitions were cross-checked
  against jmisb (MIT, https://github.com/WestRidgeSystems/jmisb): `UasDatalinkTag`, `VmtiMetadataKey`,
  `VTargetMetadataKey`, `VTrackerMetadataKey`, `SecurityMetadataKey`, the `FpEncoder` (ST 1201) and the field codecs.
  The test vectors are the ST 0601 / ST 0903 examples used by jmisb's tests.
* EGM2008 2.5' geoid grid, NGA, public domain: https://cdn.proj.org/us_nga_egm08_25.tif
* SkySat:
  * Planet, *SkySat imagery*, https://docs.planet.com/data/imagery/skysat/ (accessed 2026-10-19);
  * Planet Labs, *SkySat Imagery Product Specification*, May 2018, public PDF:
    https://www.l3harris.com/sites/default/files/2023-06/Planet%20SkySat%20Specification%20Sheet.pdf;
  * Wikipedia, *SkySat*, https://en.wikipedia.org/wiki/SkySat (video 30 fps, up to 90 s).
* Cursor-on-Target 2.0 event schema: the public MITRE CoT base schema (event/point/detail).
* MOTChallenge (MOT17 gt format), KITTI tracking devkit label format, COCO / TAO video annotation layout.

## Gaps

* There is no official STANAG 4676 XSD. Validation is against the documented reconstruction, which is GeoWave-derived.
  ESM, lineage and motion-event items are not written.
* KLV is not yet checked with an independent third-party ST 0601 decoder (e.g. jmisb, which needs a Maven build). The
  current checks are our decoder, the published test vectors, and ffmpeg/ffprobe for the container.
* ST 0601 has no tag for orbital altitude: the satellite height is "above maximum" in tag 104, with the exact value in
  the sidecars.
* The satellite proxy has a 10 deg field of view, where SkySat's is about 0.3 deg. The satellite clip has no label pass,
  so its boxes are projected 3D boxes without occlusion. PAN has no NIR contribution. There are no aircraft in the demo
  scene, so the aircraft class path is exercised only by mapping.
* The simulated sensor is a parametric model: there is no image-based detector, misclassification or merged/split
  tracks. Its parameters are priors, not a calibrated sensor characterisation.
* Crowd visibility uses the fill ratio of the label boxes, so it is an estimate of occlusion, not a ray-cast.
* Size: world-truth STANAG of every target is large for crowded clips: 3,400 tracks in 1 s gave a 94 MB product
  folder. `--gt-scope seen` limits the world-truth products to targets that appear in the video.
* The satellite render shows speckled roof/facade texture at 10 km proxy range. This is a scenery LOD issue and is not
  in the track products. Vehicles behind tall buildings still get projected boxes, because there is no label pass.
