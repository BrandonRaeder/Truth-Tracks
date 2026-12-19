# Clouds V4 (2026-10-20)

Default density model for every preset except the accepted V1 storm: `default_model()`, and
`run_dataset_export.py` without `--cloud-model`. Dataset planners and label QA that pin `--cloud-model v3`
keep V3. New versioned assets: `Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV4.ush` (includes the V3
shader unchanged), `M_TruthCloudsV4` (authored by `tools/author_cloud_materials_v4.py` from the V1 graph,
contract in `tools/cloud_material_v4.py`) and `data/assets/atmosphere/cloud_material_v4.json`. The runtime
verifies the package hash and every listed source hash, including the V2/V3 shaders it includes. Run
`tools/compile_cloud_shader_v4.py` for the offline DXC check. V1/V2/V3 packages, specs and shaders are
protected by the author script.

V3.1 cumulus read as smooth soft pillows with uniform blurry edges. The cirrus preset showed brush stripes
and large smooth blobs. V4 follows the published real-time approach (Schneider, "Nubis", SIGGRAPH 2015/2017;
Hillaire, "Physically based sky, atmosphere and cloud rendering in Frostbite", 2016), inside the existing
column/coverage framework.

## Density

- **Unchanged from V3.1:** columns, coverage calibration (projected fraction via the baked quantile table),
  size-limited cell heights and the deterministic phase domains.
- **Base shape:** signed distance (m) to the dome. Fractal inverted-Worley billows (~230/115/57 m) are sharpened
  and scaled to the cloud's own size. They are vertical turrets on top, lateral lobes from the base up, and capped
  to stay inside the conservative column bound. Flanks lean inward with height (58-69 deg plus a taper), so they
  are no longer sheer walls.
- **Detail erosion (Nubis remap):** `density = saturate((p0 - E)/(1 - E))`.
  - `p0` ramps over a crisp edge band of at least the pixel/ray-step footprint.
  - `E` comes from a curl-distorted Worley FBM: 128/64/32 m cells on the 512 m domain, plus 16/8 m cells on the
    128 m domain.
  - The FBM is billowy on the tops and wispy (inverted) near the base and lower flanks.
  - Octaves fade to their mean when the footprint or ray step cannot resolve them, so noise does not crawl.
  - The flat base takes part in the profile with a narrower band, so it is textured but stays flat.
- **Height gradient:** thin humilis bases, dense bodies, softer turrets, plus interior variation.

## Lighting

- **Engine integrator:** dual-lobe phase g = 0.8 / -0.3 (blend 0.25), giving a strong forward silver lining.
  Two multiple-scattering octaves (contribution 0.5, occlusion 0.55, eccentricity 0.5), the sun self-shadow ray
  and sky ambient come from the engine.
- **Material terms:** stronger powder (dark edges facing away from the sun, off toward the sun) and top-down
  ambient occlusion (bases 0.45 under thick towers).

## Cirrus (thin high volumetric layer)

- **Uncinus:** sparse jittered tuft heads in wind-aligned cells (integer counts on the wrapped domain). Each
  trails a fallstreak 1.5-4.5 cells long that hooks across the wind and descends through the layer, with fine
  fibres.
- **Fibratus:** broad, soft, translucent filament bands with fine fibres.
- **V3.1 strands:** reduced to a minor component.
- **Optical depth:** extinction 2e-3 /m (optical depth ~0.1-0.5, translucent).

## Validation

Targeted renders, each trial in one `ue_lock --label sky4` call. V4 assets are new, so nothing live changed
until the default flip.

- **Comparison sheet:** `$TT_WORK_ROOT\Saved\Runs\_previews\sky4_before_after.jpg`, V3.1 against V4.
  - Alki gull camera (fair).
  - Konza cumulus looking up.
  - Konza cirrus looking up.
  - Alki at 1.5 km altitude.
  - Alki at sunset (sun ~4 deg, looking toward it).
- **Clip** (Konza cumulus, 3 s): `sky4_beforeclip_konza_cumulus_up.mp4` and `sky4_v4dclip_konza_cumulus_up.mp4`.
  The sky high-pass frame-to-frame RMS is 0.39 for V4 and 0.40 for V3.1; the 99th-percentile per-pixel temporal
  std is 8.6 and 10.5. There is no added crawl.

Reference photographs, viewed on Wikimedia Commons and not stored in the repo:

- [Cumulus mediocris from above](https://commons.wikimedia.org/wiki/File:Cumulus_mediocris.jpg), Bidgee, CC BY 3.0.
- [Cirrus fibratus](https://commons.wikimedia.org/wiki/File:Cirrus_fibratus.jpg), JosueHoracio, CC BY 4.0.
- [Cumulus humilis](https://commons.wikimedia.org/wiki/File:Cumulus_humilis.jpg), Rasbak, GFDL/CC BY-SA. Visual
  comparison only.

Remaining gaps:

- Fine erosion leaves a slight speckle on brightly lit near tops (ray-step sampling).
- Large humilis seen overhead from below are still smoother than in photos.
- Distant fields at the horizon merge into a band.
- Cumulus bases under big clouds have a blue cast from sky ambient.

## V4.1 (same day, after review)

- **Cirrus seen overhead looked like a radial "warp speed" streak field.**
  - Cause: 2D fibre patterns were extruded through the thick deck. Seen overhead, every fibre projected as a line
    toward the zenith; near the horizon the footprint-widened layer made vertical streaks.
  - Fix: cirrus is now a thin layer (half-thickness 40 m). Its centre height undulates gently over 5-15 km.
  - Fibre orientation varies by patch: three neighbouring lattice directions, blended by patch weights.
  - Coverage is patchy, with clear gaps.
  - Uncinus trails are shorter and sink only slightly below the layer.
- **Midday fair-weather bases were too dark and blue.**
  - Ambient occlusion now depends on cloud type. The floor is 0.7 for fair-weather/cumulus types, and 0.45
    (darker) only for broken cumulus and cumulonimbus.
  - Multiple-scattering contribution raised to 0.6, occlusion to 0.5.
  - The lower outer flanks are thinner, so bases seen from below have bright translucent edges around a darker
    centre.
  - The base undulates by about ±35 m, so it is not cut flat.
- **At 1.5 km, sides were smooth walls and the distant field formed a band.**
  - Lobe and coarse-erosion level of detail now follows the pixel footprint, plus only 0.35 x the ray step. The
    engine jitters its samples, so lobes and erosion stay resolved at distance.
  - The edge band follows 0.8 x the span.
  - Flanks lean inward more (0.3-0.7 x height).
  - Distant fields now resolve into individual lobed towers.
- **Temporal check** (3 s clip from 1.5 km, `sky4_v4gclip_alki_alt1500.mp4`): high-pass frame-to-frame / spatial
  RMS is 0.114, the same as the ground-level cumulus clips (0.115). There is no crawl.
- **Comparison:** `sky4_v41_before_after.jpg` (V4.0 against V4.1).
- **Other changes:**
  - Dataset planners (`plan_dataset_v1/v2.py`) and `label_qa_v1.py` now request `--cloud-model v4`.
  - The C++ `default_model()` (V4) is compiled.

## V4.2: city glow on cloud bases (night)

- **Glow term:** `CloudGroundGlow` (float3 vector parameter, default 0) adds base-weighted emission: `sigma x 0.8 x glow
  x exp(-(altitude - base) / (3 / extinction))`. This is a slab with source function `0.8 x L_up`, lit from below.
- **Night wiring:** `ATruthSimulation::ApplyEnvironment` (TruthDemo.cpp) sets it from the night module's upward city
  luminance (`upward_city_luminance_cd_m2`, tools/night_v1.py) times the warm lower-hemisphere colour, luminance-
  normalised. It is zero by day.
- **Material change:** `gray_scale_material` is off in V4. The grayscale fast path collapsed the emissive colour to grey,
  and the warm glow rendered neutral, which looks blue after the night white balance. Extinction and albedo stay grey.
- **Preset bases:** `run_dataset_export.py` now adds the scene-origin altitude to v4 preset bases, as it already did for
  v2/v3. Earlier V4 renders on high scenes put the deck relative to sea level (Denver overcast below ground; Konza bases
  ~0.4 km low).
- **Validation:**
  - `denver_drone_overcast`: with the glow, the overcast base is visible and warm-lit. Without it, the base is black
    with a correct-height deck.
  - Alki gull view (day): unchanged, mean |difference| 0.001 / 255.
