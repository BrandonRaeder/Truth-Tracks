# Night v1: night and twilight from date, time and location

Night v1 makes night and twilight renders physically plausible for every POV (eye level, drone, satellite-like nadir).
Everything is driven by the run's UTC, the scene origin and scene data. There is no location-specific code: the
validation views below only *use* benchmark scenes.

Tools: `tools/night_v1.py` (inputs), `tools/sensor_noise_v1.py` (camera noise), `tools/night_views_v1.py`
(validation renders / sheets). Native: `TruthStreetLights.cpp`, `TruthWeather.cpp` (lamp lenses), `TruthNightSky.cpp`,
material `/Game/Sky/M_TruthNightSky` (authored by `tools/author_night_sky.py`).

## What already existed (before v1)

| Area | Existing implementation | Gap |
|---|---|---|
| Sun / moon | Astronomy Engine ephemeris (`TruthAstronomy`), moon as a second atmosphere directional light, 0.26 lx full moon scaled by apparent magnitude, lunar shadows | Moon disk hidden (no phase-shaped disk) |
| Night sky | `M_TruthNightSky` (IsSky, captured by the real-time sky light): NASA SVS star map in J2000, 0.13 mcd/m² airglow, artificial glow term | Glow came from the scene's own lamp lumens only (Princeton: 0.69 mcd/m²); no regional light pollution |
| Street lights | Scene `street_lighting` fixtures (OSM nodes + inferred), inverse-square shadowed spots, 0 to -6 deg twilight ramp | Every lamp 3000 K (or 4000 K supplements); one shared 3000 K lens colour |
| Weather v2 night | Road-class lamp supplement, lit-window shares by class and local clock, storefront spill, AWB prior, settlement glow prior, metered exposure | Only active with `--weather`; plain night runs had none of it |
| Rooms / trains / vehicles | Interior-lit room shells, train saloon / head-lamp night factor, vehicle lamp states | (kept) |
| Camera | Manual physical exposure (EV100 from ISO / shutter / f-number); `sensor_effects_v1` noise for planned dataset clips | Noise on linearised sRGB, not tied to the exposure; nothing for ad-hoc runs; no night exposure policy |

The Princeton night EMU view (`rolling_stock_v1_night_emu.jpg`: sun -20 deg, 42 % moon at 16 deg = 0.016 lx, ISO 1600,
1/30 s, f/2.8 = EV100 3.9) was black because it is physically black at that exposure: moonlit ground at 0.016 lx is
about 11 EV below mid grey at EV100 3.9, and there was no regional sky glow, platform or yard lighting near the camera,
and no noise.

## What v1 adds

### Inputs (`tools/night_v1.py`)

`tools/run_dataset_export.py --night auto` (the default) resolves night v1 whenever `--utc` puts the sun below +3 deg. It
works with or without `--weather`. With a weather scenario, it augments the weather v2 block.

* **Celestial.** A low-precision Schlyter ephemeris for the sun and moon (position, phase angle, illuminated fraction,
  Allen magnitude, moonlight). It feeds exposure priors and labels only. Against the native Astronomy Engine at
  Princeton 2026-06-21T03:00Z it gives moon altitude 16.37 vs 16.41 deg, fraction 0.418 vs 0.419, and 0.0167 vs 0.0161 lx.
  Time classes: civil, nautical and astronomical twilight, and night.
* **Regional sky glow.** NASA Black Marble VNP46A2 (VIIRS DNB, gap-filled, BRDF-, lunar- and atmosphere-corrected
  radiance) is read through NASA GIBS WMS. It is public domain (credit NASA Black Marble / GIBS).
  * Sampling: the median of three dates in 2024, 256 x 256 pixels within 60 km. Colour classes are decoded with the GIBS
    colormap in nW cm⁻² sr⁻¹ and saturate at 38.2. Data is cached under `data/cache/night_v1/`.
  * Zenith artificial luminance: `b = C · Σ R·A·(d² + 1 km²)^-1.25 · exp(-d / 150 km)`. C is set so that a uniform
    saturated field gives 18 mcd/m², which matches dense city cores (SQM about 16.8).
  * Horizon-glow azimuth and anisotropy: the first azimuthal moment with a d⁻² weight.
  * Cloud backscatter: overcast x3, broken x1.7, fair x1.2.
  * Without network, the fallback is the existing settlement prior.
  * Results:

    | Scene | Artificial zenith (mcd/m²) | Approx. SQM | Horizon glow |
    |---|---|---|---|
    | Princeton | 5.9 | 18.6 | |
    | Denver downtown | 12.9 | 17.4 | |
    | Konza prairie | 0.24 | ~20.9 total | 0.51 toward Manhattan KS / Junction City |
* **Lamp types.** Each scene street lamp gets a type and colour temperature. OSM `light:method`, `lamp_type` and
  `light:colour` are used first. Otherwise a macro-region x road-class mix of HPS (2050 K), LED (2700-6200 K), metal
  halide, fluorescent, LPS and mercury is drawn. The draw is coherent per 150 m cell: one street gets one retrofit
  generation.
  * Output goes to `data/night_v1/lamp_priors/` and is read natively by `-TTNightLampPriors`, which is sha256-checked.
    Lumens are unchanged.
  * Example: Denver lanes gets 162 HPS, 119 LED 3000 K, 118 LED 4000 K, 36 LED 5000 K and 21 MH.
* **Site lighting.** These come from the scene's OSM extract, which is re-fetched through the HTTP cache if it was
  evicted:
  * Railway platforms: 4.5 m poles every 12 m, 4500 lm.
  * Surface car parks: a 30 m grid of 9 m poles. Some lots switch off after 23:30.
  * Industrial and railway yards: 15 m high masts on a 60 m grid, capped.
  * Fuel-station canopies.
  * Lit sports pitches: evenings only.

  These are merged with the weather v2 road-class supplement, whose lamps also get type priors, into one sidecar
  `data/night_v1/lamps/` (`-TTWxStreetLightsV2`). Princeton: 165 supplement, 58 platform, 149 car-park and 1 fuel lamp.
  Denver: 166 supplement, 32 light-rail platform and 23 car-park lamps.
* **Interiors.** Lit-window shares come from the weather v2 table by building class at the local *civil* hour. The
  civil hour is approximated as round(lon/15) zones plus northern-summer DST in North America and Europe; China is +8
  and India +5.5. They are passed in a conditions file with a `v2` block (`-TTWxConditions`), so the native night layer
  runs without a weather scenario: per-room lit flags, storefront spill lights and context glazing.
* **Camera program** (`--night-exposure`):
  * Key luminance `ρ·E/π`, with E the sum of these terms:
    * twilight (clear-sky model);
    * moon (`0.26 lx·10^(-0.4(m+12.74))·sin h·extinction`, +15 % sky);
    * natural sky (0.2 mcd/m²);
    * artificial sky (π·1.32·b);
    * street-lamp illuminance from the lamp lumen density (weather v2 term).
  * Night AE bias -1 EV.
  * Shutter ≤ min(1/30 s, 1/fps), lens wide open, ISO up to the sensor class limit. The policy table is `CAMERA_NIGHT`:
    for example automotive f/1.8 and ISO 25600, CCTV f/1.4 and ISO 51200.
  * Past the limit the frame is under-exposed, as a real camera's would be.
  * Sensor class `auto` is chosen by camera height: below 30 m automotive 1/1.8", below 1200 m drone 4/3", above that an
    aerial medium-format camera.

### Native

* `TruthStreetLights.cpp` applies the per-fixture lamp priors (CCT, lumens). Lamp lenses are grouped into four colour
  buckets (2050 / 3000 / 4000 / 5000 K), so HPS heads glow orange and LED heads white. `TruthWeather.cpp` does the same
  for supplement and site lamps.
* `TruthNightSky.cpp` and `M_TruthNightSky`:
  * A phase-shaped lunar disk with a Lommel-Seeliger terminator. Its luminance is the apparent-magnitude illuminance
    over the lit solid angle: about 4000 cd/m² at full moon. It has atmospheric extinction and is visible by day as well.
  * A horizon-glow direction (`SkyGlowDirection`, `SkyGlowAnisotropy`).
  * The sky glow value comes from the run's night v1 conditions. Because the sky mesh is IsSky, the real-time sky light
    and Lumen carry the moon, airglow and skyglow onto the ground.
  * Manifest fields: `moon_disk_luminance_cd_m2`, `skyglow_horizon_*`, `skyglow_source`.

### Camera noise (`tools/sensor_noise_v1.py`)

Noise is a photon-transfer model applied to the rendered RGB only. Labels, depth and the ideal `images/rgb` are
untouched.

* **Signal.** Inverse UE filmic curve (ACES fit) to scene-linear x, then `H = 84.8·x/S` lux·s. That follows from the UE
  physical camera (`L = 1.2·x·2^EV100`, T = 0.9). Photo-electrons are `η·w_c·p²·H`, with:
  * η = 2000 e⁻/(µm²·lx·s) for green;
  * R/B responsivity 0.55 / 0.45, so white balance amplifies their noise;
  * p = sensor width / output width (binned pixels).

  The ISO 12232 saturation (78/S lx·s) is then about x = 0.9, consistent with the camera.
* **Noise terms.** Shot noise; read noise √(1.6² + (8·100/S)²) e⁻ per native pixel; dark current; row noise; PRNU
  0.8 % and DSNU fixed patterns seeded per camera model; a 12-bit ADC; and black-level clipping, which lifts the mean in
  the darks.
* **Output.** The noisy image goes back through the tone curve. Noise dithers the 8-bit quantisation, so dark gradients
  do not band.
* **ISP chroma noise reduction.** A Gaussian filter (σ 1.2 px) on the noise's colour differences only, so image edges and
  highlights are untouched. Row noise is 0.1 σ_read.
* **Camera auto exposure (night runs).** Centre-weighted linear-average metering toward 0.18·2^bias. The bias is -1 EV at
  night and 0 above the horizon. AE is smoothed over the clip (τ 0.7 s) and applied as sensor gain within ISO 100 to the
  class maximum and ±3 EV of the render. More gain means fewer photo-electrons per output value, so more noise. This
  corrects the scene-average exposure prior per view: for example the brightly lit Ninh Binh street gets -1.9 EV and the
  dark drone view +2.4 EV.
* **Where it runs:**
  * `run_dataset_export --sensor-noise auto` writes `<run>/sensor/rgb` + `sensor_noise.json` for every night v1 run
    (`on` for any run).
  * `sensor_effects_v1` (planned dataset clips with labels) now uses the same model on its distorted / vignetted frame.
  * `demo_compose_v1 --sensor auto` already prefers `sensor/rgb`.

## Validation

`tools/night_views_v1.py render <tag> [--camera fixed|auto]` runs inside one `ue_lock` call; `sheet` composes the
results. Previews are in `$TT_WORK_ROOT\Saved\Runs\_previews\night_v1_<case>_<tag>.jpg`; the sheet is
`night_v1_sheet.jpg`.

All views pass the export checks (`reports/night_v1/before.json`, `after.json`, `after_fixed.json`). The "before" frames
use the old code path with the trains-agent camera (ISO 1600, 1/30 s, f/2.8; twilight ISO 800). The "after" frames use
night v1 with the camera program and sensor noise including AE. Each row gives the camera and the noise-stage AE as
model / ISO / f-number / AE gain.

| Case | Before | After |
|---|---|---|
| Princeton EMU (sun -20 deg, 42 % moon at 16 deg) | Black except the windows | Ballast, rails and catenary masts lit by moon, sky glow and lamps. 161 lamps get type priors; the night layer adds 373 site/supplement lamps; 2208 of 7721 rooms lit. Automotive, ISO 4090, f/1.8, AE +0.9 EV (effective ISO 7700); visible high-ISO grain |
| Denver street, eye level (22:30 local, 73 % moon) | Uniform 3000 K lamps, dark facades | Mixed HPS orange and 3000-5000 K white lamps, lit windows, storefront spill. ISO 1130, f/1.8, AE -0.6 EV, clean |
| Denver drone, 144 m | A few lit streets in black | Lamp pools of mixed colour, lit office/residential windows (context share 0.41 at 22:30), light-rail platform and car-park lights. Drone 4/3", ISO 2730, AE +2.4 EV, grainy |
| Denver nadir, 1500 m | Lamp points only | Lamp points and dimly lit road grid. Aerial MF, ISO 5560 to 6400 limit; dark and noisy, as a real nadir frame at 1/30 s is |
| Konza, full moon (49 deg, 0.22 lx) | Pure black at ISO 1600 | Moonlit blue sky over a dark prairie with fence posts. ISO 25600 f/1.8, 1.7 EV under the program target; strong noise |
| Konza, new moon | Pure black | Noise-dominated black: 8 EV under at the ISO 25600 limit, as for a real video camera |
| Konza, rising moon in frame (`konza_moon`) | (none) | Phase-shaped lunar disk, clipped with bloom halo at ISO 25600, moonlit sky gradient |
| Denver civil twilight (sun -3 deg) | Pink-blue twilight, lamps half on | Same scene with lamp colours and lit windows. ISO 180 at 1/30 s, AE -0.7 EV, clean |

Previews are in `$TT_WORK_ROOT\Saved\Runs\_previews\`:
* `night_v1_<case>_before.jpg` and `night_v1_<case>_after.jpg`;
* `night_v1_sheet.jpg` (before | after);
* `rolling_stock_v1_night_emu_night_v1.jpg`;
* `night_v1_ninhbinh_labels_night.jpg`.

**Labels.** The label QA two-wheeler clip (Ninh Binh lane traffic v3, lamp states, signals) was rendered at 21:30 local
with night v1, the camera program and noise (run `20261020T171558_C5752FEF`). `label_qa_v1 --runs` passes all checks
(`reports/night_v1/label_qa_night.json`): coverage, stability, boxes, classes, geometry, motion, masks and render. Noise
goes only to `sensor/rgb`; `images/rgb`, labels and depth are unchanged. The Denver crowd case could not be used: its
prepared crowd file is stale against the re-prepared Denver scene (another workstream).

**Build.** Both targets build: TruthTracksEditor and TruthTracks Win64 Development.


## v1.1 polish (after review of the first sheet)

* **Office towers (`M_GlazingV1`, `tools/author_building_typology_v1.py`).** The curtain-wall glazing used the generic
  residential/office mix (0.41 at 22:30) on uniform 6 m zones, cool through the tinted glass.
  * It now reads a new `MPC_WeatherV1` parameter, `InteriorOfficeFraction`, appended with existing GUIDs kept.
    `author_weather_v1` accepts the appended parameter. Night v1 / weather v2 set it to the office share of the local
    clock: 0.15 at 22:30, 0.7 in the early evening.
  * The lit pattern is clustered like a real late-night tower. Active floors are drawn per tower block (cleaning crews,
    late tenants), and tenant zones of about 9 m are lit within them. Dark floors keep scattered single offices (share/4).
    A 6 % dim corridor / emergency share remains.
  * Light colour is chosen per zone: 35 % 2700 K, 40 % 3500 K, 17 % 4500 K and 8 % 5500 K. Brightness ranges 0.35-1.45x.
  * The glass tint is normalised (transmission about 0.6), so lit rooms are no longer blue.
  * The residential / facade-kit windows (`author_facades_v1`, another workstream) are unchanged; they were already sparse
    and warm.
* **Moon / bloom.** The disk was the right size (0.52 deg, MoonAngularRadius from the ephemeris; 12 px at 35 mm / 1280 px),
  but UE's default bloom (0.675) spread its roughly 16 EV over-exposure into a 60 px blob. Night v1 runs now lerp
  `BloomIntensity` to `NIGHT_BLOOM` = 0.01 with the night factor (conditions `night_bloom_intensity`, native in
  `ApplyEnvironment`). That is closer to a real lens's veiling glare. The clipped moon core is now 12 x 13 px, the true disk, with a faint veil instead of a blob.
* **Camera response.** The night render is exposed 2 EV brighter than the camera (`render_iso` = 4 x ISO), so the 8-bit
  PNG keeps shadow codes; `sensor_noise_v1` scales back with `headroom_ev`.
  * The sensor stage then owns the tone curve: `curve='video'` is a low-light video response, a pure 1/2.2 power from
    black with a soft knee above 0.8. 0.18 maps to 0.46 as before, but x = 0.01 maps to 31/255 instead of 12.
  * The night AE bias is -0.5 EV (dashcam / CCTV practice), and AE meters in camera units.
  * Moonlit landscapes, rail corridors and building faces now read as in real high-gain video. Noise is unchanged in
    physics.
  * `images/rgb` of a `--night-exposure` run is the +2 EV render intermediate; `sensor/rgb` is the camera image.
* **City glow on cloud bases.** The sky light's lower hemisphere carries the city's upward luminance: 3e-3 cd/m² per
  VIIRS nW, mean within 10 km (Denver 0.10 cd/m²). This lights downward-facing surfaces and fog. UE volumetric clouds
  ignore the lower hemisphere, so the clouds V4 material has a `CloudGroundGlow` emission term (docs/CLOUDS_V4.md, V4.2).
  `ApplyEnvironment` feeds it the same warm colour (1, 0.72, 0.45), luminance-normalised and scaled by the upward
  luminance and the night factor; it is zero by day. The source function is 0.8 x L_up, decaying over ~3 mean free
  paths above the layer base. `denver_drone_overcast` before and after:
  `night_v1_denver_drone_overcast_cloudglow_before_after.jpg`.
  * In v1/after2 that view had no visible cloud at all. V4 preset bases were taken as sea level instead of above the
    scene origin (Denver: 600 m ASL, below ground), so the camera sat inside the deck. Fixed in run_dataset_export.

Updated sheet: `night_v1_sheet.jpg` (before | after2). Previews: `night_v1_<case>_after2.jpg`.

## Real-photo references (qualitative, not stored in the repo)

* Lamp colours, HPS vs LED vs mercury: [110213 LED vs Sodium vs Mercury](https://commons.wikimedia.org/wiki/File:110213_LED_vs_Sodium_vs_Mercury.jpg) (public domain).
  Orange HPS pools, white LED, and a dark sky above lit facades.
* Platform lighting: [Łuków station platform by night](https://commons.wikimedia.org/wiki/File:Lukow-train-station-platform-by-night-170716.jpg) (CC BY-SA 4.0).
  Poles every ~15 m give evenly lit platform edges, while the track bed stays dark.
* Downtown Denver at night: [16th Street Mall Piano](https://commons.wikimedia.org/wiki/File:16th_Street_Mall_Piano_in_Denver_(4931683564).jpg) (CC BY 2.0, Paul Sableman)
  and [Denver at night](https://commons.wikimedia.org/wiki/File:Denver_at_night_-_panoramio.jpg) (CC BY 3.0, dreid1987).
* Blue hour: [Law Courts during blue hour, Christchurch](https://commons.wikimedia.org/wiki/File:Law_Courts_during_blue_hour,_Christchurch,_New_Zealand.jpg) (CC BY-SA 4.0).

## Limitations and next steps

* VIIRS radiance saturates at 38 nW in the GIBS colormap product, so city cores are calibrated, not measured. VIIRS DNB
  is blind below about 500 nm and under-weights white LED.
* Cloud-base city glow is a single uniform upward luminance (10 km mean), not a map of the city below each cloud. The
  overcast amplification still affects only the sky dome term, and there is no snow albedo boost of the glow.
* Lamp photometry is a generic cone. There is no IES, and LPS and mercury are approximated by blackbody colour.
* The civil clock is an approximation, not a time-zone database.
* The camera program is a scene-average prior. The sensor-stage AE corrects within ±3 EV, but light the render clipped
  cannot be recovered, and a 1/30 s video camera with no frame stacking stays dark at new moon.
* The UE filmic toe crushes very dark tones (the sky glow sits about 4-5 EV below key), so night skies read darker than
  in phone photos, which tone-map shadows up.
* Noise has no demosaic, ISP denoise, sharpening or compression. Its inverse tone curve starts from 8-bit PNG.
* The moon disk has no maria texture and no earthshine beyond a tiny floor, and the stellar sensor PSF is not modelled.
* Interactive demo mode keeps its histogram eye adaptation. Night v1 inputs are applied by the export tool, not the UI.
