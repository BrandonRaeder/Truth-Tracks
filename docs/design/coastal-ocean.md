# Coastal water: repetition diagnosis and next implementation

## Coupled spectral water and storm controls, October 17

The optional spectral coastal surface now accepts matched pressure-driven
Workboat and CargoShip clips. The same deterministic four-band deep-water
JONSWAP realization supplies rendered heights/slopes and instantaneous wetted
hull pressure. The native coastal controls offer Calm, Moderate and Storm
presets, editable wind, direction, fetch, grid and seed, plus optical foam and
fine-detail controls. Apply is disabled during preparation or recording.
Changing forcing invalidates stale ship clips; changing optical detail retains
matching motion. Inland lake and wetland models remain separate.

This is an incident-pressure response approximation, not measured vessel
identification. Heave, roll and pitch respond to pressure; planar motion uses
the existing constrained manoeuvring model. Loading, inertia, added mass and
damping remain scenario priors. Diffraction, radiation memory, breaking-wave
forces, slamming, currents and shallow-water transformation are absent. Only
the two verified hulls support this mode; a visual model alone is insufficient.

The prepared moderate workboat and storm cargo clips each contain 3.05 seconds
at 120 Hz after warmup. Independent subdivision, wet clipping and pressure
quadrature agree with the saved loads to normalized maximum errors of
0.0001483 and 0.0000254 respectively at the selected probes. This checks
numerical consistency, not real-vessel accuracy or long-duration stability.
The runtime verifies the exact scene, hull, environment, forcing, source hashes,
force history and camera/shutter submission records.

Whitecaps, thin surface bubble films and capillary ripples are deterministic
optical approximations. They do not add breaking forces or submerged bubbles.
Existing Kelvin/propwash wakes are composed into the spectral material. The
native seven-case capture batch includes calm, moderate, storm, low/wide views,
foam off, reflection diagnostics and three consecutive recording resets.
See `reports/storm_water_capture_batch.json`,
`reports/spectral_pressure_workboat_independent.json` and
`reports/spectral_pressure_cargo_independent.json` for their scoped evidence.

The regular fine checkerboard reported in the water has a demonstrated shader
mechanism: subtracting squared interpolated slopes from interpolated slope
moments creates variance inside every resolved FFT cell. At the actual moderate
and storm settings, that term alone changes base roughness from 0.08 at lattice
nodes to about 0.18 at typical cell centres. This is interpolation variance,
not evidence that the physical FFT field is wrong. The correction separates
variance stored within each unresolved mip footprint from interpolation of
resolved mean slopes. Optical ripple filtering must also suppress frequencies
above the pixel sampling limit. A remaining crosshatch in the exposed cargo
view traced to the sparse eight-wave optical bank. Each of its eight frequency
bands now has four irregular wind-spread directions and phase offsets, with
amplitudes normalized to preserve expected slope power. It retains the same
native dispersion phases and adds no physical displacement or ship force.
The final matched Cargo foam-on/off and Workboat wide first/final views no
longer show the original regular crossed lattice in the inspected foreground.
All 30 physical input/state files across those three cases remain byte-identical
to their original baselines. This is scoped visual acceptance of the reported
pattern, not a claim about every camera, sea state or optical calibration.
The analysis is preserved in `reports/ocean_interpolation_variance_analysis.json`;
the final comparison is `reports/screenshots/water_checkerboard_before_after.png`.

The spectral path is still optional. Distant core/context transitions,
near-hull reflection artifacts, optical calibration and more realistic ship
assets remain unfinished. There is no photorealism acceptance claim.

## Adaptive coastal geometry, October 15

The runtime spectral-water surface now uses the same conforming subdivision
core as inland lakes. It refines within 128 m of the camera, adds at most
600,000 triangles, rebuilds asynchronously after 4 m of camera movement, and
freezes the topology at the recording camera. Cancelled workers retain only
immutable mesh inputs; scene switches release the old components independently.
The bounds include the spectral material's 20 m displacement envelope.
This applies to the experimental core runtime spectral mesh; native Water tiles,
far context and the default ship-compatible water retain their existing models.

The matched low-camera fixture grows from 316,053 to 605,394 triangles, while
the overview retains 316,053. Independent per-parent triangle-area accounting
on the real coastal mesh differs by at most 5.69e-14 square metres. Actual
uploaded component vertices, indices and quantized shoreline fade are read back
before export. The manifest stores the selected camera, counts, budget state
and readback errors. This verifies the uploaded base mesh, not GPU-displaced
vertices or resolved short-wave geometry.

`reports/coastal_detail_checkpoint.json` records both builds, 521 Python tests,
the shared mesh's island/conformity/cancellation checks, 16 RGB frames with 128
shutter samples, and four live coast/lake/coast/suburb switches. The Melakwa
regression retains its separate inland-water spectrum. Reproduce the complete
batch with `tools/run_coastal_detail_batch.py`; `--start` resumes an interrupted
stage without rerunning completed builds or tests. `--coastal-detail-off` on
the export runner retains the coarse mesh as a diagnostic control.

The geometry comparison improves the sampled wave shape but **does not remove
the dark reflection patches**. That result rejects insufficient tessellation as
the sole explanation. The regular bands in default coastal water are also not
fixed by this change: the spectral replacement is still opt-in while ship
response and reflection handling remain unfinished. No photorealism acceptance.

## Full response checks and rejected frequency bank, October 15

`reports/full_spectral_bem_checkpoint.json` records five selected full six-DOF
linear diffraction/radiation conditions, two with negative encounter frequency,
and three exact compressed-operator comparisons. The original moving-frame
incident fields satisfy the free-surface kinematic and dynamic conditions;
negative encounter responses are conjugated back to the world spectrum's phase.
The installed Capytaine helper disagreed with those conditions on the tested
negative branch. Its installed source is untouched: the original adapter supplies
its independently checked incident boundary velocities and pressure.

The six-row pressure-force operator stores `P K^-1` rather than a full dense
inverse or a new solve for every incident direction. At a fixed frequency and
mesh it agrees with direct full BEM responses to about 1e-15 in the tested cases.
That compression accuracy does not establish physical mesh accuracy or justify
interpolation across frequencies. The scoped MIT marine grant now includes the
original moving-field, full-response and compressed-operator adapters. External
Apache-2.0 Capytaine and other dependencies retain their terms.

The first 0.35 m workboat frequency bank exceeded its 160-node refinement limit,
with 319 completed exact operator samples retained only for diagnosis. A fresh
spatial check found a 129.7% change in the scaled complex motion vector near
encounter angular frequency 4.209375 rad/s, U=3 m/s and direction 120 degrees.
The finer 0.25 m and 0.20 m meshes agree within 0.213% there; a 3 rad/s control
changes by 0.338% between 0.35 m and 0.25 m. These are selected numerical checks,
not an empirical vessel validation. The coarse bank is rejected, and increasing
its interpolation budget would not repair that physical discretization error.

All 498 unit tests pass. No new complete-spectrum ship model is enabled in the
demo. The replacement needs spatially refined response coefficients before
frequency/direction interpolation, quantified short-wave response error,
near-zero encounter/controller limits and matching native trajectory provenance.
Cargo generalization, navigation, resistance/propulsion, nonlinear waves and
measured loading remain open. Existing demo hulls, fleet defaults and legacy
water material packages are preserved.

## Ship force foundation and model gap, October 15

`reports/ship_force_core_checkpoint.json` records original force/dynamics work
without promoting the experimental ship model. The standalone CPU marine core
has a scoped MIT grant in `data/dynamics/licenses/original_marine_code.json`;
Unreal, geographic data, assets and external dependencies retain separate terms.

The new hull integrator clips the actual authored triangles at the water plane
and integrates pressure forces and moments about scenario CG. Linear pressure
and degree-two moment quadrature reproduce analytic box buoyancy and waterplane
stiffness. Independent Capytaine Gauss-Legendre calculations agree for both actual
hulls, including tilted poses. Default centroid quadrature was insufficient for
the coarse reference's second moments; it is not used to bless the new forces.

Original deep-water Airy pressure and particle velocities use the same Fourier
realization as the centred spectral surface. Travelling and counter-propagating
wave tests, independent NumPy/direct sums, surface kinematics and native query
bounds pass. Spatial, vertical and temporal interpolation remain approximations:
numerical agreement between implementations does not establish exact continuous
wave pressure at every point. The particle-velocity time phase is tested separately
from height slopes.

Full six-DOF rigid/body-frame integration includes the coupled inertia momentum
terms. Infinite-frequency, zero-speed added mass is computed externally with
Apache-2.0 Capytaine and checked for refinement, reciprocity and positivity on
both hulls. Mass distribution, damping, drag and idealized surge/yaw control
remain unmeasured priors. In calm-water tests the conservative system retains
energy, smaller timesteps agree, and passive damping removes energy. Six
four-second broad-spectrum motion cases and four mesh/time/field-clock comparisons
also pass. These are standalone physics diagnostics, not mapped/replayed ship
exports. The original fleet and default water are preserved.

### The incident-only model is not accepted as realistic

The assembled diagnostic uses instantaneous-geometry incident-wave pressure,
exact plane hydrostatics, constant infinite-frequency inertia and drag/damping
priors. It omits diffraction and radiation memory. Small-wave time integration
agrees with a separate frequency solve of that same approximation, but a refined
full six-DOF BEM comparison exposes a large physical model gap. For two selected
zero-forward-speed workboat cases, the scaled complex response differences are
about 1.02 and 1.43 relative to the full reference. These include amplitude and
phase across the six motions; they are not percentages for each individual DOF.
Reference mesh changes are approximately 0.26% and 1.38%, respectively.

Therefore the incident-only model remains a diagnostic. Numerical self-consistency
and plausible-looking buoyancy do not justify calling it full hydrodynamic
fidelity. The next implementation needs frequency/direction-dependent diffraction
and radiation response with supported forward-speed/encounter-frequency handling.
The force and rigid-body foundation can support that work rather than replacing
it with appearance-only wave following.

A separate forward-speed probe verifies equal radiation matrices at the same
positive encounter frequency and speed for four incoming absolute-frequency/
direction branches. This supports operator reuse when constructing tables.
It does not validate excitation, interpolation, negative/near-zero encounter
behavior or a complete spectrum. The high-absolute-frequency branch's generic
panel-resolution warning is retained in the log; no short-wave excitation claim
is made from the radiation-only probe. Independently verify moving-frame Airy
kinematics and response phase on the negative encounter branch before using it.
[Capytaine problem definitions](https://capytaine.org/v3.0.0/user_manual/problem_setup.html),
[Fossen's marine craft equations](https://www.fossen.biz/html/marineCraftModel.html).

Both UE targets still build and 493 tests pass. Matching native ship replay,
tide/datum/clearance provenance, fuller navigation/propulsion, visual wakes and
the reflection defect remain open. Photorealism and the complete project goal
are not accepted by this checkpoint.

## Centred world sampling, October 15

`reports/ocean_spatial_checkpoint.json` supersedes the first spectral prototype's
spatial lookup. FFT node `(i,j)` represents ENU `(i*L/N,j*L/N)`, but hardware
texture centres are at `(i+0.5)/N`. The original material used `position/L`
without that correction, producing a different half-cell phase offset in every
cascade. The new original `TruthOceanSampling.ush` helper supplies the same
centred UV rule to the material and the GPU query diagnostic. Export manifests
now identify `truthtracks_deep_water_jonswap_fft_v2` and its spatial convention.

Nine actual GPU query cases cover grids 64/128/256, negative/wrapped/off-grid
positions, phase-block boundaries, a near-day clock, an alternate wind direction
and seed, calm water, and the old UV rule as a negative control: 1,422 queries.
The uncentred control differs from the intended sampled height by up to 0.1278 m.
The centred lookup agrees with the independent CPU bilinear field within
0.000479 m in these cases. Hardware texture interpolation has finite subtexel
precision; the result is not a claim of bit-identical CPU/GPU interpolation.

That agreement is **not** the total physical surface error. A separate direct
Fourier evaluation at 16 points per case finds up to 0.0184 m difference from
the bilinear field. The actual displaced mesh adds its own tessellation and seam
approximation, which these point queries do not measure. Analytic slopes are
interpolated separately; they are not the exact derivatives of the piecewise
bilinear height function. Preserve those distinctions when coupling ship forces
or interpreting image ground truth.

The standalone original C++ query process uses the same deterministic spectrum
without linking Unreal. Its Python wrapper verifies source/binary hashes and
bounds each request. Five malformed native queries are rejected. A 120 Hz batch
along an existing ten-second workboat route evaluates 6,035 surface probes in
6.78 seconds on this machine, recorded in `reports/ocean_ship_query_benchmark.json`.
This is an offline sampling benchmark, not an interactive frame-time promise or
a new ship-response clip. The default scenario assigns about 28.6% of its
represented wave variance to wavelengths below 9 m; the earlier two-wave BEM
response cannot simply be attached to it. That variance fraction does not imply
the same fraction of vessel force or response.

Both UE targets build, 483 tests pass, and four new native/runtime overview/low
RGB exports pass: 16 frames, 128 shutter samples and 256 actual texture-binding
records. Aircraft trajectories, water levels and other matched state files are
byte-identical to their first-prototype counterparts. The existing four default
coastal materials remain unchanged. Dark reflection patches are still visible
in the new low captures. Matching ship forces/response and water-aware rendering
remain open; the prototype is not promoted to the main UI or accepted as
photorealistic. The earlier compute and reflection evidence follows below.

## Original spectral prototype, October 15

`reports/spectral_ocean_checkpoint.json` records a working experimental replacement
for the sparse coastal wave field. The original `Plugins/TruthOcean` component has
an MIT license and uses public Unreal RHI/RenderCore interfaces. No candidate
plugin source was copied. It generates four deterministic directional JONSWAP
cascades with periods of 47.3, 211.7, 947.9 and 4273.1 metres. Height and analytic
slopes come from the same Fourier coefficients; mip levels retain squared slopes
so unresolved normal variation contributes to roughness.

The current scene uses a scenario wind of 5 m/s at 10 metres, 20 km fetch and
seed 42, rather than measured weather. At grid 128 the represented expected
significant height is 0.4684 m and the realized modal-energy height is 0.4993 m.
The large cascades carry negligible energy in this particular small-sea scenario;
their presence does not imply visible swell. There is no horizontal chop,
capillary tail, shallow-water transformation, breaking or current model yet.

Independent NumPy FFT and direct Fourier sums verify the original CPU transform
at grids 64, 128 and 256. Seven actual D3D GPU readbacks include the 32-second
phase-block boundary and clocks near one hour and one day. The largest channel
error is 4.14e-6; height is in metres and slopes are dimensionless, so this is not
a single uniform physical error unit. All 32 actual mip levels pass averaging
checks. Four mipmapped float32 RGBA output textures occupy 1,398,080 bytes at grid
128, excluding the initial spectrum, temporary FFT resources and other renderer
costs. GPU frame-time profiling remains open. No stored ocean movie is required.

Both UE targets build and 482 tests pass. Eight real RGB exports cover native
and runtime water, overview and low cameras, and reflection controls: 32 frames,
256 shutter samples and 512 actual material-binding records. The shader's
submitted clock is checked at each shutter sample; separate GPU fixtures verify
computed texels. The exports do not read back every GPU texel per image sample.
Saved material graphs are independently inspected. Native refusal of a legacy
two-wave ship clip and six altered-record controls are also checked.

### Remaining reflection defect

Low views still contain small dark patches among wave faces. Five sampled
locations have chart-backed seabed approximately 54–56 metres below the surface,
and both water mesh types show the patches. A matched sky/capture-only reflection
control removes them, while disabling Lumen screen traces, also disabling SSR,
and forcing water SSR leave them present. The final view records confirm the
requested console settings; they are not a GPU pass-selection capture. The
reflection path is implicated, but the precise geometry/normal/reflection
interaction is not yet resolved.

Epic documents WPO limitations in software Lumen tracing and mirror-only Lumen
reflections for Single Layer Water. Those are relevant constraints, not proof
that one of them alone causes this defect. Water-aware reflection handling and
geometry/normal filtering need further work. The sky-only diagnostic omits
nearby scene reflections and is **not** the accepted solution.
[Lumen technical details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine),
[Lumen reflections](https://dev.epicgames.com/documentation/unreal-engine/lumen-global-illumination-and-reflections-in-unreal-engine).

### Use and promotion limits

`tools/run_dataset_export.py --spectral-ocean` opts into the prototype for a scene
with a resolved coast. It requires zero ships until matching spectral response
is implemented; aircraft and scenery captures are supported. The core inland
water model is retained when no resolved coast exists. Coastal/inland separation
in far context still needs improvement. There are no location-name branches.

The new materials are separate variants. The existing four coastal materials,
original hulls, flight profiles and matched aircraft trajectory/water-level
records remain unchanged. The main UI and default two-wave ship system have not
been switched to the experimental ocean. Photorealism is **not accepted**.
Next priorities are off-grid ENU sampling (including texel centres and periodic
wrapping), coherent ship forcing and robust reflections, followed by
regional near-ground scenery and the broader biome/fleet/sensor acceptance work.

The earlier diagnosis and requirements below remain useful background; the
spectral compute portion is now implemented as described above.

The repeated diagonal bands in the current Alki overview come primarily from
the two globally coherent 24 m and 9 m wave-normal terms. Matched real UE 5.8.3
captures isolate that cause in both runtime-mesh and native-terrain scenes.
This checkpoint diagnoses the problem; it does not claim an improved or
photorealistic ocean. The default surface retains its wave normals.

## Evidence

Four matched exports contain 16 RGB frames, 128 shutter samples and 256 actual
material-parameter readbacks. Each terrain mode has a normal-on baseline and a
normal-off control. Camera, lighting, exposure, trajectory and water-level inputs
are held fixed. The diagnostic changes resolved macro normals only; saved-graph
inspection confirms unchanged displacement and roughness-variance equations.
Fine optical ripples and the original vessel-wake kernel remain active.

For both pairs, `tracks.csv`, `fleet.bin`, `fleet_poses.csv`,
`image_replay_audit.csv`, `image_samples.csv` and `water_levels.csv` are byte
identical. Five altered native-record controls are rejected: changed normal
scale, changed clock, missing readback, duplicate readback, and a control falsely
marked physically consistent.

| Implementation | Baseline water high-pass RMS | Normal-off control | Foreground mean RGB change |
| --- | ---: | ---: | ---: |
| Runtime terrain | 1.19076 | 0.33883 | 0.03412 |
| Native terrain | 1.19076 | 0.33885 | 0.03423 |

Values use 0–255 PNG channels. RMS is luminance minus a Gaussian blur of sigma
4 pixels, measured in a documented water-only crop of this benchmark view.
This is an image-structure diagnostic, not a radiometric or realism score.
The roughly 72% contrast reduction identifies the dominant stripe source.
The remaining control surface looks overly smooth and its normals disagree
with the displaced geometry, so it is deliberately not a replacement ocean.

The new default baseline differs from the previous matching capture by a mean
0.00725 RGB levels; the 99th-percentile difference is zero, with isolated larger
pixel differences. It is not byte-identical imagery. No default smoothing fix
has been enabled on the strength of that comparison.

`reports/coastal_optical_evidence.json` contains the runs, measurements and
rejections. `reports/coastal_optical_materials.json` contains actual graph and
package hashes. The raw-render comparison is
`Saved/Diagnostics/coastal_optical_controls.jpg`.

## Scope and compatibility

Both UE targets build. All 475 tests pass, including controls that reject bad
native optical readbacks. A separate two-frame Melakwa recording verifies its
two core inland-water bodies still export successfully. That regression also
identifies an existing architectural limitation: a far context-water layer uses
the shared coastal material even in this inland scene. It is retained at its
normal default and is not claimed to be a calibrated lake surface.

The four updated coastal material packages grew from 157,795 to 160,540 bytes
in total. The coastal displacement phases/amplitudes, original hull FBXs, flight
profile library and previously verified default fleet binary remain unchanged.
This keeps the existing experimental two-wave seakeeping evidence applicable
to that two-wave forcing model, without claiming it represents a broad sea.

`--coastal-optical-audit` requests actual material readbacks at exported shutter
samples. `--coastal-macro-slopes-off` enables the explicitly labeled diagnostic;
it is not exposed as a realism setting in the main UI. The export manifest
records its actual state and distinguishes it from the default surface.
These controls require one complete RGB recording. They are verification tools,
not location-specific generation rules.

## Required ocean replacement

The next implementation needs a directional spectrum with many independent
phases, shared displacement/normal derivatives, and multiple spatial scales.
The surface and ship-forcing representation must agree in coordinates, units,
phase, simulation time and vertical datum. Geometry LOD and pixel-footprint
filtering should retain unresolved slope variance without recreating repetition.

Published ocean-rendering research describes combining independent spectral
realizations at distinct scales to reduce visible tiling and reconstructing
normals from the same underlying wave data across LODs. It also distinguishes
linear height fields from near-field nonlinear effects. This supports a spectral
replacement, rather than deleting resolved normal detail. It does not establish
that any particular plugin is already correct for TruthTracks.
[Tessendorf, Gao and Reinhardt, 2023](https://jtessen.people.clemson.edu/reports/papers_files/normalmap_eg.pdf).

Before replacing the current default, verify:

1. Spectral normalization, directional spreading, dispersion, conjugate symmetry,
   analytic slopes and energy partition across scales against an independent CPU
   reference. Deterministic seeds and explicit shutter time must reproduce the
   same surface; engine wall time is insufficient.
2. Near and distant rendering, horizon transitions, temporal aliasing, grazing
   reflections and exposure with matched captures. Smoothness alone is not an
   acceptance criterion.
3. Core ocean, coastal context, lakes and wetlands use appropriate forcing and
   water levels. A coastline preset or a shared material must not turn an alpine
   lake into an ocean. Bathymetry/data uncertainty must remain explicit.
4. Ship response uses the actual supported spectrum and geometry. Linear BEM
   response must retain coefficient/refinement/phase/clearance evidence, or reject
   unsupported conditions. A denser visual spectrum cannot silently leave ships
   responding to only the previous two components.
5. Runtime memory, GPU cost, cache bounds and standalone packaging remain viable.
   Generated waves need small parameters and compute resources, not a stored
   ocean movie or a global asset download.

## Pinned source candidates under review

Primary source/license records are retained privately under `Saved/Research/ocean`;
`reports/coastal_ocean_source_candidates.json` records revisions and hashes.
No candidate plugin has been installed or copied into the runtime module.

| Candidate | Observed basis | Remaining checks |
| --- | --- | --- |
| Bjørn Troldahl Unreal iFFT example, revision `1bc517a55ecb66aff9803ff64ec5ace406fe249f` | Root MIT grant; UE 5.3 example; C++/ISPC FFT, cascades and buoyancy sampling | UE 5.8.3 API/performance compatibility, spectrum/scale normalization, source exceptions and CPU cost. Its engine-template notices must not be relabeled MIT. |
| gasgiant Ocean-URP, revision `47db0cdd15ae12334a73c82735666bcbd1c48476` | Root MIT grant; Unity compute-shader spectrum/FFT implementation | GPU kernel dependencies, spectrum/cascade energy math, author notices, UE RDG adaptation and exact-time operation. It is not a drop-in Unreal plugin. |
| GX-EncinoWaves, revision `38a4aafb76feecf82cceea45a74ec47d4621268d` | Root Apache-2.0 grant; Unity compute FFT/spectrum reference | Component notices, age, GPU/data layout and physical normalization; not UE-compatible without adaptation. |

[Unreal iFFT source](https://github.com/BjoernTroldahl/Unreal-iFFT-Ocean-Simulation),
[Ocean-URP source](https://github.com/gasgiant/Ocean-URP),
[GX-EncinoWaves source](https://github.com/speps/GX-EncinoWaves).

The current direction is an Unreal-native spectral component with an independent
CPU reference and bounded ship integration. These repositories are candidates
for specific licensed algorithms or comparison, not a reason to import an
unverified simulation wholesale. Any reused code must retain its required notices.
