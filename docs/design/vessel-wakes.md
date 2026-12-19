# Vessel wake prototype

Ships now drive shared coastal-water wake parameters from their actual scene
components, horizontal replay speed, length, beam and draft. Native Water tiles,
runtime water and surrounding water use the same original shader kernel. The
main controls include **Ship wakes · experimental optical model**. Clearing it
sets the active source count to zero. Dataset controls remain locked during a run.

This is an optical approximation. It adds normal slopes, unresolved slope energy
and a centreline foam/wash appearance. It does not displace the water mesh or
apply forces to ships. The existing planar Clarke83 motion and appearance-only
heave/roll/pitch response remain unchanged. No measured hull pressure, propulsor
geometry, aeration or manufacturer performance is claimed.

## Model and limits

The two stationary gravity-wave branches use the deep-water relationship
`sqrt(g*k) = U*k*cos(theta)`. Their ray geometry has the Kelvin outer angle of
about 19.47 degrees. The pressure footprint, strength, finite caustic cap, foam,
fade distances and 600 m trail limit are uncalibrated priors. The mathematical
reference is [Darmon, Benzaquen and Raphaël](https://arxiv.org/abs/1309.6751), with
finite-source context from [Moisy and Rabaud](https://arxiv.org/abs/1404.2049).
The implementation is original project code, not copied research software.

There are at most 32 sources and two stationary branches per source. Fixed
source indexing avoids dynamic local-array indexing; a zero-source path skips
the field. Screen-space footprint filtering reduces unresolved wave/noise detail.
The new shared water packages total 120,679 bytes. This is not a benchmark of
32 simultaneously visible ships or a claim of performance on other GPUs.

The field assumes steady pre-existing transit. It has no trajectory-history
advection, turn response, ocean currents, shallow-water transformation, shore
occlusion or wave-force coupling. It can extend beyond the verified vessel route.
It renders on the available water geometry, which does not establish physically
correct propagation around land. These limits remain work toward the full goal.

## Actual engine evidence

Saved material graphs are read back through Unreal's material API. The recorded
spec retains the exact kernel text, its hash, material package hashes and scope.
Each RGB shutter sample reads the actual submitted material source/count/clock
parameters. An independent checker compares those values with the preserved
fleet clip within float32 parameter precision. These are submitted parameters,
not GPU fluid-force or radiometric measurements.

Matched wake-on/off captures use the same camera, UTC, fleet and shutter samples.
Their tracks must be byte-identical. Both native and runtime water must show a
change in the projected stern corridor. A separate zero-source comparison uses
the previous water material. A three-recording check exercises ships, no ships,
then the same ships again. Seven changed-export controls cover count, clock,
position, identity, duplicate/missing samples and a changed kernel snapshot.

A live stopped-preview check reproduced a roughly 30 m error after a water
refresh evaluated time zero while the ship remained at its final position.
Binding source position/heading to the actual ship component fixes that case.
The before/after reports retain the failed observation and the corrected result.

The observed dark water band is also present in the matched wake-off capture.
Its cause remains unconfirmed; shadow, underwater occlusion and mesh/shading
effects have not been isolated. This observation is recorded for follow-up,
not accepted as photorealistic water.

Evidence: `reports/vessel_wake_acceptance.json`,
`reports/vessel_wake_materials.json`, `reports/vessel_wake_matched_control.json`,
`reports/vessel_wake_stopped_before.json` and
`reports/vessel_wake_stopped_after.json`. The final progress checkpoint collects
the current build, source and render identities. Original water packages and
geographic inputs are preserved. No paid dependency or asset was added.

For a matched control, `tools/run_dataset_export.py` supports
`--no-ship-wakes`. `--legacy-vessel-water` selects the previous coastal material
and disables wakes. `--wake-reset-test --repeat 3` is a diagnostic requiring
ships, zero aircraft and zero cars; it is not a location-specific generation rule.
