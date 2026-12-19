# Hull based ship waves and coordinated aircraft turns

The optional **Hull-based ship waves** control replaces the legacy ship oscillator
with an external, steady linear heave/roll/pitch calculation. The default remains
the earlier appearance response. The new solver does not run inside Unreal.

`export_hydrodynamic_hulls.py` extracts a closed connected hull from each verified
original fleet FBX, without rewriting it. The surface is refined using shared
canonical edge subdivisions; coplanar convex triangle pairs can become quadrangle
panels. A regression covers a cargo spacing that previously broke connectivity.
Capytaine 3.0.0 calculates added mass, radiation damping and diffraction plus
Froude–Krylov excitation. An internal lid reduces irregular-frequency errors.
Capytaine 3 uses Apache 2.0; exact Windows wheel hashes and the license are retained
in `data/dynamics/seakeeping_backend.json` and
`tools/requirements-seakeeping.lock.txt`.
[Upstream license](https://capytaine.org/stable/),
[hydrostatics](https://capytaine.org/stable/user_manual/hydrostatics.html),
[problem conventions](https://capytaine.org/stable/user_manual/problem_setup.html).

The response solves `[-omega_e² (M+A) - i omega_e (B+D) + C] Q = F` for each of
the renderer's two incident waves. Its phase uses the same east/north directions,
wavelengths, gravity and simulation clock as coastal water. The authored mesh
rotates about the scenario CG rather than incorrectly pivoting about the waterline
reference. Displacement mass comes from the actual submerged hull and is also
passed to the planar Clarke83 adapter.

Numerical acceptance requires increased resolution, panel radius below one eighth
of both incident and encounter wavelengths, and either 5% relative response change
or 1 mm absolute change per metre of incident amplitude. The comparison converts
roll/pitch into half-beam/half-length edge displacement. The absolute criterion is
material for the cargo short-wave case: its relative change is about 22%, but the
change at the actual 3.5 cm incident amplitude is about 0.031 mm. This is numerical
consistency, not measured vessel accuracy.

Preparations are capped at 20,000 wet plus lid panels, 16 solver threads and three
degrees of freedom. Unsupported or unconverged cases fail instead of silently
substituting the old response. Coefficient caching is bounded to 256 small records.
Some cargo headings in short waves can exceed the panel budget; this feature is
experimental and is not yet a globally accepted seakeeping model.

The hull shape determines buoyancy and restoring coefficients. Loading, CG height,
roll/pitch inertias and viscous roll damping remain explicit scenario priors.
The model assumes small waves, deep water and constant heading/speed. Wave-induced
surge/sway/yaw are constrained. It does not include nonlinear slamming, breaking
waves, shallow-water transformation, currents, manoeuvring coupling or structural
deformation. Existing optical wakes do not exert forces on the hull or water.

The route requires a 1 m vertical-motion reserve in addition to the existing 1 m
under-keel reserve. Every sampled rotated hull is checked against the motion
allowance and its conservative navigable corridor. This does not establish the
accuracy of historical bathymetry or navigation safety.

Recordings preserve the hull JSON, coefficient matrices, preceding refinement,
loading priors, source hashes and a compact tide/origin environment. The environment
is about 49 KB for the Alki benchmark, avoiding a duplicate 89 MB scene pack.
Unreal rejects changed hull/environment hashes, wrong model bindings, underresolved
records and failed convergence. The independent dataset checker re-solves force
balance and reconstructs phase, CG pivot and keel motion from the preserved inputs.
Native mesh poses and per-shutter material parameters are checked separately.

```powershell
.venv/Scripts/python.exe tools/prepare_fleet.py --scene data/scenes/online_alki.json --output Saved/Diagnostics/example_bem --ships 1 --aircraft 0 --duration 10 --seakeeping bem_linear
```

The location is an input to the ordinary pipeline; neither hull calculation nor
camera generation contains an Alki or Denver scene branch.

## Aircraft control correction

The long-wing UAV prior now selects `coordinated_body_rates_v2`. Sustained-turn
testing exposed a body-rate/heading-rate error and bank/sideslip projection bias
that a completed heading-step test did not reveal. The controller transforms
coordinated heading rate into body p/q/r, accounts for bank and sideslip in the
vertical wind-axis projection, applies turn-rate trim, corrects rudder sideslip
feedback and uses a bounded altitude integral with anti-windup.

At 500 m and 120 m/s, the sustained-turn altitude error falls from 12.45 m to
0.125 m, turn-rate disagreement from 9.06% to 1.61%, and sideslip to about 0.006°.
Additional cases at 10,000 m/150 m/s and 16,764 m/172.34 m/s pass the recorded
envelope/control checks. The original light-aircraft/default fleet binary remains
byte-for-byte identical to the earlier baseline. The UAV's mass, inertia,
aerodynamics and propulsion are still uncalibrated priors, not manufacturer truth.
[JSBSim reference frames](https://jsbsim-team.github.io/jsbsim-reference-manual/user/concepts/frames-of-reference/).

These changes do not establish worldwide photorealism, realistic port/airspace
operations, takeoff/landing, turbulence or sensor radiometric accuracy.
