# TruthTracks 1.1

A stable baseline to save and build on: scene generation is about 3-4x faster than at the start of the speed work with
identical output, the demo can move anywhere by GPS coordinates with a progress view, and the improvement list
(docs/FIDELITY_NEXT_2026-10-26.md + items found on 2026-10-26) is mostly done. Item numbers below follow that list.

## Scene generation speed (output-identical)
- Dependency-graph builds with speculative warm-ups, persistent range cache, exact parallel inpainting / filters /
  context structures / vegetation cells, local OSM extracts (Geofabrik) instead of Overpass, token-based imagery signing.
- Littleton cold build: 637 s best run, 710.8 s on the v1.1 release commit (from ~40 min at the start); see
  $TT_WORK_ROOT/Saved/Runs/_speedlog.
- Robustness: smoke gate (tools/smoke_gate_v1.py) before benchmarks; plain Python exit with read-ahead cancellation;
  benchmark snapshots isolated; gateway errors retried in place; hopeless distant rings fail fast (Peru 930 -> 489 s).

## Demo
- Go to GPS coordinates (Demo tab field / button / Enter; Scene tab button), Update scene here, Random location: the
  current scene is unloaded and a full-screen loading view shows step, progress (weighted by typical step times),
  elapsed / remaining time, Cancel, and on failure Back / Retry. Builds use the Scene tab radius.
- "Remove photographed vehicles from imagery (slower)" toggle, off by default (saved). Surrounding-ring vehicle
  removal is off by default everywhere (--deghost all to enable).
- The Denver regional imagery index has a 30 s budget, an area cache and is skipped outside its coverage.

## Improvement list
| # | item | state |
|---|---|---|
| 23 | ground: materials only, imagery colour at ~native resolution | done: no raw-photo blend / distance switch, tint at imagery spacing (>= 0.3 m), luminance-only scan detail (_previews/v11_23_*) |
| 24 | Hoh 10 km ring (DEM holes) | done: holes filled from Copernicus GLO-30, recorded |
| 25 | Peru 4 km fast-fail | done: 35 s instead of ~4 min |
| 26 | multi-core core de-ghost | partial / limit: acceptance loop is sequential by design |
| 27 | Denver index outside coverage | done |
| 1 | de-ghost v4 rollout to 56 scenes | dropped |
| 2 | industrial jetties as marinas | done (Botlek sailing hulls at jetties 121 -> 49) |
| 3 | barge / tanker assets | limit: no licence-clean assets found |
| 4 | tanker-fill streaks | done (_previews/v11_04_*) |
| 5 | stall lines in lot fills | limit: needs line redraw from row geometry |
| 6 | traffic queue fills | done (_previews/v11_06_*) |
| 7 | deep-shadow recall | limit: needs a human hand-check |
| 8 | lot contents | done by mapped context (bus / truck / apron) |
| 9 | aircraft on taxiways | done |
| 10 | shrub leaf drop | limit: needs winter material or bare-twig asset |
| 11 | forb seasons | done (celandine, nettle authored) |
| 12 | other climates | done: Nairobi / Queenstown / Yellowknife checked with render --seasons |
| 13 | snow | done (snow cover); lake ice not modelled |
| 14 | young fir tint | done (canopy leaf tint on saplings) |
| 15 | lumen under canopy | done: cover averaged over 30 m (no stepwise frame brightness) |
| 16 | two-sided distance fields | kept (no measured cost) |
| 17 | lichen / moss meshes | limit: needs new procedural geometry |
| 18 | ground layer in context ring | not done: frame-rate cost |
| 19 | liveries | done: nacelle colours; wordmarks / registrations open |
| 20 | GA / helicopter liveries | done (white paint zones) |
| 21 | weakest road vehicles | retired from every mix; replacements open |
| 22 | regional fleets | docs/vehicle_mix_regions_v1.md |

## Ground colour independent of view (after first tag, 2026-10-27)
- The eye-level forest-floor switch (brown litter colour within 80-200 m when not looking down) is gone: the imagery
  colour holds at every distance and angle. Tint evidence excludes tree crowns (canopy height, WorldCover trees, plants
  on forest floor / bare ground); ground under crowns takes the same class's gap colour; chroma noise is smoothed (~2 m)
  and bounded per class to its clean imagery range (no pastel blotches). Sweep 4 headings x 3 pitches x 3 distances:
  ground chroma p90 deviation 0.023 Melakwa, 0.014 Colorado Springs (_previews/v11b_sweep_*_sheet.jpg).
- Limits: a few lone dark conifers on scree are not detected as crowns and leave small dark spots.

## Smooth shorelines (2026-10-27)
- The pale stair-stepped band along lake shores is gone. Cause: the v4 wet-sediment overlay under shallow water was a
  1 m quad grid kept only where all four corners were 5 cm..2.5 m deep, so the dry bank showed pale between its staircase
  edge and the waterline. With GroundClassV3 the overlay is off and the ground shader colours the bed itself from the
  mapped (smooth) shoreline: the neighbouring ground's brightness, mostly neutral, darkened as wet sediment, one fixed
  share of the photographed water colour at every distance (the footprint-driven sediment / photo switch is gone).
- Shaped-bank normals use the neighbouring heights across patch edges (no flat-shaded 1 m facets); lake and core river
  water meshes follow the shoreline with offset rings (tools/shore_mesh_v1.py) so the shore foam / fade distance is exact
  (error <= 0.11 m instead of 0.6 m on the 2 m tile staircase; ~1.8x water vertices near shores).
- Verified with paired renders at Melakwa (300 / 120 / 80 / 25 m) and Yellowknife (_previews/v11c_shore_sheet.jpg).
  Scenes built before this keep the old tiled water mesh until rebuilt (the bed / overlay fix applies to them at once).

## Known limits
See the "limit" rows above; plus: a slow external imagery index falls back to NAIP for that build; parked cars in
the imagery show as ground colour when vehicle removal is off.
- Littleton v1.1 cold is ~70 s slower than the best run: in the CONUS chain location_imagery waits for best_imagery
  (its learned reads include the global path's); a chain-specific read set was tried and left out of 1.1 as unverified.
- Seasons v1 stays opt-in (-TTSeasons; render tool --seasons).

## Data sources
- NAIP licence evidence: on 2026-10-27 the Planetary Computer 'naip' collection dropped its rel=license 'Public Domain'
  link (license now 'other'); the build accepts the link when present and otherwise uses the project-held record
  data/licenses/naip_public_domain_v1.json (USDA FSA public domain, terms unchanged).

## Verification
- Smoke gate (tools/smoke_gate_v1.py): pass - exit probes ~49 s, warm Peru build 59 s, full San Diego demo build 456 s.
- Littleton cold build on the release commit: 710.8 s, exit 0.
- Targeted before / after renders for each visual item in $TT_WORK_ROOT/Saved/Runs/_previews/v11_*.

## 1.1.1 (2026-10-27)
- Floating / buried context-ring trees fixed: the shaped-bank height lookup (truthinland3::Height) clamped positions outside
  the core grid onto its border, so every context tree beyond a patched border quad took that bank's height (Melakwa:
  15,906 of 80,853 ring trees off by up to +188 / -367 m, in straight strips outward from the core). Outside the core the
  baked context height is used. Build check tools/check_instance_ground_v1.py (tree base vs rendered surface, tolerance
  0.3 m): Melakwa / Hoh / Littleton pass (max 1.2 cm); the old lookup fails (8,419 / 60,000 sampled). Renders:
  _previews/v111_trees_ring_sw_before_after.jpg.
- Streams no longer render as an opaque white ribbon. The white was foam: in fast reaches (Manning ~3 m/s on steep streams)
  the coverage terms passed 1 and the foam pattern filled the channel at full opacity. Whitewater now needs fast AND
  turbulent flow, coverage is capped at 0.3 with near-isotropic flecks, flowing water gets riffle roughness, rivers carry no
  lake wind swell, the scene seen through river water is darkened as wet bed (BehindWaterScale 0.45; the ground under a
  centre-line stream keeps its dry land colour) and flow-map advection is capped at 1 m/s. Lakes unchanged (regression
  render). Renders: _previews/v111_stream_before_after.jpg (left before, right after).
- Known issue: the inferred flow direction on some stream vertices does not follow the channel (foam streaks laid across
  it); foam is kept near-isotropic until that is fixed.
- Coastal storm check (Alki, 18 m/s, 200 km fetch, workboat): storm sky, whitecaps and heave (1.3 m) work, but the sea
  reads as moderate chop, whitecaps are soft blobs, no bow spray, and roll stays ~3 deg (understated for a small boat);
  coastal waves have no shelter / fetch limitation (a harbour behind a breakwater gets open-coast waves). Frames:
  _previews/v111/storm_alki_wide.png, storm_alki_low.png.
- Demo quit hook: the game polls Saved/demo_quit.request; tools/quit_demo.py closes an open demo cleanly (an open demo
  holds the Unreal job lock).
- Smoke gate pass (exit probes ~45 s, Peru 60 s, San Diego full demo 406 s).

## 1.1.2 (2026-10-27) - coastal storms
- Sea state was already physical (Hs 5.3 m at 18 m/s / 200 km fetch vs ~4 m fetch-limited expectation); the moderate-chop
  look was optical: breakers / spray defaulted off and foam / capillary detail ignored the wind. Unless given explicitly,
  foam strength, foam threshold, capillary detail and breaker / spray strength now follow the 10 m wind (whitecapping from
  ~8 m/s; at 18 m/s foam 1.25, threshold .19, detail 1.5, breakers 1.0 - streaky ~15-20 % whitecap cover). The Storm / Moderate /
  Calm presets set the same values; calm and moderate are unchanged.
- Small-boat roll checked, unchanged: 3 deg was a following sea (heading 112 deg, waves to 90 deg); a beam-sea storm clip
  rolls 8.8 deg within its 3 s (plausible for an 18 m workboat).
- Coastal shelter (spectral coast): per water vertex, rays march upwind (wind-from +-15 deg) over a 4 m water mask; land
  within 3 km limits the local fetch and scales the wave fade by sqrt(F / scenario fetch), floor .15 (diffraction); rays
  leaving the mapped water count as open sea. Recomputed with the wind direction on rebuild. Alki: 70 % of coastal vertices
  sheltered with wind from 225 deg, 29 % with 270 deg (lee of Alki Point); the prepared storm boat stays in full waves.
  Ship clips ignore shelter, so prepared ships must stay in unsheltered water (as for the existing shore fade).
- Renders: _previews/v112_storm_before_after.jpg (left before, right after: wide, low, sheltered SW-wind view).
- Smoke gate pass (exit probes ~43 s, Peru 61 s, San Diego full demo 385 s).
