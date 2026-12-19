# Infrastructure v1 (bridges, railways, power lines, other large structures)

Generative large-structure layer: everything comes from OSM tags + geometry, the scene DEM / water / roads and the scene
imagery. Nothing is keyed to a place; famous structures (Golden Gate, Tacoma Narrows) are validation cases only.

## Pipeline

| Step | Tool | Output |
|---|---|---|
| OSM extract | `tools/infrastructure_v1.py acquire` (called by the prep) | `data/osm_infrastructure_v1/<scene>.json` (bounded Overpass, core + 700 m, ODbL, cached) |
| Generate | `tools/prepare_infrastructure_v1.py <scene>.json [--output <derived>.json] [--only bridges,rail,power,misc] [--dry-run]` | `data/infrastructure_v1/<scene>_<sha12>.bin` (TIF1), scene key `infrastructure_v1`, `reports/infrastructure_v1/<scene>.json` |
| Kit + materials (once) | `tools/ue_lock.py --label infra -- .venv/Scripts/python.exe tools/run_author_infrastructure_v1.py` | `/Game/InfrastructureV1` (Nanite kit `SM_INF_*`, `M_INF_Base`, `MI_INF_*`), `data/assets/infrastructure_v1/infrastructure_assets_v1.json` |
| Offline preview | `tools/infra_preview_v1.py <scene> --name <substr>` | elevation + plan PNG of the generated geometry |
| Check views | `tools/infra_views_v1.py plan <scenes> [--target bridge|power|rail]` then `tools/run_benchmark_grid.py <views> <label> --views-only near,far` | eye level (`near`) + ~500 m oblique (`far`) per scene |
| Tests | `tests/test_infrastructure_v1.py` | kit closure / orientation, catenary, TIF1 round trip, deck solver, type rules, power families |

Generators: `tools/infra_bridges_v1.py`, `tools/infra_rail_v1.py`, `tools/infra_power_v1.py`, `tools/infra_misc_v1.py`
(core model + environment + imagery colour in `tools/infrastructure_v1.py`, kit geometry in `tools/infrastructure_kit_v1.py`).
Run after the scene's roads are final (after lanes / traffic preparation on `_lanes_v1` scenes; `tools/prepare_lanes_v1.py
--keep-elevated` keeps elevated bridge roads in the lane network, which by default omits them for lack of a deck model): the road hide lists index
`road_surfaces` triangles and are re-checked natively (`TRUTHTRACKS_INFRASTRUCTURE_V1_STALE_HIDE` otherwise).

## Native (`Source/TruthTracks/TruthInfrastructure.cpp/.h`)

* TIF1 binary (sha256-bound): instance groups (kit part x material role x label class; ENU f64 positions, ENU quaternion,
  scale, 8 custom floats = linear rgb, roughness, metallic, emissive, grime, structure id) -> one HISM per group with
  Nanite kit meshes; procedural layers (deck bodies, carriageway tops, paint, walkways, ballast beds, embankments, dams,
  breakwaters, cliff faces, mapped support prisms) -> partitioned procedural meshes (vertex colour = sqrt linear albedo).
* Road integration: `road_surfaces` triangles of carried ways whose deck is elevated are hidden (asphalt also leaves the
  ContactRoad); the deck carriageway tops are added to ContactRoad; prepared lane paths (`lane_traffic_v1`) are lifted
  onto deck centrelines at load (points within the carriageway half width, direction within 35 deg, not on a higher
  level), so vehicles drive on the deck at the solved height (ground truth tracks follow the rendered vehicles).
* Building records with `bridge:support` (anchorages, pylons, piers mapped as buildings) are drawn by this layer instead.
* Labels: components carry `tt_label:<class>`; instanced components `tt_igroup` (TruthLabels reads the structure id in
  custom float 7 -> instance group `infra_<id>`, one instance per bridge / tower), layers `tt_group:infra_<id>`.
  New classes in `data/labels/labels_v1.json`: bridge 36, railway_track 37, railway_platform 38, tunnel_portal 39,
  power_tower 66, railway_mast 67, railway_equipment 68, aerialway 69, train 78 (reserved), wind_turbine 79,
  tower_mast 96, lighthouse 97, dam 98, pier 99, cliff 122; conductors / catenary wires use overhead_wire 63, bridge
  lamps street_light 48, deck tops road / road_marking / sidewalk.
* `-TTNoInfrastructure` or `TT_INFRASTRUCTURE=0`: scene exactly as before.

## Bridges (`infra_bridges_v1.py`)

1. Carried ways: `bridge=*` (not `no` / `low_water_crossing`), `layer >= 0`, highway / railway / waterway. Groups: ways
   inside a `man_made=bridge` outline or a `type=bridge` relation outline (>= 50 % of their length), else touching
   parallel corridors and same-name chains.
2. Type: `bridge:structure` (outline, relation, ways; aliases), `bridge=boardwalk|trestle`, else a span rule from the
   widest water crossing along the axis (required clear span: water <= 60 m -> the width; > 800 m -> 0.8 x width;
   300-800 m -> 0.4 x width (80-250 m)): beam <= 45 m, girder <= 90 (rail: truss), box girder <= 250 (rail: truss),
   cable-stayed <= 600, suspension beyond.
3. Deck profile: one station graph (5 m) over all carried ways (shared OSM nodes are one station). Pins: way ends that
   leave the bridge network (not shared with another carried way, not joining a non-bridge way mapped at layer >= 1)
   take the road / ground height. Lower bounds: hard = water level + navigation clearance (0.045 x water width + 2 m,
   2.5-70 m, tapered toward the banks) + structure depth, roads underneath + 5.1 m, railways + 6.6 m; soft = ground +
   depth + 0.5 m (yields to the pin cones so decks ramp onto their abutments). OSM `ele` = crest target. Harmonic
   interpolation of the pins, grade-limited upper envelope (road 5 %, motorway 4 %, rail 2.5 %, foot 8 %, shortest paths
   from a super source), pin cones (a deck cannot rise faster than its grade away from a pinned end unless a hard bound
   demands it; inconsistent pins ramp linearly) and constrained smoothing; side-by-side ways of one deck are tied softly.
   Under-features count only where they cross the carried way's centreline at an angle (approaches running along the
   deck do not); every station over the crossing width gets the clearance. Pins that a hard clearance cannot reach within
   the grade (DTMs remove approach embankments; roads in cuts) are released, and the approach road is then carried up on
   an approach ramp (earth embankment 1:1.5, or retaining walls when buildings are close) over the length the grade needs
   (<= 250 m), with its own carriageway top (ContactRoad, lane path remap) and the draped road triangles hidden.
4. Supports: mapped first (`bridge:support` nodes / areas, `man_made=tower` + `tower:type=bridge` parts with
   `height` / `min_height`, anchorage / abutment areas), drawn as prisms from their tags; inferred otherwise: piers at the
   type's span (beam 32 m, girder 55, box 85, truss 90, cantilever 140) moved out of carriageways / railways underneath;
   suspension towers centred on the widest water interval (main span 0.7 x water width, 0.45-0.66 x deck length);
   cable-stayed pylons similarly (single pylon below 160 m). Piers: single column (< 11 m decks), multi-column bents with a
   cap beam, wall piers (rail / > 40 m), pile caps / caissons in water.
5. Superstructure: deck body sweep (group axis when all ways run parallel, per way otherwise), carriageway tops (ContactRoad)
   with lane paint from `lanes` / `oneway` (centre line yellow in the Americas or per `road_paint_v1`), raised walkways
   (mapped footways / `sidewalk=*`), railings on pedestrian edges, New-Jersey barriers on vehicle edges and between
   carriageways and walkways, lamp posts (lit=yes or long major roads), I-girders (beam / girder), box sections
   (box girder / cable-stayed); suspension: tapered tower legs + portal struts (or the mapped tower parts), main cables
   as true catenaries (sag 1:9.5 of the main span or from the mapped tower height, side spans with equal horizontal
   tension: sag x (L_side / L_main)^2), vertical hangers (main span / 80, 10-20 m), stiffening truss for steel (pre-1966
   or steel) bridges, anchorages; cable-stayed: H or inverted-Y pylons (0.22 x main span above the deck, 0.38 single),
   semi-fan stays every 12 m in both directions; arch: through (tied, rise span/6) or deck arch (from the banks) with
   hangers / spandrel columns and wind bracing; truss: Pratt / Warren through trusses (camelback above 80 m), floor beams,
   top lateral bracing, cantilever trusses deepest over the main piers; trestles / boardwalks: posts every 3-5 m;
   abutments; aviation lights on towers > 100 m.
6. Colour: imagery pixels in the deck corridor (buffered by 25 % of the deck height, 3-25 m, for relief displacement)
   against a 25-70 m ring around it; colour bins over-represented in the corridor -> saturated = paint (towers, cables,
   trusses, railings), grey = concrete; then `bridge:colour` / `colour` / `building:colour`; then material defaults
   (weathering steel for rail trusses, grey paint, concrete).

## Railways (`infra_rail_v1.py`)

`railway=rail|light_rail|subway (overground only)|tram|narrow_gauge|preserved|disused|funicular`, not tunnels / covered /
negative layers. Formation: DEM sampled across the bed, never under water, grade-limited (2.5 %, trams / light rail 4 %)
and smoothed over 30 m (>= ground - 0.15 m); bridge ways take the solved deck; trams run embedded at the road surface.
Junction heights equalised. Ballast bed (shoulder 1.25 m / 1.05 m secondary beyond the gauge, depth 0.45 / 0.35 m,
1:1.5 slopes, shared top between parallel tracks), embankment slopes to the ground, sleepers (concrete 0.6 m / timber
0.65 m for sidings, yards, industrial, preserved, narrow gauge; scaled to the gauge), rails (UIC60-like profile, chords
<= 6 m, <= 3 m on curves), third rail + cover board (`electrified=rail`). Catenary (`electrified=contact_line`, trams):
parallel tracks share a corridor; masts at sqrt(8 R x 0.45 m) spacing (30-63 m), single masts with cantilevers outside
one / two tracks, portals over three or more; contact wire 5.5 m above the rail top with +-0.3 m stagger, messenger
1.4 m above (catenary sag 0.8 m) and droppers every 9 m; H-beam masts outside the Americas, tubular there. Level crossings
(panels; gates per `crossing:barrier`, default full gates in the Americas, half barriers elsewhere; warning lights;
crossbucks), switches (point machines), signals (mast + head), buffer stops, platforms (`railway=platform`, height tag
else 0.55 m / 1.0 m in the Americas / 0.30 m tram). Colours: ballast = imagery median over the track beds, embankment =
imagery beside the tracks.

## Power lines (`infra_power_v1.py`)

`power=line` (not underground / busbar / bay); distribution `minor_line` stays with the utilities layer. Supports at every
way vertex (tower node tags merged), facing the bisector of the adjacent spans. Families (lattice members are generated
parametrically, not stock meshes): Donau, double-circuit vertical, single-circuit waist (horizontal), delta, tubular
single / double, wooden H-frame -> from `design`, `structure`, `material`, else voltage, circuits (`circuits`, `cables`)
and region. Height: `height` tag, else nominal x (0.7 + kV / 800), then raised until the lowest conductor clears the
ground by 6.5 m + 1 cm/kV (wide water: 20 m + 0.03 x span) over every span (sag 3 % of the span, true catenary).
Insulators 0.6 m + 5.5 mm/kV (suspension), short strings on angle / dead-end towers; bundles of 1-4 sub-conductors by
voltage; shield wires. Shared towers between lines are built once.

## Other features (`infra_misc_v1.py`)

piers / jetties (deck at water + 1.6-3 m or on land, timber / concrete, piles, railings; floating pontoons),
breakwaters / groynes (rubble mound to the bed + armour boulders; area breakwaters), quays (vertical wall), dams / weirs
(upstream level from the water on each side; concrete gravity section or earth embankment with a crest road), wind
turbines (hub `height`, `rotor:diameter`, offshore monopile transition piece; deterministic yaw / azimuth), masts
(guyed lattice with three guy levels) / communication towers (lattice or concrete shaft with pod) with aviation bands and
lights >= 60 m, lighthouses (tapered tower + lantern), tunnel portals (headwall, recess, wing walls; only where the DEM
rises over the bore), aerialways (pylons raised for rope clearance, stations, catenary ropes, cabins / chairs), cliffs
(`natural=cliff`: rock face on the downhill side from the DEM drop or `height`, imagery colour). Chimneys, cooling
towers and cranes are owned by industrial v1 (`tools/industrial_v1.py`) and skipped here.

## Validation scenes

Prepared through the normal pipeline (`tools/prepare_location.py` + `tools/run_location_v3_chain.py`, no
location-specific code): `infra_goldengate`, `infra_tacoma`, `infra_nec_princeton` (electrified rail + 138 kV lines),
`infra_carquinez` (230 kV strait crossing with ~1.5 km spans, cantilever + suspension bridges, shoreline railway; a first Kearny NJ choice failed repeatedly in the NAIP context-collar download, HTTP 400). 3DEP returns no data over open sea: `tools/prepare_rasters.py` now fills such
border-connected nodata below the shoreline with a recorded synthetic seabed (`dem_source.nodata_fill`, not bathymetry).

## Known limits

* Types, spans and heights are rule-based where untagged (engineering priors, not surveyed designs); suspension towers
  without mapped parts are generic tapered legs with portal struts.
* Deck profiles depend on the DEM and mapped end connections; noisy DSMs in dense cities (30 m Copernicus) can give
  steep short ramps between inconsistent pins.
* Turbine power curve is generic (tip-speed ratio 7, cut-in 3, rated 12, cut-out 25 m/s), not per model.
* Trains run a 150 s replay window (DT 0.1 s) after a 400 s warmup; there are no timetables, and no freight yard shunting.
* Eye-level foreground is the scene's ground class (e.g. Princeton paved parking, Carquinez dry grass), not infrastructure;
  the view picker reduces it by framing the feature with a longer focal length.

## v2: trains, level crossings, decks, turbines, view picker

**Trains** (`tools/infra_trains_v1.py`, called by `prepare_infrastructure_v1.py`; `--no-trains`, `--train-duration`,
`--train-warmup`). Rail ways (rail / light_rail / tram / subway, not disused / abandoned / service sidings) are chained
into routes. The consist is chosen from tags: `railway=tram` gives a tram, `light_rail` an LRV, `subway` a metro;
`electrified` + `usage=main|branch` an EMU or electric loco + coaches, otherwise freight (diesel loco + boxcar / hopper /
tank / container flats); the number of cars comes from the route length, seeded by the way id. Speed limits come from
`maxspeed` and curvature (lateral 0.8 m/s^2), with per-type acceleration / braking. Trains stop at the platforms /
stations / halts on the route (dwell 25-40 s). A following train keeps braking distance + 300 m. Routes alternate
direction, and start positions are timed so each train passes the scene centre during the clip. The replay (s, v per
tick) is in TIF1 v2. Native cars ride between bogie points (`TruthInfraUpdate`), with movable ISMs, so velocity / motion
vectors are per vertex. Rolling stock is procedural (11 parts in `infrastructure_kit_v1.py`, M_INF_Base family).
Tracks: `TruthInfraSampleTracks` writes `train_XX` rows of class `train`. `track_profiles_v1.json` maps them to STANAG
4676 TRAIN, CoT a-n-G-E-V, KITTI Tram; `label_qa_v1` treats `train` as dynamic.

**Level crossings.** Gates and lamps are native movers. Closures run from 25 s before the head arrives until 4 s after
the tail clears. Lamps flash at 1 Hz from 5 s before a gate starts lowering, and booms lower over 8 s. Road traffic
(`lane_traffic_v1.junction`) holds vehicles at the stop line while a closure is active (`tools/infra_crossings_v1.py`,
reading `infrastructure_v1.level_crossings` in the scene).

**Lanes on bridge decks.** `prepare_lanes_v1.py --keep-elevated` (sets `TT_LANES_BRIDGES=1`) now admits `bridge=*`
roads; tunnels stay excluded. Golden Gate previously had "No routable lanes" for two reasons:
`lane_model_v1.traffic_eligible` dropped every bridge / layer road, and `lane_network_v1._blocked_links` then blocked
the deck links because they pass over building-mapped tower bases. Bridge links now skip building blocking. Vehicle z
is remapped onto the deck centreline natively.

**Pedestrians on decks** (nav / height hook in `prepare_crowd_v1.py` only). When the scene has infrastructure, bridge /
layer footways enter the walk graph, the height raster takes the max of terrain and up-facing deck walkway triangles
(`infrastructure_v1.deck_walk_triangles`), and footway validation ignores blockers under the deck footprint.

**Wind turbines.** Nacelle, hub and blades are native movers. They yaw into the weather wind (`TTWxWindFrom`); rotor
omega is 7 * min(V, 12) / R between cut-in and cut-out, and otherwise idles. The phase is deterministic per turbine.

**View picker** (`infra_views_v1.py`). For bridges it rejects cameras within max(30 m, 0.6 * height) of a deck, pitch
> 18 degrees, sight lines passing under a deck, and views along the deck axis. The near focal length (24-85 mm) is set
from the feature's angular size, and `run_benchmark_grid.py` honours a view's `focal_mm`.

**v2 results.**

* Label QA, Golden Gate deck (`reports/labels/label_qa_infra_gg.json`): passed. Each bridge is one instance (`infra_<gid>`), with lane vehicles and pedestrians on the deck.
* Label QA, NEC Princeton Junction station (`reports/labels/label_qa_infra_nec.json`): the infrastructure checks pass. `train_00` is labelled class `train` with its track id, and power towers / masts / bridge are each one instance per structure. Coverage, classes, geometry, motion and boxes pass. The run fails only on the glass mask: 48 glass pixels are owned by `grass` (blades in front of a parked car's window), which is outside infrastructure.
* Princeton: 10 EMUs on 5 routes, with 4 dwells at the station and 2 level crossings closing. `track_export_v1` writes STANAG 4676 `TRAIN` / CoT `a-n-G-E-V` tracks.
* `load_all_scenes_v1 --only infra_`: 6/6 pass. Lane prep regrades the terrain, which regenerates `inland_water_v3`. `terrain_dependents_v1` now re-runs `inland_water_v4` after it, because the v4 river flow is bound to the v3 mesh hash.

## v3: rolling stock (realistic trains)

The v2 trains were coloured boxes from the infrastructure kit. v3 replaces them with procedural rolling stock: original
geometry and materials, with no third-party models or textures. The pipeline is generic: consists come from OSM tags and the region, never from a place or operator lookup.

**Catalogue** (`tools/rolling_stock_v1.py`, geometry in `tools/rolling_stock_geom_v1.py`). It has 57 parts:

* 35 car bodies: EU and NA EMU cab and intermediate cars, DMU, intercity coach and driving trailer, NA stainless coach, NA bilevel
  coach and cab car, high-speed end car (long nose) and trailer, metro, LRV and tram modules, electric locomotive, EU diesel,
  NA passenger diesel, NA hood unit (wide-nose cab, long hood, radiators, C-C trucks), and freight cars: boxcar, reefer,
  covered hopper, coal hopper, gondola, tank (NA and EU), flatcar, bulkhead flat, intermodal well car, autorack.
* Running gear: passenger bogies (plain, motor, high-speed), three-piece freight truck, B and C locomotive trucks, tram bogie, and
  four wheelsets (r 0.33 to 0.53 m, flanged lathe profile, web holes and a slip mark).
* Single-arm pantograph: base, lower arm, upper arm and head.
* End gear and loads: side buffers with a screw coupling, AAR knuckle, ISO containers (20, 40 and 53 ft), coal, scrap, lumber, and an EOT device.

**How bodies are built.** A body is a swept cross-section (tumblehome, tilted side, superelliptic roof) closed by end caps
x = F(y, z). F rounds the plan corners, rakes the windscreen, shapes long high-speed noses and forms flat gangway ends.
Windows, doors, door seams and windscreens are cells of that structured grid, with grid lines on every feature edge. Their
vertices are recessed, so frames and seams are real bevels with no coplanar overlays, which avoids z-fighting under Nanite.

Each mesh carries three UV sets. UV0 is box-projected metres. UV1 is (local x, local z) and UV2 is (local y, zone). Liveries
and dirt are therefore evaluated in the car frame and ride with the train. World-space patterns would swim on a moving vehicle.

**Consists.** The family weights come from these inputs:

* `railway` (tram, light_rail, subway, rail)
* `usage`, `railway:traffic_mode` and `highspeed`
* `maxspeed` (199 km/h or more counts as high speed)
* `electrified` (contact_line gives pantographs; third rail does not)
* platforms on the route
* generic words in `operator` / `network` (for example "transit" or "freight"), used only as a hint
* the region: Americas or elsewhere

Each train draws its own family:

* commuter: EMU or DMU, or NA bilevel push-pull
* intercity: locomotive and coaches, with an optional driving trailer
* high-speed sets
* freight:
  * Americas: 1 to 4 hood units with 35 to 95 cars. The train is a manifest, a unit coal / grain / tank train, an intermodal
    double-stack, or an autorack train, with optional distributed power.
  * Elsewhere: an electric or diesel locomotive with 16 to 34 wagons.
* metro, LRV and tram

Car lengths, bogie spacing, couplers (buffers outside the Americas, knuckles in the Americas) and gauge come from the
catalogue. Non-standard gauges scale the trucks and wheelsets laterally. A follower train on the same route now departs
behind the leader's tail plus braking distance plus 300 m. Before this fix, long freights could start overlapping.

**Liveries and materials** (`tools/author_rolling_stock_v1.py`, `M_RS_Master` plus 18 `MI_RS_<slot>` instances).

* Each instance carries 20 custom floats: primary, secondary and accent colours, pattern, grime, head and tail lamp radiance,
  seed, stripe and window band heights, half length, and flags.
* Paint patterns: plain, stripe, dark window band, two-tone, stainless with stripes (fluting normal), a swoosh rising toward
  the cab, and a wide lower band. Cabs can carry a warning panel, and doors can contrast with the body.
* Weathering: lower-body dirt, rain streaks under the windows and roof soot.
* Freight cars get rust patches and streaks, dust and stencilled reporting-mark blocks. Containers get corrugation normals.
* Glazing is opaque and glossy, with interior mapping in the window's tangent frame: the opposite wall and its windows, seat
  rows, floor, and a ceiling light strip. Windscreens show a dark cab.
* Lamps: the leading cab shows white head lamps (22000) and the trailing cab red tail lamps (2500). The last freight car carries an EOT.
* Destination displays show LED text.

**Runtime** (TIF1 v3, `TruthInfrastructure.cpp`).

* Car records add bogie half spacing, flags (reversed), 20 body custom floats and attachments. An attachment has a part, a
  mode, a car-frame pose, a scale, a wheel radius and 20 floats.
* Each train has one movable ISM per part. Instances are in world space with per-instance previous transforms, so the GPU
  velocity output is per vertex.
* Bodies ride between their bogie centres. Trucks and wheelsets follow the route at their own arc length, so they swivel
  under the body on curves. Wheelsets spin by arc length / radius.
* Pantographs are posed by two-link IK in Python. On contact_line routes the carbon strips touch the wire at rail top + 5.5 m
  (the `infra_rail_v1` contact height). Elsewhere they are folded. Locomotives raise the trailing pantograph.
* Every component is tagged `tt_label:train` and `tt_group:<train id>`, so the instance is the track id, as before.
* v2 binaries still load with the old box kit.
* `TruthInfraSampleTracks` is unchanged. Tracks are still the consist centre on the rail top, exported as STANAG 4676 `TRAIN`, CoT `a-n-G-E-V` and KITTI `Tram`.

**Tools.**

* `tools/rolling_stock_v1_blender.py`: `export` writes the FBX files; `preview` renders an Eevee geometry review of any consist.
* `tools/run_author_rolling_stock_v1.py`: Blender export, then UE import and material authoring. Run it under `ue_lock.py`.
* `tools/train_views_v1.py <scene>`: places review cameras from the replay. Modes: `eye`, `platform` and `oblique`. The camera stays at least 4.5 m outside every track.
* Tests: `tests/test_rolling_stock_v1.py`.

**v3 results.**

* Label QA, Princeton EMU passing at eye level (`reports/labels/label_qa_rolling_stock_v1.json`, 20 frames at 10 fps): all checks pass.
  * The train is one instance (`train_05`, class `train`), and its boxes agree with the exported tracks (median 0.028 m).
  * GPU velocity agrees with the per-piece rigid motion: median 0.004 px for bodies, trucks and spinning wheelsets.
  * The runtime must not call `MarkRenderStateDirty` per frame on these ISMs. Recreating the proxy drops the per-instance
    previous transforms and zeroes the velocity. Instance transform changes already flush incrementally.
* Previews in `$TT_WORK_ROOT\Saved\Runs\_previews\rolling_stock_v1_*`:
  * `station`: the same camera as the v2 `infra_v2_nec_station_trains` clip, so before and after compare directly.
  * `emu`: eye level, NA stainless married-pair EMU at 31 m/s.
  * `freight`: Carquinez, 3 hood units leading a double-stack intermodal.
  * `oblique`: 500 m, 85 mm.
  * `before_after_sheet`.
* Consists drawn:
  * Princeton NEC: 4 bilevel push-pull, 2 NA EMU, 2 high-speed, 2 intercity (electric locomotive with stainless coaches).
  * Carquinez UP: 2 unit coal and 2 intermodal freights, 843 to 1209 m long, with 7 level crossings closing.

**v3.1 follow-ups.**

* **Labelled glass.** The window slot is now `MI_RS_WindowGlazing`, which matches the `glazing` rule in `data/labels/labels_v1.json`.
  * In the label pass, train windows are glass panes owned by the train: class and instance come from the train, and `depth_behind_glass_m` is the far side.
  * `train` is now in `labels_v1.VEHICLE_GLASS` (glass kind 2, vehicle window) and in `label_qa_v1.GLASS_OWNERS`.
* **Night.** The night factor is a smoothstep of the sun's depression, from 0 at the horizon to 1 at 6 degrees below. The runtime reads it from the atmosphere sun light itself, so it also works in scenes without lane traffic.
  * It drives `Night` on one shared dynamic glazing material, which lights the interior ceiling strips.
  * Each train whose lead cab shows head lamps gets one unshadowed spot (60000 cd, 16 degree cone, 350 m range). The spot sits at the head of the consist, follows the route tangent and switches on after dusk.
* **Freight stencils and weathering.**
  * A 5x7 stencil font in `M_RS_Master` writes:
    * a reporting mark (4 random letters shared by sister cars, plus a 6-digit car number);
    * an `LD LMT` line;
    * a 3-line data block (`CAPY`, `LT WT`, `BLT`) at the other end.
  * Stencils read left to right from either side, in black on light cars and white on dark ones. There are no logos or real marks.
  * Per-car weathering styles: sun-faded paint (30 %), rust amount from 0.45x to 1.55x, and repaint patches over the marks (35 %). Freight grime now ranges from 0.2 to 0.95.
* **Consist seeding.** Consists are now seeded by the route's OSM way ids as well as the route index. Before this, different places with the same route order drew identical trains (Tacoma mirrored Carquinez).
* **Stop snapping.** A train now snaps to a stop only below 0.05 m/s. The old 0.12 m/s threshold could exceed the braking limit for one tick.
* **Re-prepared scenes (all v3 binaries).**
  * Golden Gate (base and lanes, crowd re-run): no trains.
  * Tacoma: 3 freights and 1 intercity.
  * Princeton (base, and lanes with a traffic re-run for the crossing holds).
  * Osaka: 8 EMUs, 3 intercity and 1 freight.
  * Carquinez: 4 freights.
* **`train_views_v1.py`:** `--max-r` keeps cameras inside the scene core, and `--body f1,f2,...` aims at a point in the middle of the consist.
* **Train track position.** A car is drawn only while it lies wholly on the prepared tracks.
  * Each `train_XX` row in `tracks.csv` is now the centre of the drawn cars. It used to be the full consist centre, which disagreed with the labelled box (by up to 13.5 m) while a consist entered or left the scene.
  * The track steps by half a car length when a car appears at the scene edge.
* **Night interiors.** Interior surfaces also emit when lit (`ci x Night x 70`), so windows read as lit saloons rather than isolated points.
* **v3.1 checks.**
  * Label QA (`reports/labels/label_qa_rolling_stock_v1.json`, case `nec_trains_v31`, a push-pull on the curved Princeton branch): every check passes.
    * Glass: 1.93 M vehicle-glass pixels, of which 0 have a non-owner class and 0 lie in front of the surface behind them.
    * GPU velocity: 0.004 px median against the per-piece rigid motion.
    * Box displacement against the track: 0.039 m median.
  * `label_qa_v1` gives `train` a 0.08 m displacement tolerance (0.03 m for other classes). The union box takes the axes of one car body, so on curves it is not a rigid body.
  * `load_all_scenes_v1 --only infra_`: 6/6 pass on v3 binaries. The derived Osaka scene is not in that scene list.
  * Previews `rolling_stock_v1_night*` show EMU saloons lit after dusk, plus head lamps and the headlight spot on the rails. `rolling_stock_v1_freight_stencils*` show a weathered boxcar with its data block.
* **v3.2 night glazing fix.**
  * The fake interior is now lit smoothly from the centre ceiling light line (falloff 0.25 + 0.75 / (1 + 0.9 d²)), with a Gaussian light strip.
  * Seat backs are soft-edged silhouettes (smoothstep edges), replacing the piecewise-constant wall / seat / ceiling regions that showed as stepped bands. Far windows are dark at night.
  * Interior emission is halved (Night x 35). The night EMU still has 0 clipped pixels (previously white saloons).

## Realism v1: highway shoulders and barriers, roof overhangs (2026-11-06)

Before / after screenshots, every changed file and the known gaps are in `reports/infrastructure_v1/CHANGES.md`.

* **Shoulders** (`tools/lane_model_v1.py`, `shoulders()`): motorway / trunk / link carriageways get paved shoulders in the
  lane layout. The outside (hard) shoulder is 3.0 m on motorways, 2.5 m on trunks and 1.8 m on links. The inside (median)
  shoulder is 1.2 m, or 2.4 m with 3 or more lanes per direction. Sides are mirrored for left-hand traffic.
  `shoulder` / `shoulder:<side>` / `shoulder:width` override. `prepare_lanes_v1.py` widens the pavement to fit, and edge lines
  are drawn at the lane edge. `TT_LANES_SHOULDERS=0` restores the old layout. Scenes take effect only when their lanes
  scene is re-prepared.
* **Highway barriers** (`tools/infra_highways_v1.py`, step `highways` of `prepare_infrastructure_v1.py`, on by default;
  `--no-highways` / `TT_INFRA_HIGHWAYS=0` turn it off):
  * Median barriers go on anti-parallel one-way motorway / trunk pairs with a 1-12 m median: concrete safety-shape barriers
    in the Americas, double-sided W-beam elsewhere.
  * Roadside W-beam goes on the outside where the ground drops by 2 m or more within 6 m (or on a 1:3 slope over 1.2 m),
    where there is water within 8 m, on the outside of link curves with radius under 150 m, and 45 m before / 25 m after
    each bridge end. Runs end in turned-down terminals.
  * No barriers are placed inside another road surface, a building or water.
  * Class `guard_rail` (label id 29), one instance per run. W-beam and posts use the `galv` metal role.
* **Roof overhangs** (`tools/prepare_roof_overhangs_v1.py` -> scene key `roof_overhangs_v1`; native
  `Source/TruthTracks/TruthRoofOverhangs.cpp`, called from `ATruthSimulation::Building`; `-TTNoRoofOverhangs` /
  `TT_ROOF_OVERHANGS=0` turn it off, and scenes without the key are unchanged).
  * Pitched roofs (8 degrees or more) are extended past each wall-ring edge along their own roof plane. Corners are mitred.
    The roof material is used on top, with a 14-20 cm fascia and a raked soffit in the wall material (section 4).
  * Depth comes from a use prior (houses 0.5 m, terraces 0.3, apartments 0.4, commercial / industrial 0.3, ...) times a
    region factor: tropics x1.5, alpine x1.6, East Asia x1.4, European masonry x0.6.
  * OSM `roof:overhang` overrides the prior. Depth is clamped to 1.2 m and to 12 % of the short side.
  * Party walls get 0. Elsewhere the eave keeps 0.2 m clear of neighbouring buildings.
* **Already present before this change:** bridges and overpasses (decks, piers, type by span, approach ramps,
  terrain / water left un-flattened under decks), and transmission lines (lattice / tubular / H-frame families, catenary
  conductors, insulators). Distribution poles are in `tools/generate_utilities.py`. Mapped guard rails are in trails_barriers_v1.

## Realism v2: measured deck heights, stacked crossings, supports (2026-11-07)

Results, before / after numbers and renders: `reports/infrastructure_v1/CHANGES.md` (section "Realism v2") and
`reports/infrastructure_v1/west_seattle_v2/`. Everything below is generic (tags, rules and open survey data), with no
place-specific values.

* **Measured deck surface** (`tools/prepare_deck_surface_v1.py` -> scene key `deck_surface_v1`, an `.npz` in
  `data/deck_surface_v1/`):
  * US: USGS 3DEP lidar as Entwine Point Tiles (public AWS bucket `usgs-lidar-public`, public domain). The newest dataset
    covering the scene is used, and every octree node over the scene is read (laspy + lazrs). Nodes are cached in
    `data/lidar_lpc_v1/ept/`.
  * The step grids 1 m `deck` (ASPRS class 17, bridge deck) and `hi` (highest non-ground / vegetation / building / water
    / noise return) layers.
  * Elsewhere it uses the scene provider DSM (`elevation_ndsm_v1.dsm_local`, e.g. AHN / LiDAR HD / LINZ) as `hi`.
  * The vertical datum is checked against the scene terrain (median lidar ground minus DTM). Offsets up to 5 m are
    removed and recorded, and larger ones abort.
* **Deck profiles** (`infra_bridges_v1.solve_profiles`). `TT_BRIDGE_MEASURED=0` ignores the survey.
  * Each carried way is sampled at 5 offsets across its carriageway at every 5 m station. The step uses the `deck`
    layer when the way has it on at least 30 % of its stations, and `hi` otherwise.
  * Rejected samples:
    * < 1 m above ground / water;
    * more than 1.5 m off the +-25 m running median;
    * runs shorter than 3 stations;
    * stations whose footprint overlaps another carried way, unless this way is the higher layer. The survey sees only
      the top deck.
  * Surviving stations become pins. Chain-end pins (draped road height) that contradict them within the grade are
    released, and the approach ramp then carries the road up.
  * Measured stations replace the rule-based navigation bound. Mapped road / rail clearances stay hard; a measurement
    more than 3 m below one is dropped as bad.
* **Clearance rules where nothing is measured** (`nav_clearance`, `navigation_context`, `road_clearance`):
  * A tagged clearance wins: `seamark:bridge:clearance_height` (`_closed` on movable bridges), `bridge:clearance`,
    `clearance` or `maxheight:marine`.
  * Movable bridges (`bridge=movable` / `bridge:movable`) get 0.02 W + 3 m (3..15 m).
  * Fixed bridges over a ship channel get 38 m + 0.01 W (38..67 m). A ship channel is one of:
    * a crossed fairway / navigation-line seamark way;
    * a `ship=yes` / CEMT >= IV waterway;
    * sea-level water at least 80 m wide with mapped quays / cranes within 600 m. This untagged case counts only for
      long-span types, or for axes long enough (>= ~1.3 km) to climb to that height.
  * Otherwise the small-craft prior 0.045 W + 2 m is unchanged.
  * Over roads, the deck keeps the road's `maxheight(:physical)` + 0.3 m, else 5.1 m.
  * The Overpass extract now also fetches seamark navigation ways and `ship` / `CEMT` waterways. Cached extracts pick
    these up on `--refresh-osm`.
* **Vertical separation at stacked crossings** (`find_crossings` + the separation loop; `TT_BRIDGE_CROSSINGS=0` turns it
  off):
  * Every crossing between carried ways counts: centrelines at more than ~32 degrees, in the core, and not linked
    through the network within 80 m (forks / merges).
  * Each crossing needs `CROSS_CLEAR_M` = 5.3 m deck-to-deck plus the upper structure's depth. The higher `layer` is the
    upper deck. With equal layers, the currently higher deck is.
  * The first pass splits the deficit: the upper deck is lifted (soft bound, grade-limited, never releasing a pin) and
    the lower one is capped (grade-limited ceiling cone). Later passes only lower the lower deck, so connected ramps do
    not run away.
  * Where survey-fixed decks cannot move, the upper structure is built shallower instead (>= 4.6 m free height,
    depth >= 0.9 m).
* **Supports:**
  * Piers no longer stand on or through a lower deck that crosses underneath (another forbidden pier zone).
  * A road only forbids piers where it crosses, over about (deck width) / sin(angle) plus its own width. A longer overlap
    is a street running along beneath, where columns stand in its verges.
  * Minor roads (service / track / living street / pedestrian / busway) under decks more than 12 m high do not forbid
    piers: tall decks use single / hammerhead columns between the lanes.
  * Under lower decks, minor roads are soft zones. Any span still longer than 2 x the type span gets piers that avoid
    only the hard zones (major roads, rails, lower decks, the navigation channel).
  * Girder / beam / truss piers keep out of the central 70 % of every water interval at least 40 m wide (the navigation
    channel).
  * Low decks (0.3-0.6 m under the structure) get piers.
  * Deck ends more than 12 m up (or continuing into another carried way) get an end pier instead of a solid abutment
    wall. Tall piers (> 40 m) under decks at least 14 m wide are twin shafts under the cap.
  * Trusses never have a simple span longer than 1.15 x the type span (`place_piers(max_span=)`). A 129 m rail truss
    is two spans.
  * A tagged `arch` with no water / valley under it spans only the widest crossing obstacle (merged road / rail
    corridors + 6 m), with girder approach spans. If there is nothing to span, it becomes girder spans.
* **Approach ramps:**
  * A deck end that stops mid-way along a scene road (the road graph is split differently from the OSM bridge way) now
    ramps along the part of that road leaving the deck end. Before, it was left as a stub.
  * Ramps use a smooth-step vertical curve whose steepest point equals the carried way's grade (1.5 x lift / grade,
    <= 400 m).
* **Report keys** (`reports/infrastructure_v1/<scene>.json`): `bridge_measured` (source, measured stations, dropped
  samples) and `bridge_crossings` (gap before / after per crossing, measured / fixed flags, free height under the upper
  structure, reduced depths). Per structure: `deck.max_top_z_m`, `deck.measured_share` and `why.navigation`.
