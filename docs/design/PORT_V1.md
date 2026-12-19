# Port v1: container terminals, quay cranes, yard cranes, docked ships

Generative cargo-port scenery for any location. OSM tags, water geometry and depth decide **where** and **what**. The nDSM
(where the elevation provider has a DSM) and the imagery add evidence. Seeded priors fill in what the inputs cannot
observe. No coordinates, terminal names or per-site tables exist anywhere in the code; the benchmark scenes only validate.

| Piece | File |
|---|---|
| Generator (library, pure functions over a `PortCtx`) | `tools/port_v1.py` |
| Scene key writer | `tools/prepare_port_v1.py <scene.json ...> [--seed N] [--dry-run] [--no-ports] [--report ...]` (writes only `port_v1`) |
| Meshes (original procedural, MIT / CC0-equivalent) | `tools/port_v1_blender.py` -> `Saved/AssetStaging/port_v1/SM_PORT_*.fbx` |
| UE import | `tools/author_port_v1.py` (run `tools/run_author_port_v1.py` inside `tools/ue_lock.py`) -> `/Game/PortV1`, manifest `data/assets/port_v1/port_assets_v1.json`; binds the existing `/Game/IndustrialV1` material instances |
| Runtime | `Source/TruthTracks/TruthPorts.cpp/.h`, called from `ATruthSimulation::BuildScene` right after industrial v1 |
| Tests | `tests/test_port_v1.py` (synthetic worlds, no Unreal / network) |
| Check views | `reports/port_v1/plan_views.py` (cameras from the detector output) + `reports/port_v1/render_views.py` |

## Switches

* Runtime: `-TTNoPorts` or env `TT_PORTS=0` (the scene key is ignored). On by default whenever a scene has `port_v1`.
* Preparation: `prepare_port_v1.py --no-ports` (or `TT_PORTS=0`) removes the key. `--seed N` (or `TT_PORT_SEED`) changes
  berth occupancy, vessel choice and size, crane poses, stack heights, colours and the regional yard-system draw.
* industrial v1 cranes / container blocks inside a port_v1 terminal are listed in `port_v1.industrial_suppress`, and
  `TruthIndustrial.cpp` skips them, so the two generators never double-draw a terminal.

## Pipeline

1. **Terminals.** The candidates are:
   * tagged areas: `landuse=port`, `industrial=port|container_terminal|...`, `man_made=container_terminal`, `harbour=*`;
   * `landuse=industrial` areas of at least 3 ha with at least 150 m of edge within 30 m of the water;
   * clusters of two or more mapped quay cranes that have no polygon (hull buffered 260 m).

   Overlapping candidates are merged. Only the land part is kept. Large fixed `man_made=pier|quay` areas (>= 1500 m²,
   not floating, not mooring dolphins) count as berth land.
2. **Quay runs.** The water polygon boundary within 35 m of the terminal (scene-square edges and bridge footprints
   removed) is split into straight runs: chord deviation <= 4 m, turn <= 10°, length >= 100 m.
   * Each run is trimmed to the stretch that has terminal land 25 m behind it, and it needs open water in front.
   * Depth is the median of rendered terrain (DEM + bathymetry vertex overrides) below the water level, 15 / 30 / 45 m
     offshore.
   * Without bathymetry the depth is a documented prior: container 14.5 m, bulk 13 m, general 7 m.
3. **Classification.** Scores are recorded per terminal in `port_v1.terminals[].info`.

   | type | evidence and weights |
   |---|---|
   | container | mapped quay cranes within 80 m (3 each, max 3); `container` in name / cargo / description (4); explicit port tag (1); nDSM p75 2.2–16 m over a low-building yard (2); imagery colourfulness p90 > 0.38 (1); geometry (≥ 8 ha, ≥ 250 m quay, ≥ 10 m deep, < 15 % buildings: 1.5) |
   | liquid bulk | storage tanks in the terminal (0.8 each, max 5); oil / tanker / LNG / fuel tags (4) |
   | dry bulk | silos (1.5 each); bulk / grain / cement / concrete / coal / aggregate / steel / scrap / salt words (4) |
   | general | fallback (barges, coasters, supply vessels) |

   Container wins at a score of 2.5 or more when it beats bulk. Bulk needs a score of at least 3. A terminal with less
   than 80 m of quay, or with measured depth under 3 m, gets no port objects. Cruise / ferry / marina / fishing words
   subtract 3.
4. **Berths.** Each run is split into berths of about 330 m (container), 250 m (dry bulk), 260 m (liquid bulk) or
   140 m (general).
5. **Ships.** Seeded occupancy: container 0.62, dry bulk 0.5, liquid bulk 0.45, general 0.5.
   * Vessels are the commercial fleet hulls (`data/assets/vehicles/commercial_fleet_v1`), scaled uniformly by
     `min(1.45, (berth − 30) / L, (depth − 1) / draft)` times 0.72–1.0 (seeded). Container ships are capped at 1.25 so
     the 48 m STS boom clears the superstructure.
   * The hull lies parallel to the quay with a 2.4 m fender gap, at the rendered water level. It is tagged
     `tide_follow` on tidal coasts, so it rides the live tide like the water mesh.
   * The placement is rejected when more than 0.4 % of the hull leaves the water or the scene, when it touches a bridge
     deck (road / rail `bridge` tags, `man_made=bridge`), a pier or breakwater, another ship, or a vessel placed by
     `removed_objects_3d_v1`, or when measured depth leaves less than 1 m keel clearance.
   * Shifts of ±20 / 45 / 70 m and 8 % smaller hulls are tried before giving up.
   * About 30 % of large ships get a tug alongside the bow or stern.
6. **STS cranes** (container terminals, runs at least 8 m deep).
   * Mapped quay cranes are used first: nodes, crane footprints (`height` >= 40, `crane:type` portal / container / STS
     / floor-mounted, or "container" / "panamax" in the description), and berth-long crane outlines within 130 m of the
     water (one crane per 95 m). The mapped position and `height` are kept; the orientation comes from the run.
   * Otherwise there is one crane per 80–120 m of quay (seeded spacing, about 10 % of cranes absent), with the
     waterside rail 3 m behind the quay edge (rail gauge 30.48 m).
   * Pose: `sts_working` (boom lowered over the water, trolley and spreader at 30 m) when a docked container ship is
     alongside (85 %). Otherwise `sts_raised` (boom luffed 80°, about 116 m), with 20 % booms down while idle.
   * The fleet colour is one per terminal.
7. **Yard.**
   * Free yard: the terminal minus a 62 m quay apron, buildings + 7 m, roads (service + 1 m, others + 3 m), railways
     + 3.5 m, parking, tanks and vegetation, and an 8 m fence setback.
   * Blocks run parallel to the length-weighted quay direction.
   * Yard system:
     * mapped yard-crane rails or runway outlines -> RMG;
     * nDSM p75 <= 8.5 m -> straddle carrier;
     * otherwise a regional prior (Europe RTG 30 / straddle 40 / RMG 30; North America 55 / 25 / 20; Asia RTG 75 /
       RMG 25; Oceania straddle 60).

   | system | layout |
   |---|---|
   | RTG | blocks 6 rows × 20 bays, 25.9 m block pitch, 18 m cross aisles, 3–5 tier target; 1–2 RTGs (23.5 m span) per block |
   | RMG | 9 rows × 24 bays, 37 m pitch, 4–5 tiers; 1–2 RMGs (span scaled to the block) per block |
   | straddle | single rows, 4.54 m pitch, a 18 m driving lane every 12 rows, 1–3 tiers; straddle carriers over some rows |

   * Slots use ISO dimensions: 40 ft 12.192 m (55 % high cube 2.896 m, else 2.591 m), 20 ft pairs (36 %) 6.058 m, width
     2.438 m.
   * A slot must lie entirely inside the free yard. Tiers come from the nDSM p75 / 2.7 m where the scene has one. Else
     a block target with seeded lower stacks, 9 % empty slots, 4 % empty bays and 6 % empty blocks. Never more than 6
     tiers.
   * Colours are a weighted mix of 20 generic container paints (no logos) with a per-box fade.
   * High-mast lights are placed on a 110 m grid between the blocks.

## Scene key `port_v1`

`objects[]` use the industrial v1 contract `{id, cls, kind, xy, yaw, sup, parts[]}`, with the 17-value part layout
`[mesh, dx, dy, dz, yaw, pitch, roll, sx, sy, sz, r, g, b, r2, g2, b2, w]` (ENU metres / degrees).

* Support: `ground` (cranes, masts), `ground_each` (each container on the ground under it, stacked by `dz`) and `abs` +
  `z` (ships at the water level, `tide_follow`).
* Ships also carry `model, length_m, beam_m, draft_m, scale, depth_m, depth_source, berth, s_range, attr`. STS cranes
  carry `pose`, `mapped` and `height_m`.
* `terminals[]` records kind, evidence, scores, outline, quay runs (ends, side, depth, berths), ship / crane counts and
  yard statistics. `meshes` maps mesh keys to `/Game/PortV1`, `/Game/IndustrialV1` (containers, RTG) and
  `/Game/Vehicles/CommercialFleetV1` (ships); the runtime loads nothing else.

## Labels and radar

| id | class | instance | source |
|---|---|---|---|
| 89 | shipping_container (existing) | pieces, one per box | tag |
| 123 | gantry_crane (STS quay cranes) | pieces, merge touching | tag |
| 124 | yard_crane (RTG / RMG / straddle carrier) | pieces, merge touching | tag |
| 125 | ship, attr `subtype=container_ship / bulk_carrier / tanker / general_cargo / barge / tug / supply_vessel` | pieces | mesh rules in `data/labels/labels_v1.json` (ship components carry no tag, so the subtype attribute applies; moving fleet ships stay native-classified) |

Light masts are `street_light`.

In the radar points (`TruthRadarPoints.cpp`), every `*crane*` label and `shipping_container` map to class 6 (man-made /
metal structure). Ships map to class 5 (vehicle), like the moving fleet vessels.

## Known gaps

See `reports/port_v1/CHANGES.md` for the latest list with render evidence. Structural gaps:

* Container ships use one generic hull (deck containers baked into the mesh), scaled uniformly. There are no cruise or
  ro-ro vessel models, and no mooring lines, fenders or hatch covers.
* Mapped stacking-crane runway outlines make the yard RMG, but the blocks are still laid on the generic grid, not under
  each mapped runway.
* Quays are found only where the scene has water polygons. A scene whose coastline did not resolve (`coast: unresolved`)
  gets no port, for example Oakland Outer Harbor in this pass.
* The context ring (beyond the scene core) has no port objects. No moving straddle carriers, trucks or container
  handling.
