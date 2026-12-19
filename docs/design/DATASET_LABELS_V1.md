# Dataset labels v1

Opt-in ground truth for RGB dataset exports: `tools/run_dataset_export.py ... --labels` (native `-TTLabels`), then
`tools/labels_v1.py <run>` (post-processing) and `tools/label_qa_v1.py` (automated QA of rendered clips).
The RGB pass, `image_samples.csv`, tracks and every earlier replay contract are unchanged: labels are a second render
of the same recorded clip, written under `<run>/labels/` and versioned as `truthtracks_labels_v1`.

## What is rendered

After the RGB job, `Source/TruthTracks/TruthLabels.cpp` renders the clip again with Movie Render Queue:

* one unjittered sample per output frame at the **mid-exposure** time `frame/fps + exposure_s/2` (same simulation clock,
  replayed vehicles, crowds, riders, signals, weather and camera path as the RGB shutter), no AA, DOF or motion blur;
* float32 EXR layers through three post-process materials (`tools/author_label_materials_v1.py`, `/Game/Labels`):
  `label_data` = (custom stencil, scene depth cm, custom depth cm), `normal` = world normal + 1, `velocity` = 4 + screen
  delta current - previous label frame (NDC; camera motion included for static pixels, per-vertex/per-instance motion
  for VAT crowds, instanced bikes and moving meshes). The offsets are required: MRQ post-process outputs clamp
  negative values to 0 (without them every leftward/upward motion and every negative normal component was lost).

Every visible primitive is classified once and drawn into custom depth with its class as stencil
(`class id | 128` for snow-layer geometry). Precedence: native structures (lane/ground vehicles incl. wheels and
calipers, two-wheeler riders and helmets, scene people, rider attachments, fleet, signal lamps with group/aspect) >
component tag `tt_label:<class>` (set by builders whose primitives are generic engine shapes: street lights, utility
poles/wires, signal poles/housings) > ordered rules on asset paths in `data/labels/labels_v1.json` > attach parent >
`unclassified` (QA reports it). Stencils are restored after the label job.

## Instances

The stencil is 8 bit and instanced meshes share one stencil per component, so instance ids are geometric:

* `pieces_static.csv` / `pieces_dynamic.csv`: one oriented box per (component, instance) of every "pieces" class (ENU
  metres, unit axes, half extents); dynamic ones at every label frame. `group` = native key (lane vehicle / rider /
  fleet / scene-person track id) when known.
* `labels_v1.py` reconstructs each pixel's ENU point from depth and the label camera, steps 3 cm against the normal and
  picks the box of the pixel's class that contains it (nearest within 0.6 m otherwise).
* Grouping: assemblies of different components that touch (sign plates, street-light pole + arm + housing + lens,
  signal heads + backplates + lamps, multi-part furniture) are merged; accessories (hats, bags, umbrellas, helmets) join
  the nearest body, crowd bike wheels/cranks/pedals the nearest frame; instanced crowd bodies take the id of the
  nearest crowd track (`crowd_tracks.csv`) at the label time, so crowd ids equal track ids.
* Buildings (incl. relation/massing pieces, open structures, floating homes): footprint polygons of the scene record
  (step 0.3 m inward), one instance per building record; `open_structure_v1` / `floating_v1` records are refined to
  `open_structure` / `floating_home`. Inland water pixels are refined to `water_lake` / `water_river` by the scene's
  inland water bodies; crowd agents in `ride` state become `rider` (parent = their bicycle); terrain pixels take the
  ground surface type the terrain material blends (`surface_classes_v3`: `ground_grass`, `paved_area`, `sand`,
  `rock_surface`, `snow_cover`, `crop_field`, else `terrain`). Grass blades/crops/shrubs are geometry classes.

## Outputs (`<run>/labels/`)

| file | content |
|---|---|
| `semantic/<frame>.png` | uint8 class id (`data/labels/labels_v1.json`; 0 unlabeled, 1 sky incl. volumetric clouds) |
| `instance/<frame>.png` | uint16 id into `instances.json` (stable over the clip) |
| `frames/<frame>.npz` | `depth_m` (view z, inf sky), `normal_enu`, `flow_px` (x right, y down, previous label frame -> current; analytic: camera reprojection of depth, rigid box motion of moving instances; NaN on frame 0 and sky), `gpu_flow_px` (renderer velocity: per-vertex VAT / wheel / WPO motion), `snow`, `stencil` |
| `boxes/<frame>.json` | per visible instance: class, track id, parent, pixels, modal box, amodal (projected 3D) box, truncation, 3D box, vehicle lamp state, attributes |
| `instances.json` | id, key, class, track id, parent (rider -> vehicle), attributes (crowd outfit/hat/bag/umbrella/seat/age/sex, vehicle model, furniture mesh, building tags) |
| `frames.json` | label time, intrinsics, world->camera (ENU -> right/down/forward), sun altitude, exposure/ISO/f-number, signal group states, weather surface amounts |
| `components.json` | component inventory: type, owner, mesh, materials, class, rule, group, instances, RGB stencil |
| `vehicle_states.csv`, `signal_states.csv`, `label_samples.csv` | raw per-label-frame states |

## Labels v1.1 (`truthtracks_labels_v1_1`, default; `-TTLabelsV1` renders plain v1)

A superset of v1: every v1 file, key and layout is unchanged and `tools/labels_v1.py` still processes v1 runs. New:

* **Glass** (`glass/<frame>.png`, npz `glass`: 0 none, 1 facade glazing, 2 vehicle window, 3 other glass;
  `depth_behind_glass_m`). Material slots whose material chain matches `glass` in `data/labels/labels_v1.json`
  (glass / glazing, not lamp lenses) render, in the label pass only, through `/Game/Labels/M_TTLabel_GlassProxy`
  (translucent, writes custom depth; `tools/author_label_materials_v1_1.py`). Custom depth < scene depth then marks a
  pane: the pixel takes the pane owner's class (stencil) and instance, `depth_m` / normal / flow describe the pane
  (normal from the pane points), `depth_behind_glass_m` keeps the first opaque surface behind it and `gpu_flow_px` is
  NaN there (the renderer velocity belongs to the surface behind). **Change from v1:** window pixels of vehicles and
  facades now belong to the vehicle / building (v1 labelled whatever was seen through the pane). Nanite components with
  glass slots draw their fallback mesh in the label pass (`labels_manifest.json` `glass.nanite_fallback_components`).
  Context-building windows drawn procedurally in the wall material are not geometry and stay `building_context`.
* **Weather surface** (`surface/<frame>.png` RGBA8 = wet, puddle, snow_cover, slush; npz float16 `wet`, `puddle`,
  `snow_cover`, `slush`). Post-process `/Game/Labels/M_TTLabel_surface` evaluates the weather decal functions of
  `tools/author_weather_v1.py` per pixel with the decals' own inputs (absolute world position from scene depth, the
  faceted depth-buffer normal UE gives DBuffer decals, the scene's surface mask textures, amounts and seed): wet = gloss
  decal opacity, puddle = standing-water opacity, snow_cover = snow decal coverage (1 on raised snow layer / snow caps),
  slush = slush coverage. Zero on sky, water, people and glass (no decals there). Without a weather scenario all zero.
* **Precipitation** (`precipitation/<frame>.png` uint8, npz float16 `precipitation`): opacity of falling snow / vehicle
  spray / storm rain sprites in front of the labelled surface, rasterised from the sprite triangles the label pass exports
  (`precipitation_geometry/<frame>.f32`, float32 x 7 per vertex: ENU m, vertex alpha, UV, disc flag) with the sprite
  material's soft-disc profile; sub-pixel sprites contribute alpha x covered area. Sprites still do not own semantic
  pixels.
* `boxes/<frame>.json` instances carry `glass_pixels`; `frames.json` stats carry glass / mask / precipitation summaries.

## Known limits

* Rain / snow sprites and decals do not own semantic pixels (v1.1 exports them as masks); glass owns its pixels only in
  v1.1. The raised snow layer and roof/vehicle snow caps are geometry (snow flag, class of the parent).
* The weather masks are the decal functions evaluated in the label pass, not read back from the RGB render: they match
  the rendered decals pixel for pixel only where the label and RGB depth agree (no motion blur / AA in labels).
* Instance boxes come from mesh bounds (people: a 0.9 x 0.9 x 2.1 m box per agent); exact silhouettes come from the
  rendered stencil, so only the id assignment between touching objects of the same class is geometric.
* Labels describe the mid-exposure instant; RGB integrates the shutter (motion blur is not in the masks).

## QA (`tools/label_qa_v1.py`, report `reports/labels/label_qa_v1.json`)

v1.1 adds a `masks` check (glass owners / depth order / window glass on visible vehicles; weather masks in range, zero on
sky / people / glass, present exactly when the scenario has them (slush only when a carriageway, `road` / `road_marking`,
is visible: it is a trafficked-lane layer) and brighter (snow) / darker (puddles; slush vs clean snow cover) than uncovered
ground in the RGB; precipitation present with snowfall and standing out of its RGB neighbourhood) and makes a rendered
clip's verdict include the RGB export's render integrity. Isolated "glass" pixels owned by masked foliage (custom depth a
few cm in front of scene depth on grass blades / leaves) are tolerated up to max(64 px per frame, 1 % of the glass pixels).

Three short clips (Denver lanes with 3000-agent crowd + lane traffic and a moving camera, Ninh Binh traffic v3
two-wheelers with riders, Denver heavy-snow weather) pass: 0 unclassified pixels, <= 0.003 % unlabeled, exact integer
stencils, 0 class / track-id changes, amodal boxes contain modal boxes, instance pixels inside their 3D boxes, lane
vehicle classes = track classes, every crowd body matched to its crowd track, box displacement vs tracks <= 1.2 cm
median, GPU velocity agrees with the analytic flow on 100 % of static pixels (< 1 px) and per moving instance
(people 0.18 px, cars 0.09 px, motorcycles 0.08 px median).

## Industrial classes (industrial v1, `docs/INDUSTRIAL_V1.md`)

Backwards-compatible additions, ids 82-95 (`group: industrial`), all `pieces`, set by component tag
`tt_label:<class>` in `Source/TruthTracks/TruthIndustrial.cpp`: `storage_tank`, `silo`, `chimney`, `cooling_tower`,
`water_tower`, `pipeline` (pipes, conveyors, supports), `crane`, `shipping_container`, `solar_panel`, `power_equipment`
(transformers, substation portals / bay equipment, kiosks), `fuel_station` (canopy, islands, dispensers, price pylon, EV
chargers), `industrial_equipment` (pallets, IBC totes, skips), `trailer`, `greenhouse`. Multi-part classes use
`merge: touching` (one instance per tank / chimney / crane / array). Building attachments (loading-dock doors and seals,
sawtooth teeth, barrel roofs, roof fans, ridge vents) are `building`; parking stall lines `road_marking`; lot lights
`street_light`; parked lot cars `car` / `van` without a track id (static dressing, not tracker targets). Greenhouse /
sawtooth glazing uses a `glass`-named material, so v1.1 glass masks attribute the panes to their owner.
