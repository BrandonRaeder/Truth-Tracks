# Shape labels v1 and visibility modes

Labels that give each object's actual shape, not only its box, plus a choice of **when ground truth exists**: always, or
only while the object is in line of sight of the camera and/or the radar. Everything earlier (labels v1.1, tracks v1)
is unchanged. Shape labels are extra files on top.

```
# render (label pass also writes labels/shapes/meshes.*; radar line of sight is opt-in)
tools/run_dataset_export.py ... --labels  [native extra args: -TTRadarGeometry=<radar_geometry.json> | -TTRadarLook=<az>,<el>]
tools/labels_v1.py <run>                                  # as before
tools/shape_labels_v1.py <run> [--visibility always|camera|radar|either|both] [--vis DIR]
tools/track_export_v1.py <run> [--gt-scope all|seen|camera|radar|either|both] [--box-scope visible|always]
```

## What each object gets (`labels/shapes/<frame>.json`, `truthtracks_shapes_v1`)

| key | content |
|---|---|
| `camera.modal` | the rendered instance mask as polygons (exact pixel edges, simplified by 0.75 px), COCO compressed RLE (pycocotools-compatible, exact incl. holes), bbox, pixels |
| `camera.amodal` | the **full silhouette**: the object's own mesh posed at the label instant, projected and rasterised, so it includes occluded and off-screen parts. Polygons, unclipped bbox, pixels in / outside the image. Boats are cut at the water surface seen around them, so the hidden hull below the waterline is not counted. |
| `world.box3d_enu` | box around the posed mesh (ENU m, main piece axes) |
| `world.hull_enu` | convex hull vertices of the posed mesh: the oriented 3D hull |
| `world.footprint_enu` / `footprint_lonlat` | plan-view outline of the posed mesh (concave shapes kept), ENU m and WGS84 lon/lat |
| `radar.view` | modal / amodal silhouettes **seen from the radar** (metres in the plane normal to the line of sight) |
| `radar.sar_layover_enu` | where the object's echoes land on the SAR ground plane: each mesh point moved to the ground point with the same slant range and the same along-track coordinate (radar position + velocity). With a look direction only, height x tan(elevation) toward the radar. |
| `radar.sar_shadow_enu` | ground region the object hides from the radar (mesh slid along the line of sight onto the plane) |
| `radar.slant_range_m`, `along_track_m` | extent of the object in radar coordinates (geometry file runs) |
| `visibility` | `in_frame_fraction`, `camera_px`, `camera_amodal_px`, `camera_visible_fraction` (= rendered / full-silhouette pixels), `radar_visible_fraction`, `camera_los`, `radar_los` |

`labels/shapes/visibility.csv` lists every object every frame whatever the mode, and `index.json` holds the conventions
and counts.

**Which objects.** Targets are every tracked object in the clip: lane and ground vehicles, fleet ships and aircraft,
riders, wildlife, and crowd people matched to their crowd track. In `always` mode they appear in every frame, seen or
not. Untracked scenery (trees, signs, buildings) only exists where labels_v1 saw it, so it appears in camera-visible frames
only. Buildings get modal shapes only: they have no mesh pieces.

## Visibility modes

| mode | an object is kept when |
|---|---|
| `always` | it is a tracked target (every frame), or scenery that is visible |
| `camera` | it renders at least `--min-camera-px` pixels in the label pass |
| `radar` | at least `--min-radar-px` pixels of it are seen from the radar in the line-of-sight capture |
| `either` / `both` | camera or / and radar |

The same choice exists for the track products: `track_export_v1.py --gt-scope camera|radar|either|both` keeps
world-truth reports (STANAG 4676, CoT, CSV, GeoJSON) only at instants the target is in line of sight. `--box-scope
always` adds image boxes (MOT/KITTI/COCO) for fully occluded targets whose full silhouette overlaps the image. COCO
annotations gain `segmentation` (RLE), `amodal_segmentation` (polygons), `camera_visible_fraction` and
`radar_visible_fraction` when shape labels exist.

## How it works

* **Meshes** (native, `Source/TruthTracks/TruthShapeLabelsMembers.inl`, always on with `-TTLabels`): the label pass writes
  `labels/shapes/meshes.bin` + `meshes.json` with the triangle mesh of every "pieces" component. It uses one LOD: the
  finest with at most `-TTShapeMaxTris` triangles (default 6000); single-LOD meshes over the cap (e.g. 3M-triangle
  vehicle bodies) are vertex-cluster decimated to it (`source_triangles`, `decimation_cell_m` in meshes.json; the
  silhouette error is about one cell, a few cm for cars). Denver lanes: 104 meshes, 236k triangles, 4.9 MB. Each component also gets the local box its
  `pieces_*.csv` poses were built from, so Python places the mesh exactly:
  `enu = center + sum_k axis_k * (half_k / box_extent_k) * (v_k - box_center_k)`. Components whose class replaces the
  mesh box (vertex-animated people, `box_cm`) and wildlife (pose boxes) keep their boxes: `shape_source` says which.
* **Camera line of sight** is the rendered label pass itself: the instance mask is what the camera sees, and the mesh
  silhouette is what it would see with nothing in front.
* **Radar line of sight** (native, opt-in). At every label frame (`-TTRadarEvery=N`), each radar target (a native group of
  class car, van, truck, bus, motorcycle, other_vehicle, boat, aircraft, train or trailer; `-TTRadarClasses=`) gets three
  orthographic SceneDepth captures looking down the radar line of sight: target only, target + water surfaces, and the
  full scene. amodal = target pixels in front of the water surface; modal = amodal pixels where nothing else is nearer
  the radar. This gives shadowing by terrain, buildings, other ships and waves without any collision data.
  `labels/radar_view/<frame>.json` stores the capture frame and run-length masks. Volumetric clouds and translucent
  sprites write no depth, so they never block the radar (correct for X-band).
  * `-TTRadarGeometry=<json>`: `{"samples": [{"time_s": t, "radar_enu_m": [e, n, u], "radar_velocity_enu_mps": [..]}]}`
    is the radar position in the scene ENU frame (it may be hundreds of km away). It is linearly interpolated, and the
    velocity is optional (finite differences otherwise). The orbit and curved-Earth work writes this file. The label pass
    copies it to `labels/radar_geometry.json`.
  * `-TTRadarLook=<azimuth_deg>,<elevation_deg>`: a radar infinitely far away; azimuth is clockwise from north, as seen
    from the scene.
  * `-TTRadarViewPx=1024`, `-TTRadarMinRes=0.1` m/px, and `-TTRadarStandoff=2000` m (occluders farther along the ray are
    not seen; the depth range ends at 2621 m).

## Known limits

* The camera amodal silhouette uses the mesh at its rest pose for vertex-animated geometry (people keep boxes; flags and
  wind animation are not followed). Mirrored (negative-scale) instances are placed unmirrored.
* Boats are cut at the water level seen around them. When no water pixel next to the boat is visible, the whole mesh is
  used and `water_level_up_m` is null.
* Radar visibility is per pixel of the radar-view silhouette. There is no per-scatterer visibility on the SAR layover
  polygon yet: `sar_layover_enu` is the full (amodal) layover.
* Clouds do not occlude in the camera visibility either: the label pass has no cloud depth. Cloud cover over targets
  needs a separate cloud-transmittance pass.
* Untracked scenery never appears in "always" mode frames where it is unseen.
* Radar line of sight covers native radar target groups only (lane/ground vehicles, fleet ships, aircraft...). Parked
  lot cars and re-populated static vehicles (`parked_<n>`, `static_<id>`) get camera and world shapes but no radar view,
  so they never pass `--visibility radar` / `--gt-scope radar`.
* Cost (Denver lanes, 2.5 s at 10 fps, 640x360, 427 radar targets): label pass 5 s without radar, 320-510 s with radar
  captures (3 captures per target per frame; use `-TTRadarEvery=N`). shape_labels_v1 `always` mode: about 20 s/frame with
  a look direction, about 70 s/frame with a geometry file (5,300 static cars: SAR outlines follow the radar position).
* Track POVs: `track_export_v1.py --pov satellite` exports ground vehicles, aircraft and watercraft (fleet ships, boats),
  so ocean-dataset ship tracks use the satellite POV and its SkySat sensor model; people, cyclists and animals stay
  excluded (`data/tracks/track_profiles_v1.json` `povs.satellite.families`).
