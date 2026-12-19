---
name: build-scene
description: Prepare a Truth Tracks scene for a GPS location (open map, elevation, imagery, land cover -> data/scenes/<name>*.json). Use when asked to build, prepare, regenerate or add a place/scene/location, or before a demo or dataset at a new place.
---

# Build a scene

1. Check the install: `truthtracks doctor`. You need network access, and the `python` row must be ok.
2. Build the scene:
   ```
   truthtracks scene build --name <short_name> --lat <deg> --lon <deg> [--radius 400] [--world-only] [--deghost core|off|all]
   ```
   * `--radius` is the detailed core in metres. A context ring and the horizon are added around it automatically.
     Larger radii cost RAM and time roughly with the area (400 m takes minutes; 800 m+ can take much longer).
   * `--world-only` gives scenery only (no lanes, traffic, people or wildlife). Use it for static demos and for SAR
     land sites.
   * `--random --seed N` picks a random populated place instead of coordinates.
   * For unattended runs, set `TT_DEMO_PREFETCH=0` (automatic prefetching can use a great deal of RAM).
3. Progress is in `data/preparation/<name>.status.json`. When it finishes, the scene is
   `data/scenes/<name>_classes_v3[_lanes_v1].json`, and `truthtracks scene list` shows it.

## Rules
* Never edit a scene or add place-specific code to make a build pass. Report failures with the status message and the log.
* The scene records its data sources and their licences (OSM ODbL, WorldCover CC BY 4.0, ...). Keep that record with
  any data derived from the scene.
* Imagery decides colour. Don't hand-tint the ground or vegetation.
