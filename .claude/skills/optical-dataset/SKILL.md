---
name: optical-dataset
description: Plan and render a labelled optical (RGB video) Truth Tracks dataset with tracks, labels, QA and index; or export a single clip. Use when asked to make, generate, render or extend an optical/visual/RGB dataset or clips.
---

# Optical dataset

1. You need prepared scenes in `data/scenes/` (skill: build-scene). The plan samples across all of them, or across
   those matching `--scenes a,b`.
2. Plan:
   ```
   truthtracks optical plan --name <set> --clips <N> [--duration 3 --fps 10 --width 960 --height 540] [--scenes ...] [--rigs ...]
   ```
   This writes `$TT_WORK_ROOT/Dataset/<set>/plans/<set>.json` and one camera path per clip. It is deterministic for
   the same inputs and seed. Rigs are in `data/dataset/rigs_v1.json` (dashcam, cctv, drone, aerial, pedestrian,
   skysat_video...). Weather, season and time come from the climate samplers.
3. Render:
   ```
   truthtracks optical render <plan.json> [--session-clips 8] [--max-clips N] [--only id1,id2]
   ```
   * Each clip produces RGB, labels (semantic, instance, depth, normals, velocity), track products (native tracks,
     then STANAG 4676 / KLV / CoT / GeoJSON / MOT / KITTI / COCO), QA results and a meta.json. The dataset index is
     updated after each clip.
   * The run is resumable: re-run the same command. `--retry-failed` (after `--`) retries clips that failed.
   * It takes hours for real sets. Start it detached and keep the progress file.
4. A single check clip: `truthtracks optical clip --scene <name> --report out.json`.
5. Rendered datasets contain CC-BY assets. Ship `ATTRIBUTION.md` with them, and the per-clip `scene_sources`.

Report results with counts from the index (clips done / failed, QA findings). Don't report from memory.
Docs: `docs/design/DATASET_PIPELINE_V2.md`, `DATASET_LABELS_V1.md`, `TRACK_OUTPUTS_V1.md`.
