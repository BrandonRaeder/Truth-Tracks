# Agent guide

This file is for AI coding agents (Claude Code, Codex and similar) and for people new to the project. Read it before
changing anything. The README covers installation and what the project is.

## Ground rules

1. **No scene hard-coding.** The benchmark and demo scenes are there to validate a generator that works anywhere in
   the world. Never special-case a place, a scene name or a coordinate in code, and never tune a scene by hand to make
   a check pass. If a scene build fails, report the failure; don't hack around it.
2. **Imagery decides colour, scans give detail.** Ground and vegetation colour come from the scene's imagery at its own
   resolution. Material scans add detail and normals only, and only through luminance. Colour must not depend on view
   distance or angle. Check this on video, not only on stills.
3. **Tracks are the primary output.** Standard track products (STANAG 4676 and related) come first. Boxes, masks and
   depth are secondary.
4. **Licences.** Only add assets whose terms allow commercial use and **AI/ML training**:
   * CC0, CC-BY, MIT and public domain are fine.
   * NC, ND, SA, NoAI and "unknown terms" are not. `data/assets/release_policy.json` is the policy.
   * MetaHuman, City Sample, Game Animation Sample (GASP) and Mixamo are excluded because their terms forbid AI
     training. Use Microsoft Rocketbox and CMU mocap instead.
   * Record the source, author, licence URL and changes in the asset's catalog JSON under `data/assets/`. Then
     regenerate the attribution with `tools/release/content_licences.py` and `tools/release/content_release.py`.
5. **Fidelity first.** Population and density (traffic, crowds) are dataset options. Don't trade realism for counts.
6. **Say what is verified.** When you report results, separate what you measured or rendered from what you assumed.
   Deferred checks are reported as deferred.
7. **No personal or machine paths.** Use `tools/tt_paths.py` (`WORK_ROOT`, `UE_EDITOR`, `RADAR_PYTHON`...) or the
   `TT_*` environment variables. `tests/test_release_hygiene.py` fails on user-profile paths, work-drive paths and
   credential-shaped strings. Keep keys and tokens in environment variables or in `.secrets/`, which is git-ignored.

## Running things

| task | command |
|---|---|
| check the install | `truthtracks doctor` |
| compile Unreal C++ | `truthtracks build` (editor target), `truthtracks build --target game` |
| prepare a scene | `truthtracks scene build --name N --lat .. --lon .. [--radius 400] [--world-only]` |
| open the demo | `truthtracks demo --scene N [--static]`, close it with `truthtracks demo --quit` |
| optical dataset | `truthtracks optical plan ...`, then `truthtracks optical render <plan.json>` |
| one optical clip | `truthtracks optical clip --scene N --report out.json` |
| SAR ocean dataset | `truthtracks sar ocean --out DIR --split pilot --count 16` |
| any tool | `truthtracks tool <script.py> -- <args>` (add `--radar` for the radar interpreter) |
| tests | `pytest` (the Unreal-dependent tests skip or fail without compiled binaries and prepared scenes) |

Add `--dry-run` before the command to print the underlying tool call. Every tool documents its own options in its module
docstring, so read that first.

### Unreal jobs

* Run Unreal through `tools/ue_lock.py` (the CLI and dataset runners already do). It serialises jobs so that two
  editors or renders never share the GPU.
* Before you start anything heavy, check that nothing else is using the GPU (`nvidia-smi`).
* Long runs (dataset generation, SAR synthesis) should be started detached so they survive the agent session. Give
  them a resumable progress file. The dataset runners resume from their outputs.
* Scripted scene builds of large areas can use a lot of RAM through prefetching. Set `TT_DEMO_PREFETCH=0` for unattended
  `demo_location_v1.py` builds.
* Rendering costs time. Make targeted renders for each change, and run the full benchmark only occasionally.

## Where things are

* Scene preparation: `tools/demo_location_v1.py` is the entry point and calls the location chain in `tools/prepare_*`,
  `tools/enrich_*`, `tools/refine_*`. Its output is `data/scenes/<name>_classes_v3[_lanes_v1].json` (git-ignored and
  regenerable). Provider registries are in `data/providers/`.
* Runtime: `Source/TruthTracks/TruthSimulation.cpp` is the scene actor and Tick. Then come `TruthExplore.cpp` (demo UI),
  `TruthDataset*.cpp` (recording, sessions, label passes), `TruthTraffic*` / `TruthCrowd*` / `TruthWildlife*`
  (agents), `TruthWater*` / `TruthOcean` plugin (water) and `TruthRadarPoints.cpp` (radar point layer in the demo).
* Labels and tracks: `tools/labels_v1*`, `tools/track_export_v1.py`, `tools/dataset_qa_v2.py`, `data/tracks/`.
* Radar: `radar/rfecho/` is the simulator (CPHD I/O, synthesis, materials, antenna, far clutter, VideoSAR). The ocean
  ship pipeline is `tools/ocean_mesh/mesh_gen.py` (sea model `sea_model.py`, GPU ray-traced hulls `rtsar_gpu.py`, ship
  waves `wake_field.py`).
* Design notes: `docs/design/*.md`. Release status: `docs/STATUS.md`.

## Conventions

* Python tools are scripts with a module docstring that gives usage. They import siblings from `tools/` (which is on
  `sys.path`). Keep new tools in that style and start the docstring with `MIT.`.
* Coordinates: scene-local ENU in metres, origin in the scene JSON. Radar geometry is ECEF float64
  (`docs/design/INTERFACES.md`). Heights are EGM2008 orthometric unless a field says otherwise.
* Unreal command-line switches start with `-TT` and are parsed in `Source/TruthTracks`. `-TTWorldOnly` turns off all
  moving agents.
* Outputs of runs and datasets go under `TT_WORK_ROOT`, never into the repo.
