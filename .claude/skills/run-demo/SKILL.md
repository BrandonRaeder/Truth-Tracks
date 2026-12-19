---
name: run-demo
description: Launch or close the interactive Truth Tracks demo (fly camera, Go to GPS, Random location, Dataset tab), optionally scenery-only. Use when asked to open, show, launch, or close the demo / game / viewer.
---

# Run the demo

1. Before launching, make sure the GPU is free (`nvidia-smi`) and that no other Unreal job holds the lock.
   `tools/ue_lock.py` queues jobs.
2. Launch:
   ```
   truthtracks demo --scene <name> [--static] [--width 1920 --height 1080]
   ```
   * `--static` shows the scenery only (`-TTWorldOnly`): no traffic, people, wildlife, ships or aircraft. Water, sky and
     trees still move.
   * The scene must exist in `data/scenes/`. Otherwise build it first (skill: build-scene). Inside the demo, *Go to GPS*
     and *Random location* build new scenes too.
   * A packaged build is used if one exists (`truthtracks build --package`, or `TT_DEMO_EXE`). Otherwise the editor
     runs in `-game` mode, which requires `truthtracks build`.
   * Extra engine switches go after `--`, for example `truthtracks demo --scene x -- -TTSeed=3`.
3. Controls: **F** toggles fly mode. The Demo / Scene / Dataset tabs are on the right. With Cesium for Unreal installed
   and a key in `TRUTHTRACKS_GOOGLE_TILES_KEY`, **G** switches to Google 3D tiles for a visual comparison (never recorded).
4. Close: `truthtracks demo --quit`, or close the window. The log is the newest `Saved/Logs/demo_*.log`.

When you tell a person the demo is open, say which scene it shows and which settings you used. If the window closed,
read the log before guessing why.
