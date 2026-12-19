# Release status (share build, 2026-11-24)

This page separates what was checked on this exact copy of the project from what was carried over without being
re-checked. Everything below was run from a fresh checkout folder with a fresh Python environment
(`pip install -r requirements.txt`). The radar stage used an existing environment with the GPU packages.

## Verified on this copy

| what | result |
|---|---|
| Python install from `requirements.txt` + `pip install -e .` | works (Python 3.13) |
| `truthtracks` CLI | `paths`, `doctor`, `--dry-run` for every command; `scene build`, `demo`, `sar ocean` run for real (below) |
| Unreal C++ build, editor target (`truthtracks build`) | succeeds **without** the optional TruthDynamicWind and Cesium plugins (UE 5.8, MSVC 14.50) |
| Native C++ helpers (`tools/build_native_helpers.cmd`) | build (ocean fluid, ocean reference, cloud settings, storm math) |
| Test suite (`pytest tests`) | 1,007 pass, 31 fail, 4 skipped. The failures are the groups listed under *Known issues* (missing locally generated data, a provider returning 404, stale fixtures) |
| Radar tests (`radar/tests`, radar interpreter) | 53 pass, 15 skipped (they need real Umbra CPHD files) |
| Scene build from scratch (`truthtracks scene build`, Denver, 300 m, `--world-only`) | completes in about 8 minutes once the data caches are warm |
| SAR ocean clip (`truthtracks sar ocean --count 1`, all three stages) | completes. 2 ships, labels and frames written. The first clip on a new machine also exports the hull meshes from Unreal and fills the shader cache, which takes much longer than later clips (46 min here, against about 2 to 9 min per clip on the original machine) |
| Demo launch (`truthtracks demo`) | the game starts, loads the map and the Content, and reads the scene. See the lake-bed issue below |
| Personal-data scan (`tools/release/scan_private.py`, `tests/test_release_hygiene.py`) | 0 findings |

## Not verified on this copy (carried over from the working project)

* Optical dataset rendering (`truthtracks optical plan/render`). The code is unchanged and was used for the v1 / v2
  datasets, but no clip was rendered from this copy.
* Paired optical + SAR ocean clips (`sar ocean-rendered`) and land SAR against real Umbra collects (`sar site`).
* A packaged (stand-alone) demo build. `truthtracks build --package` is wired up but has never been run. The game reads
  `data/` and calls the Python tools from the project folder at run time (scene building, GPS jumps), so a packaged
  build would also need those files staged next to it. For now the demo runs the editor in game mode
  (`truthtracks demo`, or `TruthTracksDemo.cmd`).
* `requirements-radar.txt` in a brand-new environment (it was frozen from the working radar environment). FastSAR is
  installed from GitHub.

## Re-checked for this build (2026-12-19)

Updated from `2026-11-24`: added `tools/tracker_v3/` (upgraded SAR ship tracker with unbiased losses, coherence-gated physics inputs, `HybridGeoV3`/`HybridGeoV3L`, feathered tiling, and `evalv3` leak/integrity verification), scrubbed embedded local `AssetImportData` source paths from Unreal `Content/` packages in the full-asset zip, untracked `truthtracks.egg-info/`, and re-verified `tools/release/scan_private.py` (`0` findings).

## Re-checked for the previous build (2026-11-24)

Rebuilt from the current project (city collar, ring streets, B-roll runner, asset sandbox, parked-car fix, demo scene-change
fix, ship tracker code in `tools/tracker_v2`). Re-checked: fresh install, Unreal editor build without the optional plugins,
native helpers, test suites (numbers above) and the personal-data scan. The scene-build, SAR-clip and demo runs in the
table above were done on the previous build (2026-11-16) and were not repeated.

## Known issues

* **Fresh scenes that have an inland lake are rejected by the demo** with "Synthetic lake bed: source elevation
  changed; prepare the scene again". The original project shows the same behaviour on a newly built scene, so this is
  not caused by the release clean-up. A step after `prepare_lake_bed.py` changes the terrain heights without
  re-signing the lake bed. Scenes without mapped lakes are not affected. This needs a fix in the scene chain.
* Tests that need locally generated data fail on a fresh copy:
  * prepared scenes (`data/scenes/online_alki.json`, `open_ocean_alaska_extreme.json`);
  * the cloud-noise cache (`Saved/Diagnostics/cloud_noise`);
  * downloads from one provider that now returns 404 (Spain imagery and elevation);
  * about 14 location-preparation and lake-pipeline tests whose fixtures predate the `deghost` option and the current scene
    format.

  These last ones fail the same way in the original project.
* Optional scene sidecars (`data/ground_paving_v1`, `data/road_wear_v3`) are generated per scene by
  `tools/ground_paving_v1.py` and `tools/road_wear_v3.py`. Without them, slab joints and oil drip lines are simply off.
* The demo's *quit* hook (`truthtracks demo --quit`) only works once a scene is running. Otherwise, close the window.

## What was removed for sharing

* Git history (one fresh commit). Personal paths, names and machine names were scrubbed. Keys were never in the repo.
* About 1,000 one-off audit, review and asset-authoring scripts, generated reports and benchmark snapshots. The tools
  the pipeline and the tests use are all here.
* Unreal assets used only for review or diagnostics, baked per-scene imagery and generated maps (52 packages).
* `Plugins/TruthDynamicWind` (Epic-derived) and Cesium for Unreal (third-party). Both are optional, see the README.
