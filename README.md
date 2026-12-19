# Truth Tracks

Full file w/ assets available at: https://drive.google.com/file/d/16j9yqiz3JqPHyt_TCeIEGr3a-qkzVnsw/view?usp=sharing

Truth Tracks is an Unreal Engine 5.8 world simulation that generates labelled training data for perception and tracking
models, in **optical** (RGB video) and **SAR** (synthetic aperture radar). You give it a GPS point. It builds the place
from open map, elevation, land-cover and imagery data (roads, buildings, vegetation, water, terrain), populates it with
traffic, people, ships and aircraft, and records clips with exact ground truth taken from the full 3D meshes:

* **tracks first**: native ground-truth tracks of every vehicle, person, ship and aircraft, plus exports in STANAG 4676,
  STANAG 4609 / MISB KLV, CoT, GeoJSON / CSV, MOT, KITTI and COCO-video (`tools/track_export_v1.py`);
* per-frame semantic, instance, depth, normal and velocity labels, boxes and masks (`labels_v1`);
* SAR clips whose echoes, shadows, clutter holes and labels all come from the same posed meshes (the rfecho simulator in
  `radar/`, with an Umbra-07-like X-band collect model, antenna pattern, ambiguities and thermal noise).

It is a research tool. The status of each part, including what is known not to work, is in
[What works and what does not](#what-works-and-what-does-not).

## Requirements

| | |
|---|---|
| OS | Windows 10/11 x64 (the Unreal parts; the radar code also runs on Linux) |
| Unreal Engine | **5.8** (Epic Games Launcher), with Visual Studio 2022 C++ build tools for compiling the project |
| GPU | NVIDIA RTX class; **CUDA 12** for SAR synthesis (cupy / cufinufft / Mitsuba). 16 GB+ VRAM recommended |
| RAM / disk | 64 GB RAM recommended (scene builds of large areas use a lot); ~25 GB for the full project, more for datasets |
| Python | 3.11+ (tested with 3.13) |
| Assets | the Unreal assets and large reference files (about 18 GB) come as a separate download, see below |
| Network | scene preparation downloads open data (OSM, elevation, imagery, land cover) for each new place |

## Install

The project comes in two forms:

* **Full project zip** (about 18 GB): code plus all Unreal assets (`Content/`), source meshes (`*.fbx`) and mesh UV
  audit files (`reports/*.f32`, `*.uv`) that scene building reads. Unzip it and continue below.
* **Code-only git repository**: everything except those large files. It is enough to read and change the code, run the
  radar simulator and the tests that need no assets. For scenes, the demo and datasets, add the assets from the full zip:

  ```bash
  python tools/release/copy_assets.py <folder where the full zip was unpacked>
  ```

  This copies only the files the repository leaves out (the repository's `.gitignore` keeps them out of git).

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .[dev]
```

Radar (SAR) synthesis uses a second environment with the GPU packages:

```bash
python -m venv .venv-radar
.venv-radar\Scripts\python -m pip install -r requirements-radar.txt
.venv-radar\Scripts\python -m pip install -e .
```

Compile the Unreal project and the native C++ helpers (`tools/build_native_helpers.cmd`), then check everything:

```bash
truthtracks build
```

```bash
truthtracks doctor
```

### Configuration

All locations come from environment variables (defaults in brackets). Nothing in the code names a specific machine.

| variable | meaning |
|---|---|
| `TT_WORK_ROOT` | datasets, runs, caches, previews [`<repo>/../TruthTracksWork`] |
| `TT_UE_ROOT` | Unreal Engine install [`C:/Program Files/Epic Games/UE_5.8`] |
| `TT_PYTHON` | interpreter for scene / optical tools [`<repo>/.venv`] |
| `TT_RADAR_PYTHON` | interpreter with the radar packages [`<repo>/.venv-radar`] |
| `TT_RADAR_ROOT` | folder holding the `rfecho` package [`<repo>/radar`] |
| `TT_DEMO_EXE` | a packaged demo executable (optional) |
| `TRUTHTRACKS_GOOGLE_TILES_KEY` | Google Map Tiles API key for the demo-only comparison view (optional) |

`truthtracks paths` prints the resolved values.

## Quick start

```bash
truthtracks scene build --name denver_demo --lat 39.7392 --lon -104.9903 --radius 400
```

```bash
truthtracks demo --scene denver_demo --static
```

`--static` shows the scenery only, with no traffic, people, wildlife, ships or aircraft. Leave it out for the full
simulation. In the demo, press **F** to fly. The Demo tab has *Go to GPS*, *Random location* and *Update scene here*.
The Dataset tab records clips.

### Optical dataset

```bash
truthtracks optical plan --name pilot --clips 24
```

```bash
truthtracks optical render <work root>/Dataset/pilot/plans/pilot.json
```

The plan balances clips over every prepared scene, rig (dashcam, CCTV, drone, aerial, satellite video, pedestrian),
biome, season, time of day and weather. The render step runs Unreal, then the label pass, QA and track exports, and
writes a dataset index. It is resumable. See [docs/design/DATASET_PIPELINE_V2.md](docs/design/DATASET_PIPELINE_V2.md),
[DATASET_LABELS_V1.md](docs/design/DATASET_LABELS_V1.md) and [TRACK_OUTPUTS_V1.md](docs/design/TRACK_OUTPUTS_V1.md).

### SAR dataset (open-ocean ships)

```bash
truthtracks sar ocean --out <work root>/Dataset/ocean_pilot --split pilot --count 16
```

This runs three stages per clip. `plan` samples the scenario, ship motion and placement. `ocean` dumps the Unreal GPU
ocean surface for each sea. `sar` does the echo synthesis, image formation and mesh labels on the GPU. Paired optical
and SAR clips of the same ships:

```bash
truthtracks sar ocean-rendered --out <work root>/Dataset/ocean_pilot --ids 0,1
```

Land SAR against a real Umbra collect (open data, CC BY 4.0) is `truthtracks sar site` (see `radar/scripts/run_site.py`).

### Python API

```python
import truthtracks as tt
tt.build_scene('denver_demo', 39.7392, -104.9903, radius_m=400)
plan = tt.plan_optical_dataset('pilot', clips=24)
tt.render_optical_dataset(plan)
tt.sar_ocean_dataset('D:/data/ocean_pilot', split='pilot', count=16)
```

Each call runs the documented tool with the configured environment. `tt.run_tool('<script>.py', [...])` runs any other
tool. For the radar library itself, see `radar/rfecho` and [docs/design/INTERFACES.md](docs/design/INTERFACES.md):

```python
from rfecho import cphd_io, synth, materials, videosar
```

## Repository layout

| path | contents |
|---|---|
| `Source/` | Unreal C++ modules: `TruthTracks` (runtime: scene loading, traffic, crowds, wildlife, ocean, labels, dataset recording), `TruthAstronomy`, `TruthTracksEditorTools` |
| `Plugins/` | `TruthOcean`, `TruthAtmosphere`, `TruthFogSolar` (project plugins, MIT) |
| `Content/` | Unreal assets (Git LFS). Licences are in [ATTRIBUTION.md](ATTRIBUTION.md) and `licenses/content_licences.json` |
| `tools/` | Python pipeline: scene preparation (`prepare_*`, `demo_location_v1.py`), dataset planning / rendering / QA (`plan_dataset_v1.py`, `run_dataset_v2.py`, `run_dataset_export.py`, `dataset_qa_v2.py`), track exports (`track_export_v1.py`), ocean / SAR (`ocean_mesh/`, `ocean_real/`), Unreal job lock (`ue_lock.py`) |
| `radar/` | `rfecho` SAR echo simulator (package), its scripts and tests |
| `tools/tracker_v2/` | SAR ship tracker (v2): training, evaluation, dashboards and comparison pages (PyTorch, radar environment) |
| `tools/tracker_v3/` | SAR ship tracker (v3): unbiased focal/dice losses, coherence-gated physics inputs, `HybridGeoV3`/`HybridGeoV3L` multi-FOV temporal models (`T=12`), feathered tiling and `evalv3` verification |
| `truthtracks/` | the CLI and Python API |
| `data/` | catalogs, configuration, profiles, small reference data (prepared scenes go to `data/scenes/`, git-ignored) |
| `docs/design/` | design notes for each subsystem |
| `reports/` | validation reports that tools and tests read |
| `tests/` | pytest suite (`pytest`) |

## Licences

* Original Truth Tracks code and project-made assets: **MIT** ([LICENSE](LICENSE)).
* Third-party assets in `Content/`: CC0, CC-BY 3.0 / 4.0, MIT (e.g. Microsoft Rocketbox), public domain (e.g. NASA).
  **CC-BY requires attribution**, including for datasets rendered from these assets. Ship [ATTRIBUTION.md](ATTRIBUTION.md)
  with any copy of the project or dataset. The per-package table is `licenses/content_licences.json`.
* Map and geodata fetched at scene-build time keep their own terms, for example OpenStreetMap (ODbL), ESA WorldCover
  (CC BY 4.0), USGS 3DEP / NAIP (public domain) and Copernicus DEM. Each prepared scene records its sources. Umbra open
  SAR data is CC BY 4.0.
* Unreal Engine itself is under Epic's EULA.
* Not included because they cannot be MIT-licensed:
  * `Plugins/TruthDynamicWind`, a modified copy of Epic's DynamicWind plugin. Without it the project builds, and trees
    sway with material wind only.
  * Cesium for Unreal (Apache-2.0). It is free on Fab. Install it into `Plugins/` to enable the demo-only Google 3D
    Tiles comparison. Google tiles are never recorded or used as training data.

## What works and what does not

See [docs/STATUS.md](docs/STATUS.md) for the release status. It lists what was verified in this release, what was
carried over unverified, and the known limits.

## For AI agents

Start with [AGENTS.md](AGENTS.md). It covers how to run things, the rules this project follows and where to look. Task
skills are in `.claude/skills/`.
