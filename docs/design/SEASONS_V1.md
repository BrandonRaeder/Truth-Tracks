# Seasons v1 (2026-10-21)

Goal: a scene rendered on any date looks right for that date and place, although its imagery was captured on one
date. Imagery still decides colour; seasons v1 moves the *vegetation* part of that colour from the imagery date's state
to the render date's state, drops / grows / tints the 3D vegetation accordingly and adds climatological snow.
Nothing is location-specific: every input is derived from the scene origin, its climate and its own prepared data.

## Pipeline

| Step | Where | What |
|---|---|---|
| 1 | `tools/seasons_v1.py` (per run, ~1 s after the first fetch) | Phenology model for the scene: 365-day tables + imagery-date state, written to `Saved/Diagnostics/seasons_<stamp>.json` |
| 2 | `tools/run_dataset_export.py --seasons auto` (default whenever `--utc` is given) | Passes `-TTSeasons=<file>`; with no `--weather`, draws the climatological snowpack (`--seasonal-snow`) |
| 3 | `Source/TruthTracks/TruthSeasons.cpp` | Evaluates the tables at `EnvironmentUtc` (also on UI date changes and per dataset-session clip via `ApplyEnvironment`), sets `MPC_SeasonsV1`, crop / grass scatter and understory v2 |
| 4 | `tools/author_seasons_v1.py` (UE, once) | `MPC_SeasonsV1` + phenology nodes on the tree / shrub foliage and bark materials |
| 5 | `tools/ground_class_material.py` | GroundClassV3 vegetation classes follow `MPC_SeasonsV1` (core and context ring) |

`--seasons off` (or no `--utc`) renders exactly as before: the MPC defaults are the identity and no `-TTSeasons` is passed.

## Inputs (all generic)

- **Climate:** CHELSA V2.1 1981-2010 monthly mean temperature and precipitation at the scene origin (30 arc-second cells,
  CC0-1.0, doi:10.16904/envidat.228.v2.1). 24 bounded HTTP range reads (~5 MB total, cached in `data/cache/http`); catalog
  with pinned ETags in `data/providers/chelsa_monthly_v1.json`. CHELSA is elevation-resolved at ~1 km, which carries the
  elevation signal; offline fallback: the Köppen class curve of `weather_conditions_v1.CLIMATE_T`.
- **Köppen class** (`biome_detail.koppen`, else the scene's ecology crop), **latitude / hemisphere**, **elevation**.
- **CGLS LC100 forest type** crop of the scene (`forest_type`): evergreen vs deciduous broadleaf / needleleaf cells.
- **Scene species:** canopy tree kinds (`canopy_trees_v1.kinds` or `vegetation.instances[].kind`), crop and grass
  scatter species (`crop_scatter_v1.groups[].species`).
- **Imagery date:** `terrain.imagery_source` (`primary_overpass.datetime`, else the `sources[]` acquisition date with the
  most contributed pixels, else top-level `acquisition_datetime`). Undated imagery is assumed to be the hemisphere's peak
  growing season (doy 196 north / 15 south), the representative-season rule of the imagery selection.

## Model (`tools/seasons_v1.py`)

Daily temperature `T(d)` and precipitation are 3-harmonic periodic fits of the monthly normals; PET is Thornthwaite.

### Trees
- **Winter-deciduous** (coldest daily mean < 8.5 °C): forcing GDD (base 5 °C) from the coldest day; budburst at 130,
  full leaf at 360 degree-days. Colour onset when the cooling curve passes `min(15.5, Tmax − 4)` °C (at least 75 days after
  budburst), leaf-fall end 7.5 °C lower (20–50 days after onset). Southern hemisphere follows automatically (the year
  starts at the coldest day).
- **Drought-deciduous** (no cold season, longest dry run of 3–8 months with P < 0.5 PET): browning / leaf fall 10–55 days
  into the dry season, pre-rain flush 7 days before it ends. Longer dry runs (arid) stay evergreen.
- **Deciduous share** per leaf type: CGLS forest cells (deciduous / (deciduous + evergreen), mixed cells at the prior),
  blended with a Köppen prior (D 0.95, Cfb 0.9, Cfa 0.75, Cw 0.6, Cs 0.35, Aw 0.6, Am 0.2, …) below 40 forest cells.
  Needleleaf (larch-like) share defaults to 0.03 (0.5 in Dwc / Dwd / Dfd).
- **Autumn palette:** per species proxy (birch yellow; oak russet / brown / some red; small broadleaf maple-like; larch
  golden), times a coarse biogeographic red multiplier (×3 eastern North America, ×2.6 East Asia, ×2 Patagonian
  Nothofagus, ×1 elsewhere; drought-deciduous: brown bias 0.8).
- **Per tree** (material, `PerInstanceRandom`): deciduous or not by the share, ±~12 day triangular timing jitter
  (`1.7 × 7 × (h2 + h3 − 1)`), its autumn colour; **per ~35 cm leaf clump** (`LocalPosition` cell hash): ±5 day colour /
  abscission spread and the leaf-keep threshold, so crowns thin and turn clump by clump. Bare crowns keep their branch
  geometry (bark / branch slots); only the leaf cards are clipped.
- **Evergreen winter tint** (needles bronzing / olive): `0.7 × smoothstep(3, −10 °C)` of the 15-day mean.
- **Snow on vegetation** (per run): falling snow loads every crown (0.85 × snowfall); a lying snowpack leaves
  `cover × (0.25 + 0.5 × cold)` in the crowns (cold = smoothstep(1, −6 °C) of the scenario air temperature).

### Grass, forbs, ferns
- Greenness = temperature × moisture limitation. C3: smoothstep(1, 7 °C) of the 20-day mean (×(1 − 0.35 ×
  smoothstep(26, 32))). C4 (tallgrass prairie, savanna tussock): smoothstep(10, 17 °C) while warming, smoothstep(14, 19.5)
  while cooling (cures early). Moisture: smoothstep(0.12, 0.5) of 30-day P / PET. The C4 share comes from the scene's
  grass types (else the climate).
- Dormant colours per grass type (linear albedo): tallgrass prairie copper (0.30, 0.17, 0.09), meadow straw
  (0.30, 0.24, 0.13), lawn (0.22, 0.19, 0.11), …; green (0.075, 0.125, 0.035).
- Forbs: min(smoothstep(3, 9 °C), moisture), floor 0.1 (understory v2 forb density). Ferns: 0.2 + 0.8 ×
  smoothstep(−1, 6 °C) × (0.4 + 0.6 × moisture) (understory v2 fern density).

### Crops
Stages: 0 bare (tilled), 1 emergence, 2 green, 3 ripe, 4 stubble (continuous), plus a 3D height fraction.
- **Summer crops** (corn, soy, sorghum, default where winters are cold): sown when T ≥ 12.5 °C; emergence +10 d; canopy
  closure at 42 % of the season; ripening at 78 %; harvest 18 d later; stubble until spring tillage (20 d before sowing).
  Season length from the warm window (80–150 d). Without a cold season: rain-fed at the end of the dry season, else
  continuously green.
- **Winter cereals** (wheat / barley where the coldest daily mean > −9 °C; default crop in Cs / Cfb): sown when autumn
  falls below 12 °C, small green over winter, regrowth above 5 °C, ripe at 1150 GDD0 after regrowth, harvest +22 d.
- **Spring cereals** (colder): sown at 7 °C, ripe at 1250 GDD0, harvest +20 d.
- Rice keeps the paddy_v1 state (imagery / calendar, `prepare_paddy_state_v1.py`); vines and hay are unchanged.

### Snow climatology
Degree-day snowpack ensemble on the daily normals: 120 synthetic years, AR(1) synoptic anomaly (sd 4.5 K, lag-1 0.75),
Poisson wet days carrying the monthly totals, snow below +1 °C, melt 3.5 mm/K/day; P(snow on ground) = share of years
with > 8 mm SWE (~3 cm). Deterministic seed.

## Engine

### `MPC_SeasonsV1` (`/Game/Materials/SeasonsV1`, defaults = no change)
| Vector | Meaning |
|---|---|
| `SnTree` | days from the render date to budburst / full leaf / colour onset / leaf-fall end (cycle centred nearest the date) |
| `SnTree2` | deciduous share broadleaf, needleleaf, timing jitter (days), regional red multiplier |
| `SnTree3` | evergreen winter tint, snow on vegetation, flush strength, brown bias |
| `SnGrass`, `SnDormant`, `SnGreen` | grass greenness delta (render − imagery), dormant / green colours; `SnGrass.w` = on |
| `SnCropA`, `SnCropB`, `SnCropL` | crop stage target colour + amount for crop_green / crop_bare pixels, source luminances |
| `SnCanopy` | deciduous canopy seen from above: toward leafless, toward autumn, toward green (× deciduous area share) |

### Tree / shrub materials (`tools/author_seasons_v1.py`)
CanopyV1 copies (`/Game/Vegetation/CanopyV1/Materials`, with per-species overrides on the `MI_*_Leaf_CV1` instances), the
Poly Haven tree / shrub palette (`/Game/Vegetation/Materials`: fir, fir sapling, tree_small_02, jacaranda, shrub_02 / 04)
and their UrbanSwayV1 clones. Foliage gets a `SeasonsV1 leaf` Custom node multiplying base and subsurface colour and the
opacity mask; bark / branches get `SeasonsV1 bark` (snow only). `SeasonKind`: 0 never deciduous (palms, ferns), 1
broadleaf, 2 needleleaf, 3 evergreen-leaning broadleaf (olive, mangrove, tropical shrubs: 0.15 × share). Re-running is
idempotent (refreshes the HLSL). Re-importing the source tree materials (`import_vegetation.py`,
`author_canopy_trees_v1/v2.py`) drops the nodes: run `author_seasons_v1.py` afterwards.

### GroundClassV3 (core and context ring)
The tint (imagery colour) is moved per pixel before it is used at any distance (near scans are calibrated to it, far
colour is it), so eye level and altitude stay consistent:
- grass / dry grass / pasture: the photo's own greenness `gx` (green excess) is shifted by the season delta; colour =
  target mix of dormant / green with the pixel's luminance kept relative;
- crop_green / crop_bare: toward the stage colour of the main crop's calendar (amount from the stage difference to the
  imagery date's stage);
- forest_floor (canopy seen from above): toward autumn colour, leafless branches / litter or green by the scene-mean
  deciduous presence / colour difference × deciduous area share.
Non-vegetation classes keep the photo colour. No new texture (SRV budget unchanged); two MPCs (VegCanopy, SeasonsV1).

### 3D scatter and understory
- `crop_scatter_v1` crop groups: bare / emerging / harvested stages drop the group (the ground shows soil, rows or
  stubble); height scales with the growth fraction; ripening tints by the stage colour ratio.
- Grass groups: `Tint` = colour(render greenness) / colour(imagery greenness) per grass type (C3 / C4 curve).
- Understory v2: fern density × fern factor, forb density × forb factor (replaces the cosine prior when seasons are on).
- Weather v2 snow (ground layer, roofs, vehicles) comes from the weather state; `--weather auto` uses the seasons
  snowpack probability instead of the Köppen-class prior; without `--weather`, a snow-only `seasonal` scenario is drawn
  with that probability (no precipitation, fog or sky change).

### Ferns and opaque shrubs (2026-10-25)
- **Fern die-back.** `seasons_v1.py` writes `model.ferns.evergreen_share` = 0.05 + 0.85 x smoothstep(-6, 2 deg C) of the
  coldest daily mean (sword / deer / Christmas ferns keep their fronds where winters are mild; bracken, lady and ostrich
  ferns die back), capped at 0.9. `TruthSeasons.cpp` sets `SnFern` = (die-back = clamp((0.95 - fern) / 0.75), evergreen
  share). Fern materials (`SeasonKind` 4: `M_fern_02`, `MI_v3_fern_02`) brown deciduous plants (per instance) and pinnae
  (per clump) green -> russet (0.20 / 0.085 / 0.035) -> straw (0.30 / 0.22 / 0.11); masked materials let ~45 % of the
  dead pinnae collapse. Understory v2 keeps 1 - 0.55 x (1 - evergreen) x die-back of the ferns (dead fronds persist).
- **Opaque cut-leaf master** (`/Game/Vegetation/OpaqueV3/M_VegFoliageV3`: opaque shrubs, ferns, palms) is now authored
  too (colour terms only; it has no opacity mask). In the leafless season understory v2 keeps 0.35 + 0.65 x
  (1 - broadleaf deciduous share x (1 - leaf presence)) of the shrubs.
- **Shader fix.** The saved foliage materials held an older leaf HLSL (`float4 w = AU * ...` with a float3 `AU`) that
  failed to compile, so every authored foliage material rendered with the default material. Re-running
  `author_seasons_v1.py` refreshes the code in place (49 materials, 19 instances).

## Labels
Unchanged and deterministic: the season changes colours, leaf masks, plant presence / height and snow only. Crop groups
dropped for the season are simply absent (as with any scene without crops there).

## Validation
See the renders section below.
