# Crowds V7 (2026-10-20): real characters and real motion capture

**Status (v7.4): crowd_v7 is the runtime default; foot slide p95 ≤ 2.4 cm in every category (Denver, Nairobi).** v5 is opt-in (`-TTCrowdAssetsV5`, `run_crowd_clip.py --assets v5`,
`run_dataset_export.py --crowd-assets v5`). The ≤ 5 cm slow / standing slide target remains the bar for further work.

Builds on [CROWDS_V6](CROWDS_V6.md). The navigation model, replay contract, label / track columns and scenario flags are unchanged, and
nothing is keyed by scene or location. Goal from the owner: humans should look and move at GTA IV/V level or better. A hand-made
procedural gait cannot get there, so v7 uses real motion capture and real characters.

Status: **opt-in**. Pass `-TTCrowdAssetsV7` to the runtime, `--crowd-assets v7` to `run_dataset_export.py`, or `--assets v7` to
`run_crowd_clip.py`. v5 assets stay the default until the v7 clip review passes. v5 / v6 behaviour is unchanged: every v7 code path is
gated on manifest fields that v5 does not have. The 20 s Denver lanes harness with v5 assets gives the same checksum and metrics before
and after the v7 changes.

## Licence research (2026-10-19) and decision

The training-data use case decides. Rendered images and labels are used to train and test ML models, possibly commercially.
`data/assets/release_policy.json` excludes NC, ND, SA and NoAI / training restrictions. the project owner confirmed: do not use sources whose
licences are bad for this use case. Details are in `data/assets/crowd_v7/ATTRIBUTION.md`.

- **Excluded:**
  - Epic MetaHuman. Unreal EULA §6(e) and the MetaHuman licence forbid using MetaHuman characters / animation "to build or enhance any database or training or testing any artificial intelligence".
  - City Sample Crowds and the Game Animation Sample. Their Fab listings say "Allows usage with AI: No".
  - Mixamo. Adobe's terms forbid AI/ML training use.
  - Renderpeople. Needs a separately purchased ML licence.
  - Bandai Namco motion (CC BY-NC), LaFAN1 / ZeroEGGS (CC BY-NC-ND), SMPL / AMASS / Human3.6M (non-commercial).
- **Admitted:**
  - **Microsoft Rocketbox** (MIT): 115 rigged, textured avatars plus a 417-clip motion-capture library on the same Biped skeleton.
  - **CMU Motion Capture Database**: free for all uses, with acknowledgement.
  - MakeHuman / MPFB2 CC0 packs.
  - 100STYLE (CC BY 4.0): admitted, not used yet.
- **Nothing needs a login.** The Epic items the project owner added to his Fab library must not be used for this dataset. The engine plugins
  MetaHumanCharacter, MetaHumanCrowd, AnimToTexture, PoseSearch and MassCrowd are installed in UE 5.8, but they are either tied to the
  excluded content or not needed by the VAT pipeline.

## Pipeline

| Step | Tool | Output |
|---|---|---|
| Fetch (no login) | `tools/fetch_rocketbox.py` (catalogue `data/assets/crowd_v7/rocketbox_avatars.json`), `tools/fetch_cmu_mocap.py` | `Saved/AssetStaging/rocketbox/`, `Saved/AssetStaging/mocap/cmu/`, `rocketbox_sources.json`, `cmu_sources.json` (URLs, SHA-256) |
| Bake (Blender 5.0, CPU, ~3 min for 52 avatars) | `tools/bake_crowd_v7_blender.py -- [--avatars k1,k2] [--preview]`, helpers `tools/rocketbox_rig.py`, `tools/cmu_amc.py` | `Saved/AssetStaging/crowd_v7/{<avatar>.fbx, textures/, T_CrowdV7_VAT_{P,N}_<page>, bake_manifest.json, motion_qa.json, preview_v7.png}` |
| Skin tone | `tools/crowd_v7_skin_tone.py` (head texture -> runtime skin index) | `bodies[].outfits[].skin_tone` in the bake manifest |
| Import (one UE job) | `tools/ue_lock.py -- python tools/run_import_crowd_v7.py [--build]` -> `tools/import_crowd_v7.py` | `/Game/Humans/CrowdV7/...`, `data/assets/crowd_v7/crowd_assets_v7.json` |
| Offline check | `tools/crowd_sim_harness.py <scene> --manifest Saved/AssetStaging/crowd_v7/bake_manifest.json` | tracks + audits (foot slide, overlaps, replay, waiting, mobility) |
| Clip | `tools/run_crowd_clip.py <scene> <label> --assets v7 [--reuse-camera <label>] --labels` | mp4 + `reports/crowd/clip_<label>.json` |

## Characters

The catalogue has 52 street-clothed Rocketbox avatars: 21 women, 28 men (4 of them older men) and 3 children. Each has hand-made
garments with real thickness and folds in the mesh, and 2048² colour / normal / specular maps for body and head plus an opacity map for
hair cards and eyelashes. Nine avatars also get an umbrella variant (right arm from the umbrella idle mocap). Clothing insulation (clo)
and garment classes are estimated from the preview images and drive the existing climate / rain clothing model.

The runtime now picks among all bodies of the requested sex and age class, through the outfit weights. With the regional appearance
model, the avatar choice also follows a skin tone drawn from the regional skin mixture: Nairobi lanes 20 s gives mean tone 0.57 with 29 %
of people above 0.6, against ~0.3 for a uniform choice. Stature still comes from the national priors, applied as a per-agent scale.

Not used by default:
- Avatars in regional dress (hijab, abaya, burqa, thobe, kurta), because there is no regional garment prior yet.
- Uniformed professions and swimwear.

Materials (`M_CrowdV7`, `M_CrowdV7_Skin`, `M_CrowdV7_Hair`) are Nanite, instanced, VAT WPO with previous-frame WPO, so per-vertex motion
vectors still work.
- The skin material uses the Subsurface shading model (reddened subsurface colour, opacity 0.35).
- Hair cards are masked and two-sided.
- Specular maps drive roughness / specular.
- The normal map is applied in the rest tangent frame (UE's tangent-to-world, so mirrored-UV binormal signs are right). It is then rotated
  per pixel by the swing that takes the rest vertex normal onto the VAT normal. The twist about the normal is not stored; it is small for
  limbs.
- The VAT has no heavy-body morph: the avatars have fixed builds, and BMI only scales width as in v2.

**Person normals: root cause found (affects v3-v6).** The label normals of people were wrong in every crowd version. v5 / v6 recorded
front-facing 0.29-0.75 and "a reflection whose axis differs between standing and walking agents".

The v7 clip test is per agent. Rendered person normals were compared with depth-derived normals over 447 agents x 24 label frames.
Raw, the per-agent median dot is -0.63. Rotated by the agent's heading, it is +0.97.

The cause: the VAT normal was interpolated and then transformed by a 'Local -> World' Transform. Nanite evaluates vertex interpolators
per pixel, and in the pixel stage 'Local' is the primitive (component) space: `MaterialTemplate.ush`, `GetLocalToWorld3x3` uses
primitive data. The per-instance rotation was therefore missing, so normals came out in the agent's own frame. WPO is not affected,
because the raster stage uses the instance transform.

v7 transforms the interpolated local normal with **'Instance & Particle' space -> World** (`GetInstanceToWorld`) in
`tools/import_crowd_v7.py`. M_CrowdV5 has the same bug. It is not changed here because the v1.0 demo renders use it; applying the same
one-node change to M_CrowdV5 would fix v5 too.

**Mirroring fixed for good.** v5's `mirror_for_ue` pre-mirrored every mesh, but the FBX export plus UE import already maps bake +y (left)
to UE -y (the v6 handedness evidence). Meshes therefore sat mirrored against the VAT offsets / normals, attachments and bike. v7 exports
without any pre-mirror; the bike and helmet are re-exported unmirrored too. The label normals check in the v7 clip verifies this.

## Motion

All locomotion is captured motion. The runtime contract is kept: phase = forward distance / stride, attachment frames and contact points
per frame.

- **Walks.** Rocketbox slow (0.82 m/s natural), neutral (1.01) and fast (1.50) are sex-specific `f_` / `m_` clips. The 'stroll' set is
  short-step walking, 0.37 m/s with 0.55 m stride: the slow walk with its foot paths compressed by leg IK. Real people below ~0.5 m/s
  shorten the step instead of stretching the cycle. The runtime picks the set whose **natural speed** (stride / captured cycle time,
  x stature scale) is closest to the walking speed, so the captured cadence is kept: root motion drives speed matching.
- **Jog / run / sprint / limp.** Rocketbox run slow / neutral / fast and the injured walk. The mode speed is the clip's natural speed
  x stature, ±10 % per person.
- **Cycles made in place against a constant-velocity agent frame**, starting at the left heel strike. Planted feet then move back at
  exactly the stride per cycle. Residual stance drift is removed by a two-bone leg IK lock: each stance gets one ground anchor per pivot
  (heel at strike, ball at push-off), blended through swing.
- **Idles.** Rocketbox neutral, waiting, phone, talking, plus sitting on a chair. All idles share the standing feet (leg IK), and the
  standing feet sit where the neutral walk has them at mid-stance.
- **Stops / starts.** A walker slowing below the stepping threshold finishes its step to the walk set's stop phase: the phase where a foot
  is planted at its standing position (baked per set). The standing pose then cross-fades in over 0.3 s. Starting resumes from there.
- **Turning in place.** Rocketbox turn clips: 60 / 90 / 120 / 180 degrees, left and right. Each turn is stance-locked to the standing feet
  at both ends, and clips that pivot on a spinning foot are flagged unusable (25 %). A standing person who must face more than 26 deg away
  steps round with the closest clip, its angle scaled 0.75-1.25, with the heading linear over the clip. Smaller corrections are not made
  while standing; before, the feet spun.
- **Side steps and walking backwards** come from CMU (113_18 side-stepping, 136_25 backwards), retargeted by landmarks. Motion 50-130 deg
  off the facing side-steps; motion more than 135 deg off the facing, slower than 1 m/s, steps backwards. Each uses its own phase:
  displacement along the baked stride vector. Before, the forward cycle was carried sideways over planted feet.
- **Standing / stepping is a pose state** for v7 (`bStood`), with hysteresis: stepping starts at 0.1 m/s and stops below 0.05 m/s (v5: standing pose below 0.2 m/s). Slow drift steps instead of gliding, and agents near the threshold do not flicker between poses. Starting snaps the cycle to a stop phase.
- **Cycling, sneaking, crawling** reuse the procedural landmark poses, built with each avatar's proportions and retargeted onto the Biped.

## Results (Denver lanes, 20 s, seed 42, 3009 agents; offline harness)

| | v6 (v5 assets) | v7 |
|---|---|---|
| foot slide, stepping p50 / p95 | 1.06 / 6.87 cm | 0.72 / 4.51 cm |
| free walking (>= 0.8 m/s) p95 | 3.58 cm | 2.61 cm |
| slow walking (< 0.8 m/s) p95 | 29.4 cm | 9.9 cm |
| standing contacts p95 | 46.6 cm | 12.4 cm |
| overlaps / replay mismatches / audit | 0 / 0 / pass | 0 / 0 / pass |

Nairobi lanes, 20 s: stepping p95 3.4 -> 2.7 cm, free walking 2.7 -> 2.2 cm, slow 15.8 -> 8.0 cm, standing 40.0 -> 10.3 cm (v6 -> v7); 0 overlaps, 0 replay mismatches.

Baked cycles (`motion_qa.json`, 52 avatars), medians / maxima of the in-cycle contact slide: walks 0.7-1.4 / ≤ 3.9 cm, jog / run / sprint
≤ 2.3 cm, side / back steps ≤ 2.0 cm. The short-step stroll is 5.5 / 6.6 cm: compressing the roll of a heel-toe foot is imperfect.

The goal of ≤ 5 cm p95 at every speed is **not met** for slow walking (9.9 cm) and standing (12.4 cm). What remains, from the harness
diagnostics in the session:
- Body turns during long slow stances: the planted foot twists with the body.
- The foot-lock offset reaching its 0.4 m bound when the simulation moves a standing person without a step (25 % of the remaining
  > 5 cm runs).
- Pivoting turn clips.

Next steps:
- Curved-walk cycles: stance feet counter-rotated per cycle, blended by curvature.
- Re-plant steps when the foot-lock offset grows.
- More turn and shuffle clips from CMU subject 69 and 100STYLE.

## Clip (side by side v6 | v7)

Files:
- `reports/screenshots/progress/crowd_humans7_v6_vs_v7.mp4`: left the v6 clip `crowd_crowd6_crossing`, right v7. Still frame:
  `crowd_humans7_v6_vs_v7.png`.
- v7 alone: `crowd_humans7_v7c.mp4`, report `reports/crowd/clip_humans7_v7c.json`.

The shot is the same as v6: `--reuse-camera crowd6_crossing`, Denver lanes crossing, 8 s, seed 42, 3009 agents, `READY assets=v7`.
- Replay: 0 / 160 steps mismatched. Crowd audit passed.
- **Person label normals: front-facing 0.971 (min) / 0.975 (mean) over 24 label frames.** v6 had 0.29, and the threshold is 0.97. Other
  classes 0.9993.
- Rendered-track foot slide p95: stepping 4.4 cm, free walking 2.6 cm, slow 9.7 cm, standing 11.0 cm.

Two earlier v7 renders (`clip_humans7_v7`, `_v7b`) still had the normal-space bug described above (front-facing 0.27-0.35). Each
rendered pass also took ~20 min of UE queue time, so A/B work is expensive.

Visual notes from the clip: people are textured and lit correctly, walk with captured motion, and keep their feet planted. Close up, the
head material's subsurface colour pushes short hair painted on the scalp towards orange; the subsurface tint could be lowered.

## v7.1 (2026-10-20): skin, hair, variety, faces, slow-motion slide, v5 normals

### What changed

**Skin.** The Rocketbox skin is over-saturated towards orange: linear G/R 0.47, B/R 0.27. `tools/crowd_v7_textures.py`:
- calibrates G and B towards the skin-anchor chroma at the avatar's own skin luminance, so dark skin stays dark (strength 0.8, under a
  skin mask);
- writes `body_mask` (R top, G bottom, B shoes, A skin) and `head_mask` (R painted hair, A skin).

Subsurface scattering now applies only where the mask says skin (opacity 0.22 × mask A, colour base × (1, 0.55, 0.45)). v7 scattered a
reddened colour over the whole head, which caused the sunburnt faces and orange scalps under short painted hair.

**Hair.** The hair cards, and the hair painted on the scalp (head mask R), are recoloured towards the runtime hair colour (custom data 9–11;
appearance priors, grey for most older people). The texture's strands are kept (luminance relative to the hair's mean, `hair_lum` in the
manifest). Large lightness changes are damped, so the avatar's own region-plausible hair is never turned to blond. About 35 % of people
keep their captured hair.

**Garments.** Each person gets a tint per region (top / bottom / shoes) from the runtime garment colour priors, keeping the pattern and
shading. About 30 % of people keep the captured colours.

**Variety.**
- 65 avatars (v7 had 52). New: 2 older people, 3 more darker-skinned women, 3 more darker-skinned men, 1 girl, and profession avatars
  (construction, medical, security, police) at low prior.
- Each avatar has a `prior` and an optional `region_prior` per UN subregion (simple region prior for regional dress).
- Dressing penalises the avatar of any of the previous 6 people: ×0.03 within the same group, ×0.3 otherwise.

Measured share of people whose nearest neighbour (< 3 m) uses the same avatar: Denver 4.3 → 2.9 %, Nairobi 2.1 → 1.7 %. Avatars in use:
Denver 51 → 60, Nairobi 41 → 55.

**Faces.** The Rocketbox `*_facial.fbx` blendshapes are baked as two VAT rows per avatar in the head-rest frame: blink (EyeBlink L+R) and
talk (JawOpen 0.45 + viseme aa 0.55). A per-frame head quaternion column rotates them with the head. Faces are present on 72 of 75 outfits;
`male_adult_19`'s facial mesh differs and covered avatars have no face texture.

The renderer blinks every 2.5–6 s per person (0.25 s). People idling in a group, or in the talking idle, talk with jaw movement. This is
render-only, deterministic in time, and labels are unchanged.

**Motion.**
- Curved-walk cycles (stroll / slow, ±0.6 rad per stride; in-cycle stance feet counter-rotated), blended by the walker's curvature with a
  fractional row (`pose_ct`).
- All 8 Rocketbox turn clips, stance-locked to the standing feet at both ends. Pivoting clips with in-clip slide > 5 cm (`turn_right_60`,
  `turn_right_120`) are marked unusable and never played.
- Stop / start phases for the side / back cycles. The stance is aligned to the standing pose (`align_stance_to_stand`), so stop phases
  match the standing feet to under 1 cm.
- Direction changes start the new cycle at its stop phase when standing.
- A floating foot in the CMU side / back captures (1.3–3.5 cm marker offset for the whole cycle) is lowered to the floor (`foot_ground`).
- Tried and removed: a re-plant step when the foot-lock offset grows (standing p95 13.9 → 29.6 cm in the dev harness), a narrower
  side-step band, and side ↔ back hysteresis. Each measured worse; the off-axis motion then fills the foot-lock offset up to its cap.

**v5 normals.** `tools/fix_crowd_v5_normals.py` switches M_CrowdV5's normal Transform to 'Instance & Particle' space, the same fix as v7.
The `crowd_v5` manifest hash is refreshed.

### Results (offline harness, 20 s, seed 42)

| | v6 (v5 assets) | v7 | v7.1 |
|---|---|---|---|
| Denver stepping p95 | 7.0 cm | 4.5 cm | 4.8 cm |
| Denver free walking p95 | 3.6 cm | 2.6 cm | 2.7 cm |
| Denver slow walking p95 | 29.9 cm | 9.9 cm | **8.7 cm** |
| Denver standing p95 | 47.3 cm | 12.4 cm | 12.4 cm |
| Nairobi slow / standing p95 | 15.8 / 40.0 cm | 8.0 / 10.3 cm | 7.0 / 22.6 cm (116 standing runs: p95 = the worst ~6) |
| replay mismatches / overlaps / audit | 0 / 0 / pass | 0 / 0 / pass | 0 / 0 / pass |

The v5 initial checksum is unchanged (8273632164318061376).

The v7.1 numbers include the second foot of the side / back cycles. v7 never counted it: that foot floated 1.3–3.5 cm above the floor,
so the audit never saw it planted. Without `foot_ground`, the dev harness (3 avatars) reads slow 6.9 / standing 11.4 cm, but that only
hides a floating foot.

The ≤ 5 cm p95 goal is **still not met** for slow walking and standing. v7 nevertheless beats v5 on every metric, so v7.2 made it
the default (decision 2026-10-20); see below. Most of the remaining slow / standing slides > 5 cm involve:
- side / back cycles (cross-fades between them and off-axis motion that fills the foot-lock offset up to its 0.4 m cap);
- walk ↔ stand cross-fades;
- in-place body twists during long stances.

The next step that would address them is a 2-D blend space for side / back / forward cycles weighted by velocity direction, in place of
discrete cycle switching. 100STYLE (CC-BY) has the source motion for it.

### Clip and close-up (v7.1)

Files:
- Side by side: `reports/screenshots/progress/crowd_humans71_v6_vs_v71.mp4` (+ `.png`), with v6 `crowd_crowd6_crossing` on the left and
  v7.1 `crowd_humans71c` on the right. Same shot (`--reuse-camera crowd6_crossing`), 8 s, seed 42, 3009 agents, `READY assets=v7`.
- Close-up: `crowd_humans71_close.mp4` / `.png` (eye level, 50 mm), with a crop `crowd_humans71_closeup_faces.png`.

`clip_humans71c`:
- Replay 0 mismatched; crowd audit passed.
- Rendered-track foot slide p95: stepping 4.5 cm, free walking 2.6 cm, slow 8.4 cm, standing 9.4 cm.

**Person label normals.** Measured front-facing share: v7.1 before the silhouette clamp 0.959 min / 0.966 mean; with it 1.000 / 1.000.
Agreement with depth-derived normals is unchanged (median dot 0.957; share agreeing 0.988 → 0.992). The pre-clamp deficit came from:
- thin silhouette bands, where smooth vertex normals of the 3.4–6k-vertex meshes tip past perpendicular (male_adult_01 / 02 worst);
- back faces of two-sided hair cards with a world-space normal. UE flips only tangent-space normals there; the material now multiplies
  by TwoSidedSign.

**v5 (M_CrowdV5, `tools/fix_crowd_v5_normals.py`).** Instance-space transform plus the same clamp. Front-facing share: 0.29 (v6) →
0.863 / 0.879 (transform only) → 1.000 (with clamp). Agreement with depth normals is still only median dot 0.74 (v7: 0.957), so the
v5 normals stay approximate; the clamp hides back-facing pixels but does not correct them.

## v7.2 (2026-10-20): v7 is the default

**Default switch.**
- `TruthCrowd.cpp` loads `crowd_assets_v7.json` unless `-TTCrowdAssetsV5` or an older set's flag is given. `-TTCrowdAssetsV7` is
  still accepted, as a no-op.
- `run_crowd_clip.py --assets` now defaults to v7, and v5 passes `-TTCrowdAssetsV5`. `run_dataset_export.py --crowd-assets v5` passes
  `-TTCrowdAssetsV5`.
- The default manifests of the harness, `audit_crowd_footslide.py` and `audit_crowd_tracks.py` are v7.
- Checks: `clip_humans72` without flags logs `READY assets=v7`; `clip_humans72_v5` with `--assets v5` logs `READY assets=v5`.

**Hats.** The v5 hats and bike helmets are not fitted to Rocketbox heads; they floated as discs and plates. With the manifest field
`hats_fitted: false` (bake → import → runtime and harness, `NOHATS`), crowd_v7 agents get no hats. The random draws are kept, so the
rest of each person's appearance is unchanged. v5 keeps its hats (554 in the Denver harness run). Next step: a head-bone anchor plus a
per-avatar scalp offset.

**Slide.** In side / back cycles the body turns slowly, at most 0.5 rad off its target facing at ≤ 0.35 rad/s, so that the cycle's
baked stride vector points along the actual motion. Off-axis motion otherwise filled the foot-lock offset up to its cap.
- Denver: slow 8.71 → 8.45 cm, standing 12.42 → 12.09 cm.
- A stronger variant (0.8 rad at 0.6 rad/s) measured far worse (slow 33 cm), because planted feet twist.
- The full velocity-direction blend space (forward / side / back, phase-synchronised; 100STYLE) and phase-matched walk ↔ stand
  transitions remain the next step.

**Hair.**
- Cards use TAA-dithered coverage (DitherTemporalAA on alpha × 1.25) in place of a hard 0.4 alpha clip.
- Painted scalp hair is tinted towards the cards' mean colour (`hair_card_rgb`, `CardColor` / `ScalpLum` / `CardMix` 0.85 on the head
  material instances). Light cards over a dark painted scalp read as stripes through the gaps between cards.

**Trailing-foot streak: found and fixed.** The VAT WPO offset was transformed with a 'Local → World' Transform. In the Nanite raster
stage that rotated the vertex offsets of fast-swinging limbs by the wrong transform, so trailing feet were stretched into long ground
streaks. It is now 'Instance & Particle' space, as for the normals.

How it was isolated:
- clean baked VAT rows (decoded in Python for the exact pose blends of the streaking agents);
- streak still present without motion blur, with TSR off, and with the previous-frame pose data equal to the current one;
- gone with the instance-space WPO.

Independent check: person label normals vs depth-derived normals, median dot 0.957 → 0.984 (`clip_humans72d`).

Still open: one walker (female_adult_02, `humans72d_close`) shows skin-coloured shards around both hands in some frames. Its baked
rows are clean, and column neighbours at the hands differ by < 12 cm.

**Diagnostics.**
- `run_crowd_clip.py --no-motion-blur` and `--cvar "name value"` (through `run_dataset_export.py --motion-blur-quality / --cvar`).
- Console variable `tt.Crowd.PrevPose` (0 = the previous-frame pose data for motion vectors equals the current frame's).

### Clips (v7.2, default assets, no flags)

- `crowd_humans72_v6_vs_v72.mp4` (+ `.png`): v6 on the left, `clip_humans72d` on the right. `READY assets=v7`, replay 0 mismatched,
  audit passed. Person normals front-facing 1.000 / 1.000; depth agreement median 0.984. Rendered-track slide p95: stepping 4.4,
  free 2.6, slow 8.4, standing 9.1 cm.
- Close-up still: `crowd_humans72_closeup.png` (from `crowd_humans72d_close`): no hats, no leg streaks.
- v5 opt-in: `clip_humans72_v5` logs `READY assets=v5`.

### Harness (20 s, seed 42)

| | v5 | v7.2 |
|---|---|---|
| Denver stepping / free / slow / standing p95 | 7.0 / 3.6 / 29.9 / 47.3 cm | 4.7 / 2.7 / 8.5 / 12.1 cm |
| Nairobi stepping / free / slow / standing p95 | (v6) 3.4 / 2.7 / 15.8 / 40.0 cm | 3.1 / 2.3 / 6.7 / 8.5 cm |
| replay mismatches / overlaps / audit | 0 / 0 / pass | 0 / 0 / pass |

The v5 initial checksum is unchanged (8273632164318061376).

## v7.3 (2026-10-20): hems, hand shards, hats, 100STYLE

**Hem / edge sawtooth (garment recolour masks).**
- Cause: v7.1 classified each UV triangle as top / bottom / shoes by its vertices' dominant bone. Islands crossing the hip line
  (waistbands, shirt hems, cuffs) got triangle-by-triangle borders, so part of the garment kept its captured colour in a sawtooth
  pattern. A per-region MaxFilter also let regions overlap and left gaps at island borders.
- Fix (`tools/crowd_v7_textures.py`):
  - one region per UV island (area-weighted vote);
  - a single label map, dilated 12 texels into the empty atlas (no hard mask edge for filtering / mips);
  - islands that are mostly skin (mean skin mask > 0.35: bare legs / arms) are not recoloured (the pale / greenish knee band).

**Hand shards (female_adult_02 and others).** The cause is Nanite runtime simplification. It collapses tiny finger triangles and
interpolates the VAT column UV, so collapsed vertices read other vertices' offsets. Evidence: gone with
`r.Nanite.MaxPixelsPerEdge 0.1` (`clip_humans73a_close_nanite`). Fix: crowd v7 meshes are imported **without Nanite** (plain
instanced static meshes, 3.4–6k vertices each). Render time is unchanged: close-up 3 min 50 s, 8 s crossing clip 17 min.

**Hats.**
- Fitted to the scalp: `scalp_top_m` / `scalp_radius_m` come from the Head-material vertices only (no hair cards). These are measured
  in the bake (`scalp_metrics`) and backfilled for the current bake from the reference meshes.
- The runtime places hats at the scalp top along the head bone's up axis, sized by the scalp radius. v7.2's radius included hair
  volume (0.17 m for long hair vs 0.11–0.13 m scalp).
- `hats_fitted` is true again, so caps, beanies, sun hats and bike helmets are back.

**Clips.**
- Close-up still: `crowd_humans73_closeup.png` (`clip_humans73c_close`): hats on scalps, clean hems, no hand shards. One leg island
  of the red-dress avatar keeps a faint pale knee band (its skin share is below the 0.35 cut).
- Side by side: `crowd_humans73_v6_vs_v73.mp4` / `.png` (`clip_humans73c`, default assets).
- Checks: person normals 1.000 / 1.000, replay 0 mismatched, audit passed; slide p95 stepping 4.4, free 2.6, slow 8.4, standing 9.1 cm.
- Harness: Denver / Nairobi / v5 checksums identical to v7.2; hats are back (Denver 505).

**Slide.** With the project owner's approval, 100STYLE (CC BY 4.0) is downloaded and pinned (`data/assets/crowd_v7/100style_sources.json`). A BVH
reader (`tools/bvh_100style.py`) gives the same landmarks as CMU, and the bake accepts `100style:<Style>_<kind>` clip sources.
Measured on the dev harness (3 avatars, Denver; slow / standing p95):

| Variant | Slow | Standing |
|---|---|---|
| CMU baseline | 9.25 cm | 12.52 cm |
| 100STYLE Neutral side / back | 9.67 cm | 13.71 cm |
| 100STYLE + stance-level settle | 10.47 cm | 14.11 cm |
| Phase-matched direction switches (canonical gait phase) | 10.26 cm | 11.54 cm |

None of these beat the current discrete switching, so none is shipped. The real gain needs a runtime blend space: forward / side /
back poses blended continuously by velocity direction, with the cycles phase-synchronised and FootLock solving per foot. That is
beyond the current two-pose VAT blend (A/B + C), and remains the next step.

## v7.4 (2026-10-20): per-foot lock with IK and re-plant (slide ≤ 5 cm)

**Cost estimate and choice.**
- A direction-grid bake (forward / side / back × speeds, phase-synchronised) would multiply the gait VAT rows by the grid size
  (≈ 3–5× the walk blocks, +1–2 GB of VAT for 75 outfits). It also needs a multi-row blend in the material (4+ row pairs) and still
  leaves blend-induced foot motion to fix.
- A per-foot lock layer costs one extra VAT row per avatar (leg weights) and 24 per-instance floats. It cancels stance-foot motion
  whatever the blend does. I chose the lock layer; the blend space stays possible later (100STYLE is wired into the bake).

**How it works.**
- Sim (`TruthCrowdSim`): each foot has a lock state, a pivot (heel or ball, whichever is lowest), a world anchor and an anchored yaw
  (heel → ball).
  - A foot locks when it plants in the blended pose.
  - A locked foot is drawn as a rigid 2-D fix of the pose foot: `R(rot)(Q − pivot) + pivot + T`. The pivot stays on its anchor and the
    foot keeps its yaw (side-step / back cycle switches, walk ↔ stand blends, body twists and speed mismatch no longer move it).
  - When the pivot switches during heel → toe roll, the foot re-anchors where it is drawn.
  - When the pose lifts the foot, the fix fades out over 0.3 s.
  - If a planted foot's fix grows past 12 cm or 0.5 rad standing (25 cm walking), it re-plants: a 0.3 s procedural step with a
    2–5 cm lift.
  - Lock and release times are kept, so render times inside a step use the right state. Without this, feet snapped at lift-off;
    finding it took slow from 6.8 to 2.1 cm.
- `FootCorr(agent, foot, alpha, t)` is a pure function of the state: renderer, tracks (`foot_[lr]_dx/dy/dz/rot/px/py`), harness and
  audit all evaluate it. It is part of snapshots, and replay has 0 mismatches.
- Bake: a leg-weight row per avatar (leg-chain skin weight × height falloff, 1 at the ankle → 0 at the hip).
- Material: the leg turns about the pivot by yaw × weight and shifts by T × weight. Inputs are pre-skinned position + VAT offset, plus
  instance-local fixes in custom data 32–43 (previous 44–55, for motion vectors).

**Fix sizes** (Denver, all walkers): translation p50 0.6 cm, p90 ≈ 4 cm, p99 ≈ 11 cm; yaw p90 ≈ 8–9°, p99 ≈ 23°. Re-plant lifts
happen on 0.6 % of frames. No visible leg stretch in the close-ups.

**Results (offline harness, 20 s, seed 42; p50 / p95).**

| | v5 | v7.3 | v7.4 |
|---|---|---|---|
| Denver stepping | 1.07 / 7.0 cm | — / 4.7 cm | 0.02 / **1.07** cm |
| Denver free walking | 0.96 / 3.6 cm | — / 2.7 cm | 0.02 / **0.83** cm |
| Denver slow walking | 3.07 / 29.9 cm | — / 8.45 cm | 0.04 / **2.09** cm |
| Denver standing | 9.23 / 47.3 cm | — / 12.1 cm | 0.12 / **2.33** cm |
| Nairobi stepping / free / slow / standing p95 | — | 3.1 / 2.3 / 6.7 / 8.5 cm | **0.74 / 0.62 / 1.87 / 2.34** cm |

Replay mismatches 0, overlaps 0, audits pass. Initial checksums are unchanged from v7.3 (Denver −7931498689701423793, Nairobi
3350591213627289117, v5 8273632164318061376).

**Rendered clip** (`clip_humans74`, Denver crossing, default assets, labels):
- `READY assets=v7`, replay 0 mismatched, audit passed.
- Person normals front-facing 1.000 / 1.000.
- Rendered-track slide p50 / p95: stepping 0.02 / 1.02, free 0.02 / 0.76, slow 0.04 / 2.0, standing 0.04 / 1.96 cm.
- Files: side by side `crowd_humans74_v6_vs_v74.mp4` / `.png`; close-up still `crowd_humans74_closeup.png` (`clip_humans74_close`).

**Knee band.** Garment masks now exclude skin with a hardened skin mask, with a quarter-scale closing that fills bright knees and
shins where the colour-based skin test fails (`crowd_v7_textures.py`). The red-dress avatar (female_adult_11) no longer gets a
pale / greenish knee band.

**Compile safety.** One WIP edit broke the shared editor build (a C4456 shadowing error in `TruthCrowd.cpp`; fixed within minutes).
`TruthCrowd.cpp` is now compile-checked with UBT under `ue_lock` before it stays in the tree.

## Known gaps

- Children are still few (4 avatars). Regional dress comes only from the Rocketbox catalogue, with a simple per-subregion prior.
- Facial animation has two states (blink, talk). There are no expressions or gaze.
- Fixed: the trailing-foot streak (v7.2, WPO space) and the hand shards (v7.3, Nanite simplification).
- Hats are fitted on the scalp (v7.3).
- Two avatars' hair reads as striped in close-ups. This persists with dithered card coverage and the scalp tint (v7.2), and looks like
  braided / cornrow styles with light cards. Swap their hair cards if the look is unwanted.
- VAT memory (v7): 2 pages of 6272 x 16345 + 6272 x 12142 texels (half RGBA position + RGBA8 normal), about 1.2 GB on the GPU. That is
  similar to v5 (no heavy-body pair).
