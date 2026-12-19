# Crowd v7 — sources, licences and attribution

Crowd v7 uses only sources whose terms allow rendered output to be used commercially and **as AI/ML training data**. Policy
`data/assets/release_policy.json` excludes NC, ND, SA and NoAI / training restrictions. the project owner confirmed this on 2026-10-19: "dont include the
stuff with bad licensing for this use case".

## Admitted sources

| Source | What we use | Licence / terms | Obligations | Local files (not committed) |
|---|---|---|---|---|
| **Microsoft Rocketbox Avatar Library**, https://github.com/microsoft/Microsoft-Rocketbox, commit `0943055db6ec570bcef9f2c8b41c9e5467c808f9` | 65 rigged, textured avatars (colour / normal / specular / opacity maps), their facial-blendshape twins (`*_facial.fbx`: eye blinks, jaw / viseme shapes; v7.1) and their motion-capture animation library (walks, runs, starts/stops, idles, sitting, turning in place, umbrella / phone idles) | **MIT** (licence updated Nov/Dec 2020, `LICENSE.md` in the repository) | Keep the MIT copyright and permission notice: "Copyright (c) 2020 Microsoft" plus the MIT text, copy at `Saved/AssetStaging/rocketbox/LICENSE.md`. Citation requested for research use: Gonzalez-Franco et al., "The Rocketbox library and the utility of freely available rigged avatars", Frontiers in Virtual Reality 2020, doi:10.3389/frvir.2020.561558 | `Saved/AssetStaging/rocketbox/` (file list, URLs and SHA-256 in `rocketbox_sources.json`) |
| **CMU Graphics Lab Motion Capture Database**, http://mocap.cs.cmu.edu/ | Side steps (subject 113 trial 18) and walking backwards (136_25), retargeted onto the Rocketbox skeleton. A further 80+ trials are downloaded for later use | FAQ: "The motion capture data may be copied, modified, or redistributed without permission." The home page also says the data is free for all uses and may be included in commercial products, but must not be resold directly, even in converted form | Acknowledgement: *"The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."* Do not sell the raw or converted motion files as such | `Saved/AssetStaging/mocap/cmu/` (`cmu_sources.json`) |
| **100STYLE Dataset** (Ian Mason, Sebastian Starke, Taku Komura), https://zenodo.org/records/8127870 | Downloaded 2026-10-20 (the project owner's approval). The Neutral style's side steps and walking backwards are wired into the bake (`tools/bvh_100style.py`, `100style:` clip sources) but **not used in the shipped v7.3 bake**: with today's discrete direction switching they measured worse than CMU. Kept for a blend-space runtime | **CC BY 4.0** | Credit: *"The 100STYLE Dataset - Ian Mason"*; state changes (retargeted to the Rocketbox skeleton, made cyclic, foot-locked) | `Saved/AssetStaging/mocap/100style/` (`100style_sources.json`: URL, MD5, SHA-256) |
| MakeHuman CC0 assets (crowd v2–v5) | Not used by v7 avatars. The v5 assets stay the default | CC0-1.0 | none | see `data/assets/crowd_v2/makehuman_sources.json` |
| Original procedural code (this repository) | Cycling / crawling / sneaking landmark poses (`tools/crowd_gait.py`) retargeted to the avatars; the bike (v5 geometry); the umbrella / helmet props | MIT (code) / CC0-1.0 (geometry) | none | — |

### Modification notice (Rocketbox, CMU)

The avatars are re-exported from Rocketbox FBX as static reference meshes. The bake adds a VAT texel UV channel and renames the
material slots. The source textures are copied byte for byte. v7.1 derives new files from them:

- colour-calibrated skin (`tools/crowd_v7_textures.py`; the Rocketbox skin is over-saturated towards orange);
- region masks: garment top / bottom / shoes, skin and painted hair.

The material recolours garments and hair per person. Two blendshape mixes (blink; talk = jaw open + "aa" viseme) are taken from the
`*_facial.fbx` avatars as vertex deltas in the head frame.

The animations are resampled, made in-place against a constant-velocity agent frame, and have their feet locked by leg IK. Idle feet
are matched to the walking stance. The short-step walk is derived from the slow walk by compressing the foot paths. Turns are stance
locked. The results are baked to vertex-animation textures (`tools/bake_crowd_v7_blender.py`).

CMU motions are converted to joint landmarks (`tools/cmu_amc.py`), scaled to the avatar's leg length, and retargeted by bone swings
plus leg IK.

## Evaluated and excluded (do not use)

Pages were read on 2026-10-19. Everything below is excluded for this use case.

| Source | Reason |
|---|---|
| Epic **MetaHuman** (in-engine MetaHuman Creator in UE 5.6+, Fab MetaHumans) | The Unreal EULA §6(e) and the MetaHuman licence FAQ (https://www.metahuman.com/license) forbid using MetaHuman characters or animation curves "to build or enhance any database or training or testing any artificial intelligence, machine learning…". This also covers rendered output "if crafted to replicate the functionality of MetaHuman" |
| Epic **City Sample Crowds** (https://www.fab.com/listings/903037e9-e1ac-4f41-96e8-1683c6fa7ad4), City Sample | Fab listing says "Allows usage with AI: No" (NoAI). The characters are adapted from MetaHumans |
| Epic **Game Animation Sample** (https://www.fab.com/listings/880e319a-a59e-4ed2-b268-b32dac7fa016) | Fab listing says "Allows usage with AI: No" (NoAI) |
| **Mixamo** (Adobe) | The Mixamo Additional Terms forbid using output to "create, train, test" AI/ML systems |
| Renderpeople free models | Computer-vision / ML use needs a separately purchased ML licence |
| Bandai Namco Research Motion Dataset | CC BY-NC 4.0 |
| Ubisoft LaFAN1, ZeroEGGS | CC BY-NC-ND 4.0 |
| Motorica Dance Dataset, SMPL / SMPL-X, AMASS, Human3.6M | Non-commercial research licences |

## Candidates for later (admissible, not yet used)

- **MakeHuman / MPFB2 CC0 asset packs** (https://static.makehumancommunity.org/assets/assetpacks.html). Contents: system assets (skins, hair, eyebrows, eyelashes, clothes), Skins 01/02, Shirts 01, Pants 01, Shoes 01. Licence CC0. The CC-BY packs need attribution.
