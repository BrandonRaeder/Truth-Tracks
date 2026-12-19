# Crowd v3 asset and data sources

| Asset / data | Source | Licence | Notes |
|---|---|---|---|
| Body base mesh, UV atlas, macro morph targets, default skeleton weights | MakeHuman, github.com/makehumancommunity/makehuman @ a8bc2d54ff0ac92e78ff71431b1023eda42bf482 (same files as crowd v2, `data/assets/crowd_v2/makehuman_sources.json`) | CC0-1.0 | v3 additionally uses the base mesh's own UV coordinates (`vt` records of `base.obj`). No MakeHuman code, skins or other image assets are used. |
| Garments, hair shells | Original procedural geometry (`tools/bake_crowd_v2_blender.py`, re-used by `tools/bake_crowd_v3_blender.py`) | CC0-1.0 | |
| Skin / face / hand / eye / hair detail atlas `T_CrowdV3_Detail` | Original procedural texture, `tools/crowd_skin_atlas_v3.py` (noise + 3D landmark masks rasterised through the MakeHuman UV atlas) | CC0-1.0 | Tone-neutral masks; colours are per agent at runtime. |
| Vertex animation textures `T_CrowdV3_VAT_P/N` | Baked by `tools/bake_crowd_v3_blender.py` from the original gait model `tools/crowd_gait.py` | CC0-1.0 (data) / MIT (code) | |
| Bench, cafe chair, cafe table | Original procedural geometry, `tools/bake_crowd_v3_blender.py` | CC0-1.0 | |
| Adult stature by country and sex | NCD Risk Factor Collaboration (2016), *A century of trends in adult human height*, eLife 5:e13410, doi:10.7554/eLife.13410; country CSV from ncdrisc.org | CC BY 4.0 (open-access article) - attribution: NCD Risk Factor Collaboration (NCD-RisC) | Only derived per-country means (birth cohorts 1996 and 1950) are stored, `data/crowd_v3/population_stats_v1.json` (source URL + SHA-256 recorded). |
| Adult BMI distribution by country and sex | NCD Risk Factor Collaboration (2026), adult BMI age-standardised country estimates (Nature 2026), ncdrisc.org downloads | Published open statistics; attribution NCD-RisC. The download page itself carries a generic copyright footer and no explicit data licence, so only derived band prevalences are stored. | Prevalence in 7 BMI bands, latest year. |
| Skin-tone / hair-colour mixtures | Authored coarse priors per UN subregion, `data/crowd_v3/appearance_priors_v1.json` | CC0-1.0 | Documented modelling assumptions (no open per-country dataset exists); see the file's `status`. |
| Country polygons | Natural Earth admin-0 (via `tools/country_lookup_v1.py`) | Public domain | |

No CC-BY-SA, NC, login-gated (e.g. Mixamo) or photographic skin content is used. Scene data consumed at preparation time
(not redistributed with the assets): OpenStreetMap benches, outdoor seating, transit stops (ODbL-1.0, (c) OpenStreetMap contributors)
and the scene's own lane_traffic_v1 replay.
