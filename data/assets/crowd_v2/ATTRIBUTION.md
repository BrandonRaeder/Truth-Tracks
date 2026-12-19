# Crowd v2 asset sources

| Asset | Source | Licence | Notes |
|---|---|---|---|
| Body base mesh, macro morph targets (gender/age/muscle/weight + default ethnic mix), default skeleton weights | MakeHuman, github.com/makehumancommunity/makehuman @ a8bc2d54ff0ac92e78ff71431b1023eda42bf482 (`makehuman/data/3dobjs/base.obj`, `targets/macrodetails/*`, `rigs/default.mhskel`, `rigs/default_weights.mhw`) | CC0-1.0 (LICENSE.ASSETS.md; explicit CC0 release, September 2020; copyright holders at release: Data Collection AB, Joel Palmius, Jonas Hauquier; targets originally by Manuel Bastioni) | Fetched by `tools/fetch_makehuman_cc0.py`; per-file SHA-256 in `makehuman_sources.json`. No MakeHuman/MPFB code is used or executed (`tools/makehuman_macro.py` re-implements the macro blend). Credit given voluntarily. |
| Garments (tops, trousers/shorts, skirts, dresses, jackets, coats, hair shells) | Original procedural geometry, `tools/bake_crowd_v2_blender.py` (skirts/coat skirts reshape the CC0 MakeHuman skirt helper) | CC0-1.0 | |
| Accessories (cap, beanie, sun hat, backpack, shoulder bag, umbrella) | Original procedural geometry, `tools/bake_crowd_v2_blender.py` | CC0-1.0 | |
| Walk/idle poses | Original gait model `tools/crowd_gait.py` | MIT | |

No CC-BY, ShareAlike or login-gated (e.g. Mixamo) content is used. Scene data consumed at preparation time (not
redistributed with the assets): OpenStreetMap footways, transit stops, benches and shop/amenity nodes (ODbL-1.0,
© OpenStreetMap contributors) and the Koppen-Geiger climate classes referenced by each scene's ecology evidence
(Beck et al. 2023, doi:10.6084/m9.figshare.21789074.v2).
