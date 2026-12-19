// Original TruthTracks implementation, MIT. Scenario defaults, not measured weather.
#pragma once
namespace truthcloudpreset {
struct Values {double coverage,base_m,thickness_m,extinction_per_m,cirrus_coverage;};
inline constexpr Values presets[]={{0,1500,2500,.02,.15},{.45,1500,2500,.02,.15},{.85,1200,800,.012,.05},{.95,700,6500,.04,.25},{.55,8000,1200,.002,0}};
inline const Values* get(int preset){return preset>=0&&preset<5?&presets[preset]:nullptr;}
// Density V2 (model 2) scenario defaults. Index: 0 clear, 1 cumulus (mediocris),
// 2 stratocumulus, 3 cumulonimbus storm, 4 cirrus sky, 5 fair-weather cumulus,
// 6 broken cumulus, 7 overcast stratus. Cirrus deck base/thickness stay the
// Settings defaults (8000/1200 m) unless overridden.
inline constexpr Values presets_v2[]={{0,1500,2500,.03,0},{.55,1300,1800,.035,.12},{.85,900,700,.035,0},{.70,800,9000,.05,.30},
    {.18,1100,900,.03,.60},{.40,1100,1100,.03,.10},{.70,1300,2600,.04,.15},{1.,600,1200,.045,0}};
// Density V3 (model 3): same indices; coverage is the projected main-deck fraction
// (baked quantile table), extinction in the 0.05-0.08 /m range of real cumulus; stratiform decks use
// lower values so the engine's multiple-scattering approximation still transmits some diffuse sunlight.
inline constexpr Values presets_v3[]={{0,1500,2500,.06,0},{.40,1300,1800,.06,.10},{.85,900,700,.02,0},{.55,800,9000,.08,.30},
    {.10,1100,900,.05,.60},{.25,1100,1100,.05,.08},{.65,1300,2600,.07,.15},{1.,600,1200,.015,0}};
inline const Values* get(int preset,int model){return model>=2&&model<=4?(preset>=0&&preset<8?&(model>=3?presets_v3:presets_v2)[preset]:nullptr):model==1?get(preset):nullptr;}
// Default density model for a preset when none is requested: the accepted storm stays V1; others use V4.
inline int default_model(int preset){return preset==3?1:4;}
}
