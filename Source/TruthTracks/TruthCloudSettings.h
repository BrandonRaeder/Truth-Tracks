#pragma once
// Original TruthTracks cloud-scenario math, MIT. All distances are metres.
// Georeferenced local ENU noise offsets are scenario anchors, not observations
// or a globally continuous atmospheric circulation model.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace truthcloud {
constexpr double Pi=3.14159265358979323846;
constexpr std::array<double,3> PeriodsM{32768.,4096.,512.};
struct Settings {
    int preset=0,quality=1;int32_t seed=42;
    // 1: accepted V1 density (presets 0..4). 2: density V2, 3: density V3 (presets 0..7, see CloudAppearancePresets.h).
    int model=1;
    double coverage=.45,base_m=1500,thickness_m=2500,extinction_per_m=.02;
    double wind_mps=10,wind_from_deg=270;
    double cirrus_coverage=.15,cirrus_base_m=8000,cirrus_thickness_m=1200;
};
inline bool finite_range(double value,double low,double high) {return std::isfinite(value)&&value>=low&&value<=high;}
inline bool valid(const Settings& p) {
    return (p.model>=1&&p.model<=4)&&p.preset>=0&&p.preset<=(p.model>=2?7:4)&&p.quality>=0&&p.quality<=2&&finite_range(p.coverage,0,1)&&
        finite_range(p.base_m,0,20000)&&finite_range(p.thickness_m,100,20000)&&finite_range(p.extinction_per_m,0,.15)&&
        finite_range(p.wind_mps,0,100)&&finite_range(p.wind_from_deg,0,360)&&
        finite_range(p.cirrus_coverage,0,1)&&finite_range(p.cirrus_base_m,1000,24000)&&finite_range(p.cirrus_thickness_m,100,10000);
}
inline double wrap(double value) {return value-std::floor(value);}
inline uint32_t hash(uint32_t value) {value^=value>>16;value*=0x7feb352du;value^=value>>15;value*=0x846ca68bu;value^=value>>16;return value;}
inline std::array<double,3> wind_velocity(double speed,double from_deg) {
    const double angle=from_deg*Pi/180.;return {-speed*std::sin(angle),-speed*std::cos(angle),0};
}
inline std::array<double,3> geographic_anchor(double latitude,double longitude,double altitude) {
    // A bounded, date-line-continuous geographic scenario anchor. Local density
    // still uses ENU coordinates; this is not a common ECEF advection field.
    const double lat=latitude*Pi/180.,lon=longitude*Pi/180.,radius=6371000.;
    return {radius*std::cos(lat)*std::cos(lon),radius*std::cos(lat)*std::sin(lon),radius*std::sin(lat)+altitude};
}
inline std::array<std::array<double,3>,3> phases(const Settings& p,double time,double latitude,double longitude,double altitude) {
    const auto anchor=geographic_anchor(latitude,longitude,altitude),velocity=wind_velocity(p.wind_mps,p.wind_from_deg);
    std::array<std::array<double,3>,3> result{};
    for(int band=0;band<3;++band)for(int axis=0;axis<3;++axis) {
        const uint32_t key=uint32_t(p.seed)^hash(uint32_t(band*3+axis)*0x9e3779b9u+0xa511e9b3u);
        const double seed_offset=(double(hash(key))+.5)/4294967296.;
        result[band][axis]=wrap((anchor[axis]-velocity[axis]*time)/PeriodsM[band]+seed_offset);
    }
    return result;
}
inline std::array<double,2> layer_bounds(const Settings& p) {
    double bottom=p.base_m,top=p.base_m+p.thickness_m;
    // V1 type 4 puts cirrus in the main deck; V2 keeps a separate upper deck for every type.
    if(p.preset>0&&(p.model>=2||p.preset<4)&&p.cirrus_coverage>0){bottom=std::min(bottom,p.cirrus_base_m);top=std::max(top,p.cirrus_base_m+p.cirrus_thickness_m);}
    return {bottom,top};
}
struct Quality {double view,reflection,shadow,shadow_reflection,trace_km,shadow_km;};
inline Quality quality(int value,bool dataset) {
    if(dataset)value=2;
    if(value==0)return {.5,.1,.5,.1,60,3};
    if(value==1)return {1.,.25,1.,.25,100,5};
    return {2.,.75,2.,.5,160,8};
}
// V2 keeps the requested level in datasets (V1 forces level 2): fast/balanced/high
// = 192/384/768 primary samples per 15 km (engine base 96) with shutter-averaged
// blue-noise jitter. Interactive levels stay cheap.
inline Quality quality_v2(int value,bool dataset) {
    if(dataset){if(value==0)return {2.,.75,2.,.5,120,8};if(value==1)return {4.,.75,3.,.5,160,10};return {8.,1.,4.,1.,200,12};}
    if(value==0)return {.5,.1,.5,.1,60,3};
    if(value==1)return {1.,.25,1.,.25,100,6};
    return {2.,.75,2.,.5,160,8};
}
// V3: same view budgets as V2; the sun self-shadow ray covers 3/4/5 km (fast/balanced/high) instead of 8-12 km so its
// 16-30 quadratic samples resolve tower/base thickness without terraced shading (the engine does not jitter them).
inline Quality quality_v3(int value,bool dataset) {
    Quality q=quality_v2(value,dataset);q.shadow_km=std::min(q.shadow_km,value==0?3.:value==1?4.:5.);return q;
}
// Cirrus fibre axis index (0..7) for the V2 shader: nearest of eight integer
// lattice directions to the downwind ENU bearing (fibres lie along the wind).
inline int fiber_direction(double wind_from_deg) {
    const double toward=std::fmod(wind_from_deg+180.,360.),enu=std::fmod(450.-toward,180.); // axis angle from east, mod 180
    static constexpr double Angles[8]={0.,26.565051177077994,45.,63.43494882292201,90.,116.56505117707799,135.,153.43494882292202};
    int best=0;double error=1e9;
    for(int k=0;k<8;++k){double d=std::fabs(enu-Angles[k]);d=std::min(d,180.-d);if(d<error){error=d;best=k;}}
    return best;
}
}
