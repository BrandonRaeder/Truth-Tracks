// Original TruthTracks crest spray appearance math, MIT. SI/ENU, no engine clock.
// Optical scenario overlay only: not overturning geometry or breaking forces.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace truthbreaker {
constexpr double BucketS=.25,LifetimeS=2.,CellM=14.,RadiusM=250.,Gravity=9.80665;
constexpr int MaxRibbons=2048,AgeBuckets=8;
inline uint64_t hash(uint64_t x){x+=0x9e3779b97f4a7c15ull;x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);}
inline double unit(uint64_t key){return (double(hash(key)>>11)+.5)/9007199254740992.;}
inline uint64_t key(int64_t x,int64_t y,int64_t bucket,uint32_t seed){return hash(uint64_t(x)^0x92e4a68d975b3ac1ull)^hash(uint64_t(y)^0xe2a80d91fa34b755ull)^hash(uint64_t(bucket)^0x63c549f3aa275ef1ull)^hash(seed);}
inline int64_t bucket(double t){return int64_t(std::floor(t/BucketS));}
inline double site(int64_t cell,uint64_t k){return (double(cell)+.12+.76*unit(k))*CellM;}
// A concave, elevated patch with neighbouring steepness is an optical onset
// proxy. This is deliberately not a calibrated whitecap probability relation.
inline double crest_weight(double eta,double rms,double before,double after,double step,double slope_rms){
    if(!(rms>.0001)||!(step>0))return 0;
    const double curvature=(2*eta-before-after)/(step*step);
    const double steepness=std::max(std::abs(eta-before),std::abs(eta-after))/step;
    if(curvature<=0||eta<.20*rms)return 0;
    const double elevated=std::clamp((eta/rms-.20)/1.25,0.,1.);
    const double steep=std::clamp((steepness-std::max(.035,.20*slope_rms))/std::max(.06,.65*slope_rms),0.,1.);
    return std::sqrt(elevated*steep);
}
inline double envelope(double age){if(age<0||age>=LifetimeS)return 0;return (.45+.55*std::min(age/.12,1.))*std::pow(1-age/LifetimeS,1.5);}
struct Flight {double drift,up,vertical_speed;};
inline Flight flight(double age,double wind,double launch){return {.18*wind*age,launch*age-.5*Gravity*age*age,launch-Gravity*age};}
inline double snap_offset(double along_slope,double eta,double before,double after,double step){const double second=(before-2*eta+after)/(step*step);return second<-.00001?std::clamp(-along_slope/second,-CellM*.45,CellM*.45):0.;}
}
