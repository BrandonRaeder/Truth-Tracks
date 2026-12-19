// Original TruthTracks storm appearance math, MIT. No engine/frame clock.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace truthstorm {
constexpr double Pi=3.14159265358979323846;
inline uint64_t hash(uint64_t x){x+=0x9e3779b97f4a7c15ull;x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);}
inline double unit(uint64_t key){return (double(hash(key)>>11)+.5)/9007199254740992.;}
inline uint64_t cell_key(int64_t x,int64_t y,int64_t z,uint32_t seed){return hash(uint64_t(x)^0x76221993ac0357bdull)^hash(uint64_t(y)^0x6b4fd12808d739cbull)^hash(uint64_t(z)^0x7eb48a3647de3239ull)^hash(seed);}
struct Axis {int64_t shift,center;double phase;};
inline Axis axis(double camera,double velocity,double time,double cell){const double displacement=velocity*time;const int64_t shift=int64_t(std::floor(displacement/cell));const double phase=displacement-double(shift)*cell;return {shift,int64_t(std::floor((camera-phase)/cell)),phase};}
inline double pulse_integral(double time,double start,double duration){double x=std::clamp(time-start,0.,duration);return .5*x-duration/(4*Pi)*std::sin(2*Pi*x/duration);}
inline double pulse(double time,double start,double duration){double x=(time-start)/duration;return x>0&&x<1?.5-.5*std::cos(2*Pi*x):0.;}
inline double flash_mean(double time,double bin,double start){
    double sum=0;const double offset[]={0,.115,.195},duration[]={.075,.045,.06},weight[]={1,.55,.28};
    for(int i=0;i<3;++i)sum+=weight[i]*(bin>0?(pulse_integral(time+bin*.5,start+offset[i],duration[i])-pulse_integral(time-bin*.5,start+offset[i],duration[i]))/bin:pulse(time,start+offset[i],duration[i]));
    return std::clamp(sum,0.,1.);
}
inline double event_time(int64_t event,double rate,uint32_t seed){return (.8+double(event)+.12*unit(hash(uint64_t(event))^hash(seed)))/rate;}
}
