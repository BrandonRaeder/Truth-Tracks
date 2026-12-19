#pragma once
#include <cmath>
#include <cstdint>

namespace truthgrass {
constexpr double Spacing=.6,SelectionRadius=24.,FootprintRadius=.55;
constexpr int MaxCandidates=7000;
inline uint32_t hash(int x,int y) {
    uint32_t v=uint32_t(x)*0x8da6b343u^uint32_t(y)*0xd8163841u^20261011u;
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
inline double unit(uint32_t x){return (x&0xffffffu)/16777216.;}
struct Candidate {int x,y;double east,north,yaw,scale,random;};
inline Candidate candidate(int x,int y) {
    const auto h=hash(x,y);
    return {x,y,(x+.5+(unit(h)-.5)*.45)*Spacing,(y+.5+(unit(h^0x523c31u)-.5)*.45)*Spacing,
            unit(hash(y,x))*360,.85+.3*unit(h^0xb3845fu),unit(h^0xc31274u)};
}
inline double sway(double time,double east,double north,double random) {
    // Unreal world Y is south. This matches the shader's spatial phase.
    const double phase=east*.35-north*.21+random*6.28318530718;
    return .65*std::sin(time*2.3+phase)+.35*std::sin(time*4.7+phase*1.71);
}
}
