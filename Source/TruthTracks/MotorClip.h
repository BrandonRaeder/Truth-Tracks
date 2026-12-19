#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// Original analytic motor replay. Radians, seconds, signed FLU rotation.
namespace truthmotor {
struct State {double angle=0,omega=0,command=0;};
struct Law {double tau=.025,acceleration=6000,spin=1;};
inline State advance(State state,const Law& law,double time) {
    const double delta=state.command-state.omega,sign=delta>=0?1.:-1.;
    const double linear=std::min(time,std::max(0.,(std::abs(delta)-law.acceleration*law.tau)/law.acceleration));
    state.angle+=state.omega*linear+.5*sign*law.acceleration*linear*linear;
    state.omega+=sign*law.acceleration*linear;
    const double rest=time-linear;
    if(rest>0){const double amplitude=state.command-state.omega,integral=-std::expm1(-rest/law.tau);
        state.angle+=state.command*rest-amplitude*law.tau*integral;state.omega+=amplitude*integral;}
    return state;
}
struct Clip {
    uint32_t count=0,ticks=0;double step=1./120.;std::vector<Law> laws;std::vector<State> samples;
    double duration() const{return ticks?(ticks-1)*step:0;}
    bool load(const uint8_t* bytes,size_t size,std::string& error) {
        count=ticks=0;laws.clear();samples.clear();size_t offset=0;
        auto read=[&](auto& v){if(offset>size||sizeof(v)>size-offset)return false;std::memcpy(&v,bytes+offset,sizeof(v));offset+=sizeof(v);return true;};
        auto fail=[&](const char* why){count=ticks=0;laws.clear();samples.clear();error=why;return false;};
        uint32_t magic=0,version=0;
        if(size>512ull*1024*1024||!read(magic)||magic!=0x314d5454||!read(version)||version!=1||!read(count)||count<1||count>128||!read(ticks)||ticks<2||ticks>432122||!read(step)||!std::isfinite(step)||std::abs(step-1./120.)>1e-14)return fail("Invalid TTM1 header");
        const size_t records=size_t(count)*ticks;
        if(size!=24+size_t(count)*24+records*24)return fail("TTM1 length mismatch");
        for(uint32_t i=0;i<count;++i){double v[3];if(!read(v)||!std::isfinite(v[0])||v[0]<.005||v[0]>.5||!std::isfinite(v[1])||v[1]<100||v[1]>50000||(v[2]!=1&&v[2]!=-1))return fail("Invalid motor law");laws.push_back({v[0],v[1],v[2]});}
        samples.reserve(records);
        for(size_t i=0;i<records;++i){double v[3];if(!read(v))return fail("Truncated motor state");
            for(double x:v)if(!std::isfinite(x))return fail("Nonfinite motor state");
            const auto& law=laws[i%count];
            if(std::abs(v[0])>1e7||std::abs(v[1])>1047||std::abs(v[2])>1047||v[1]*law.spin<0||v[2]*law.spin<0)return fail("Motor speed/sign outside bounds");
            if(i>=count){const auto predicted=advance(samples[i-count],law,step);if(std::abs(predicted.angle-v[0])>1e-7||std::abs(predicted.omega-v[1])>1e-8)return fail("Motor trajectory violates declared dynamics");}
            samples.push_back({v[0],v[1],v[2]});}
        return true;
    }
    bool at(size_t track,double time,State& result) const {
        if(track>=count||!std::isfinite(time)||time< -1e-9||time>duration()+1e-9)return false;
        const double f=std::clamp(time/step,0.,double(ticks-1));const size_t i=std::min(size_t(f),size_t(ticks-2));
        result=advance(samples[i*count+track],laws[track],(f-i)*step);return true;
    }
};
}
