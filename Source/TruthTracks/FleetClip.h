#pragma once
#include "TrafficCore.h"
#include <cstdint>
#include <cstring>
#include <string>

namespace truthfleet {
using truthtraffic::Vec;
struct Quat {double x=0,y=0,z=0,w=1;};
inline double dot(Quat a,Quat b){return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
inline Quat interpolate(Quat a,Quat b,double t) {
    double d=dot(a,b);if(d<0){b={-b.x,-b.y,-b.z,-b.w};d=-d;}
    double u=1-t,v=t;
    if(d<.9995){double angle=std::acos(std::clamp(d,-1.,1.));u=std::sin((1-t)*angle)/std::sin(angle);v=std::sin(t*angle)/std::sin(angle);}
    Quat q{a.x*u+b.x*v,a.y*u+b.y*v,a.z*u+b.z*v,a.w*u+b.w*v};double n=std::sqrt(dot(q,q));return {q.x/n,q.y/n,q.z/n,q.w/n};
}
struct Sample {Vec position,velocity;Quat rotation;Vec angularVelocity;};
struct Clip {
    uint32_t count=0,ticks=0;double step=1./120.;std::vector<Sample> samples;
    double duration() const{return ticks>0?(ticks-1)*step:0;}
    bool load(const uint8_t* bytes,size_t size,std::string& error) {
        count=ticks=0;samples.clear();size_t offset=0;
        auto read=[&](auto& value){if(sizeof(value)>size-offset)return false;std::memcpy(&value,bytes+offset,sizeof(value));offset+=sizeof(value);return true;};
        auto fail=[&](const char* why){samples.clear();count=ticks=0;error=why;return false;};
        uint32_t magic=0,version=0;
        if(size>512ull*1024*1024||!read(magic)||magic!=0x31465454||!read(version)||version!=1||!read(count)||count<1||count>32||!read(ticks)||ticks<2||ticks>432122||!read(step)||std::abs(step-1./120.)>1e-14||!std::isfinite(step))return fail("Invalid TTF1 header");
        const size_t records=size_t(count)*ticks;
        if(size!=24+records*13*sizeof(double))return fail("TTF1 length differs from declared dimensions");
        samples.reserve(records);
        for(size_t i=0;i<records;++i) {
            double v[13];if(!read(v))return fail("Truncated TTF1 record");
            for(double n:v)if(!std::isfinite(n))return fail("Nonfinite TTF1 state");
            if(std::abs(v[0])>100000||std::abs(v[1])>100000||std::abs(v[2])>20000)return fail("Fleet position outside supported bounds");
            Sample s{{v[0],v[1],v[2]},{v[3],v[4],v[5]},{v[6],v[7],v[8],v[9]},{v[10],v[11],v[12]}};
            if(s.velocity.norm()>1000||s.angularVelocity.norm()>20||std::abs(dot(s.rotation,s.rotation)-1)>1e-6)return fail("Invalid fleet velocity or orientation");
            samples.push_back(s);
        }
        return true;
    }
    bool at(size_t id,double time,Sample& result) const {
        if(id>=count||!std::isfinite(time)||time< -1e-9||time>duration()+1e-9)return false;
        double coordinate=std::clamp(time/step,0.,double(ticks-1));size_t index=std::min(size_t(coordinate),size_t(ticks-2));double t=coordinate-index,t2=t*t,t3=t2*t;
        const auto& a=samples[index*count+id];const auto& b=samples[(index+1)*count+id];
        result.position=a.position*(2*t3-3*t2+1)+a.velocity*(step*(t3-2*t2+t))+b.position*(-2*t3+3*t2)+b.velocity*(step*(t3-t2));
        result.velocity=(a.position*(6*t2-6*t)+a.velocity*(step*(3*t2-4*t+1))+b.position*(-6*t2+6*t)+b.velocity*(step*(3*t2-2*t)))*(1/step);
        result.rotation=interpolate(a.rotation,b.rotation,t);result.angularVelocity=a.angularVelocity*(1-t)+b.angularVelocity*t;return true;
    }
};
}
