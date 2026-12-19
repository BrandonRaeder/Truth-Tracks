#pragma once
#include "TrafficCore.h"
#include <cstdint>
#include <cstring>
#include <string>

namespace truthclip {
using truthtraffic::Vec;
struct Sample {double time=0;Vec position,velocity;double yaw=0;};
struct Clip {
    double step=.01;
    std::vector<std::vector<Sample>> targets;
    bool load(const uint8_t* bytes,size_t size,std::string& error) {
        targets.clear();size_t offset=0;
        auto read=[&](auto& value) {if(sizeof(value)>size-offset)return false;std::memcpy(&value,bytes+offset,sizeof(value));offset+=sizeof(value);return true;};
        auto fail=[&](const char* why){targets.clear();error=why;return false;};
        uint32_t magic=0,version=0,count=0,ticks=0;
        if(size>512ull*1024*1024 || !read(magic)||magic!=0x31545454||!read(version)||version!=1||!read(count)||count<1||count>500||!read(ticks)||ticks<2||ticks>360002||!read(step)||step!=.01)return fail("Invalid TTT1 header");
        targets.resize(count);
        for(uint32_t tick=0;tick<ticks;++tick) {
            uint32_t active=0,previous=0;
            if(!read(active)||active>count)return fail("Invalid active count");
            for(uint32_t j=0;j<active;++j) {
                uint32_t id=0;double values[7];
                if(!read(id)||id>=count||(j&&id<=previous)||!read(values))return fail("Truncated or unordered traffic record");
                previous=id;
                for(double value:values)if(!std::isfinite(value))return fail("Nonfinite traffic record");
                if(std::abs(values[0])>100000||std::abs(values[1])>100000||std::abs(values[2])>12000)return fail("Traffic position outside supported bounds");
                targets[id].push_back({tick*step,{values[0],values[1],values[2]},{values[3],values[4],values[5]},values[6]});
            }
        }
        if(offset!=size)return fail("Unexpected trailing traffic bytes");
        return true;
    }
    bool at(size_t id,double time,Sample& result) const {
        if(id>=targets.size()||!std::isfinite(time))return false;
        const auto& s=targets[id];if(s.empty()||time<s.front().time-1e-9||time>s.back().time+1e-9)return false;
        auto upper=std::lower_bound(s.begin(),s.end(),time,[](const Sample& a,double t){return a.time<t;});
        if(upper!=s.end()&&std::abs(upper->time-time)<1e-9){result=*upper;return true;}
        if(upper==s.end()||upper==s.begin())return false;
        const auto& a=*(upper-1);const auto& b=*upper;double h=b.time-a.time;
        if(h>step*1.01)return false; // Do not interpolate across absence/out-of-tile gaps.
        double t=(time-a.time)/h,t2=t*t,t3=t2*t;
        result.time=time;
        result.position=a.position*(2*t3-3*t2+1)+a.velocity*(h*(t3-2*t2+t))+b.position*(-2*t3+3*t2)+b.velocity*(h*(t3-t2));
        result.velocity=(a.position*(6*t2-6*t)+a.velocity*(h*(3*t2-4*t+1))+b.position*(-6*t2+6*t)+b.velocity*(h*(3*t2-2*t)))*(1/h);
        result.yaw=a.yaw+t*std::atan2(std::sin(b.yaw-a.yaw),std::cos(b.yaw-a.yaw));
        return true;
    }
};
}
