#include "../Source/TruthTracks/MotorClip.h"
#include <cassert>
#include <iostream>

template<class T> void append(std::vector<uint8_t>& bytes,const T& value){const auto* p=reinterpret_cast<const uint8_t*>(&value);bytes.insert(bytes.end(),p,p+sizeof(value));}
int main(){
    using namespace truthmotor;
    const Law law{.025,6000.,1.};
    // Numerical RK4 oracle, deliberately independent of the exponential solution.
    for(const State initial:std::vector<State>{{0.,0.,900.},{1.,700.,400.},{-2.,-100.,-800.},{20.,650.,650.}}){
        State numeric=initial;const double dt=1e-6;const int steps=200000;
        auto derivative=[&](double w){return std::clamp((initial.command-w)/law.tau,-law.acceleration,law.acceleration);};
        for(int i=0;i<steps;++i){const double k1=derivative(numeric.omega),w2=numeric.omega+dt*k1/2,k2=derivative(w2),w3=numeric.omega+dt*k2/2,k3=derivative(w3),w4=numeric.omega+dt*k3,k4=derivative(w4);
            numeric.angle+=dt*(numeric.omega+2*w2+2*w3+w4)/6;numeric.omega+=dt*(k1+2*k2+2*k3+k4)/6;}
        const auto analytic=advance(initial,law,dt*steps);assert(std::abs(analytic.angle-numeric.angle)<1e-6&&std::abs(analytic.omega-numeric.omega)<1e-6);}
    std::vector<uint8_t> bytes;const uint32_t magic=0x314d5454,version=1,count=2,ticks=30;const double step=1./120.;
    append(bytes,magic);append(bytes,version);append(bytes,count);append(bytes,ticks);append(bytes,step);
    for(const double spin:{1.,-1.}){append(bytes,law.tau);append(bytes,law.acceleration);append(bytes,spin);}
    State a{0.,300.,900.},b{0.,-400.,-800.};
    for(uint32_t i=0;i<ticks;++i){if(i==8)a.command=400.;if(i==5)b.command=-200.;
        for(const auto s:{a,b}){append(bytes,s.angle);append(bytes,s.omega);append(bytes,s.command);}a=advance(a,law,step);b=advance(b,law,step);}
    Clip clip;std::string error;assert(clip.load(bytes.data(),bytes.size(),error));State sample;
    assert(clip.at(1,.0031,sample));const auto expected=advance({0.,-400.,-800.},law,.0031);
    assert(std::abs(sample.angle-expected.angle)<1e-12&&std::abs(sample.omega-expected.omega)<1e-12);
    assert(!clip.at(2,0.,sample)&&!clip.at(0,-.01,sample)&&!clip.at(0,1.,sample));
    auto bad=bytes;double wrong=0.;std::memcpy(bad.data()+24+count*24+count*24,&wrong,sizeof(wrong));
    assert(!clip.load(bad.data(),bad.size(),error));assert(clip.count==0&&clip.samples.empty());
    assert(!clip.load(bytes.data(),bytes.size()-1,error));
    bad=bytes;wrong=0.;std::memcpy(bad.data()+24,&wrong,sizeof(wrong));assert(!clip.load(bad.data(),bad.size(),error));
    bad=bytes;wrong=1.;std::memcpy(bad.data()+24+24+16,&wrong,sizeof(wrong));assert(!clip.load(bad.data(),bad.size(),error));
    std::cout<<"TTM1 native analytic, numerical-oracle, subframe and malformed-stream checks passed\n";
}
