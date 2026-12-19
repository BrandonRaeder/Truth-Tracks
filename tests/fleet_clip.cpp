#include "../Source/TruthTracks/FleetClip.h"
#include <cassert>
#include <iostream>
template<class T> void put(std::vector<uint8_t>& b,const T& v){auto* p=reinterpret_cast<const uint8_t*>(&v);b.insert(b.end(),p,p+sizeof(v));}
int main(){
    std::vector<uint8_t> bytes;for(uint32_t v:{0x31465454u,1u,1u,2u})put(bytes,v);put(bytes,1./120.);
    for(int i=0;i<2;++i){double t=i/120.;double s[13]={12*t,0,100,12,0,0,0,0,std::sin(t*.5),std::cos(t*.5),0,0,1};put(bytes,s);}
    truthfleet::Clip clip;std::string error;assert(clip.load(bytes.data(),bytes.size(),error));truthfleet::Sample sample;
    assert(clip.at(0,1./240.,sample));assert(std::abs(sample.position.x-.05)<1e-12);assert(std::abs(sample.velocity.x-12)<1e-10);assert(std::abs(sample.rotation.z-std::sin(1./480.))<1e-10);
    assert(!clip.at(1,0,sample));assert(!clip.at(0,-.01,sample));assert(!clip.at(0,.02,sample));
    assert(!clip.load(bytes.data(),bytes.size()-1,error));assert(clip.samples.empty());
    auto bad=bytes;double zero=0;std::memcpy(bad.data()+24+9*sizeof(double),&zero,sizeof(zero));assert(!clip.load(bad.data(),bad.size(),error));
    bad=bytes;uint32_t count=33;std::memcpy(bad.data()+8,&count,sizeof(count));assert(!clip.load(bad.data(),bad.size(),error));
    double nan=std::nan("");std::memcpy(bytes.data()+24,&nan,sizeof(nan));assert(!clip.load(bytes.data(),bytes.size(),error));
    std::cout<<"Fleet clip bounds, truncation, finite states and subframe position/orientation tests passed\n";
}
