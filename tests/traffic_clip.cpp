#include "../Source/TruthTracks/TrafficClip.h"
#include <iostream>
#include <stdexcept>
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(){try{
    truthclip::Clip clip;
    clip.targets={{{0,{0,0,0},{0,0,0},3.13},{.01,{.0001,0,0},{.02,0,0},-3.13},{.03,{.0009,0,0},{.06,0,0},-3.1}}};
    truthclip::Sample s,a,b;
    require(clip.at(0,.005,s),"Interior sample missing");
    require(std::abs(s.position.x-.000025)<1e-12,"Hermite does not preserve constant acceleration");
    require(std::abs(s.velocity.x-.01)<1e-10,"Incorrect Hermite derivative");
    clip.at(0,.005-1e-6,a);clip.at(0,.005+1e-6,b);
    require(std::abs((b.position.x-a.position.x)/2e-6-s.velocity.x)<1e-9,"Position/velocity mismatch");
    require(std::abs(s.yaw-3.141592653589793)<1e-8,"Yaw wrap spins through zero");
    require(!clip.at(0,.02,s),"Interpolated across missing lifetime");
    require(!clip.at(0,-.01,s)&&!clip.at(0,.04,s),"Extrapolated absent target");
    std::vector<uint8_t> bytes;
    auto write=[&](auto value){auto p=reinterpret_cast<const uint8_t*>(&value);bytes.insert(bytes.end(),p,p+sizeof(value));};
    write(uint32_t(0x31545454));write(uint32_t(1));write(uint32_t(1));write(uint32_t(2));write(.01);
    write(uint32_t(0));write(uint32_t(1));write(uint32_t(0));
    for(double value:{1.,2.,3.,4.,5.,6.,.7})write(value);
    std::string error;
    require(clip.load(bytes.data(),bytes.size(),error),"Valid binary rejected");
    require(clip.at(0,.01,s)&&s.position.y==2&&s.velocity.z==6,"Binary fields wrong");
    for(size_t n=0;n<bytes.size();++n)require(!clip.load(bytes.data(),n,error),"Truncation accepted");
    bytes.push_back(0);require(!clip.load(bytes.data(),bytes.size(),error),"Trailing bytes accepted");
    std::cout<<"PASS traffic clip interpolation, lifetimes, yaw and binary integrity\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
