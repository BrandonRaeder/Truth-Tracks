#include "../Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

template<class T>void write(std::ofstream& stream,const T& value){stream.write(reinterpret_cast<const char*>(&value),sizeof(T));}
int main(int argc,char** argv) {
    using namespace truthocean;
    if(argc!=4&&argc!=8)return 2;
    Parameters p;p.grid=std::stoi(argv[2]);const double time=std::stod(argv[3]);
    if(argc==8){p.wind_u10_mps=std::stod(argv[4]);p.fetch_m=std::stod(argv[5]);p.wind_from_deg=std::stod(argv[6]);p.seed=uint32_t(std::stoll(argv[7]));}
    const auto s=generate(p);assert(s.expected_variance>=0&&s.realized_variance>=0);
    const auto same=generate(p);assert(s.modes[0][1].h0==same.modes[0][1].h0);
    Parameters bad=p;bad.wind_u10_mps=-1;bool rejected=false;try{generate(bad);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    Parameters calm=p;calm.wind_u10_mps=0;assert(generate(calm).expected_variance==0);
    Parameters severe=p;severe.wind_u10_mps=35;severe.fetch_m=1e6;
    const auto edge=generate(severe);assert(std::isfinite(edge.expected_variance)&&edge.expected_variance>0&&std::isfinite(edge.realized_variance)&&edge.realized_variance>0);
    severe.wind_u10_mps=35.1;rejected=false;try{generate(severe);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    std::ofstream stream(argv[1],std::ios::binary);if(!stream)return 3;
    stream.write("TTOSPEC1",8);const uint32_t n=uint32_t(p.grid),cascades=CascadeCount;write(stream,n);write(stream,cascades);
    for(double value:{time,s.expected_variance,s.realized_variance,s.expected_slope_variance,s.peak_omega,s.alpha,s.gamma})write(stream,value);
    for(double length:p.lengths_m)write(stream,length);
    for(int c=0;c<CascadeCount;++c) {
        for(const auto& mode:s.modes[c])for(double value:{mode.h0.real(),mode.h0.imag(),mode.kx,mode.ky,mode.omega,mode.expected_energy})write(stream,value);
        for(int derivative=0;derivative<3;++derivative) {
            const auto f=field(s,c,time,derivative);
            for(const auto& value:f){write(stream,value.real());write(stream,value.imag());}
        }
    }
    stream.close();if(!stream)return 4;
    std::cout<<"OCEAN_REFERENCE grid="<<p.grid<<" time="<<time<<" expected_hs="<<4*std::sqrt(s.expected_variance)<<" realized_hs="<<4*std::sqrt(s.realized_variance)<<"\n";
    return 0;
}
