#include "../Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace truthocean;Parameters p;p.grid=64;p.wind_u10_mps=0;auto spectrum=generate(p);
    // A travelling monochromatic wave, then an equal counter-propagating wave.
    // This catches confusing height coefficients with their time derivative.
    const int index=3;const double k=2*Pi*index/p.lengths_m[0],omega=std::sqrt(Gravity*k),amplitude=.1,time=.37;
    auto& mode=spectrum.modes[0][index];mode.kx=k;mode.omega=omega;mode.h0=amplitude/2;
    auto& opposite=spectrum.modes[0][p.grid-index];opposite.kx=-k;opposite.omega=omega;
    for(bool standing:{false,true}) {
        opposite.h0=standing?amplitude/2:0;
        const auto frame=fluid_frame(spectrum,time,{0,-.5,-2});
        for(int node:{0,1,7,31})for(double z:{0.,-.5,-2.}) {
            const double x=node*p.lengths_m[0]/p.grid,phase=k*x-omega*time,decay=std::exp(k*z);
            double height=amplitude*std::cos(phase),u=amplitude*omega*std::cos(phase)*decay,w=amplitude*omega*std::sin(phase)*decay;
            if(standing){height+=amplitude*std::cos(k*x+omega*time);u-=amplitude*omega*std::cos(k*x+omega*time)*decay;w-=amplitude*omega*std::sin(k*x+omega*time)*decay;}
            const auto value=sample_fluid(frame,x,0,z);
            assert(std::abs(value[0]-height)<1e-12&&std::abs(value[1]-height*decay)<1e-12);
            assert(std::abs(value[2]-u)<1e-12&&std::abs(value[3])<1e-12&&std::abs(value[4]-w)<1e-12);
        }
    }
    bool rejected=false;try{sample_fluid(fluid_frame(spectrum,0,{0,-1}),0,0,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    std::cout<<"TRUTHTRACKS_FLUID_MONO_AND_STANDING_WAVES_PASSED\n";return 0;
}
