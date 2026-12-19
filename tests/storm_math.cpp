// Original TruthTracks storm scenario invariants, MIT.
#include "../Source/TruthTracks/TruthStormMath.h"
#include <cassert>
#include <iostream>
int main(){
    using namespace truthstorm;
    const double start=4.25,bin=.24,center=start+.12;
    double quadrature=0;constexpr int n=200000;
    for(int i=0;i<n;++i)quadrature+=flash_mean(center-bin*.5+(i+.5)*bin/n,0,start)/n;
    assert(std::abs(flash_mean(center,bin,start)-quadrature)<1e-9);
    double subbins=0;for(int i=0;i<8;++i)subbins+=flash_mean(center-bin*.5+(i+.5)*bin/8,bin/8,start)/8;
    assert(std::abs(subbins-flash_mean(center,bin,start))<1e-12);
    const double area=.5*(.075+.55*.045+.28*.06);
    assert(std::abs(flash_mean(start+.15,.3,start)*.3-area)<1e-12);
    assert(flash_mean(start-1,.1,start)==0&&flash_mean(start+1,.1,start)==0);
    for(double velocity:{-60.,-9.,0.,20.,60.})for(double t:{0.,.399999,.400001,86399.999,86400.001}){
        const auto a=axis(-123.4,velocity,t,8),b=axis(98765.4,velocity,t,8);assert(a.shift==b.shift&&a.phase==b.phase&&a.phase>=0&&a.phase<8);
        const int64_t id=-19;const double u=unit(cell_key(id,23,-31,42));
        const double position=(double(id+a.shift)+u)*8+a.phase;
        assert(std::abs(position-((double(id)+u)*8+velocity*t))<1e-7);
    }
    for(int event=0;event<20;++event){const double t=event_time(event,.2,42);assert(t==event_time(event,.2,42));if(event)assert(t>event_time(event-1,.2,42));}
    assert(cell_key(-1,0,3,42)!=cell_key(0,-1,3,42)&&cell_key(-1,0,3,42)!=cell_key(-1,0,3,43));
    std::cout<<"TRUTHTRACKS_STORM_PULSE_AREA_WORLD_PHASE_PASSED\n";
}
