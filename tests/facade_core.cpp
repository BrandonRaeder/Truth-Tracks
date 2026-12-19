#include "../Source/TruthTracks/FacadeCore.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace truthfacade;
    const std::vector<Opening> holes={{1,2,1,2.4},{4,5,0,2.2},{1,2,4,5.4}};
    auto panels0=panels(8,6,8,holes);double area=0;
    for(const auto& p:panels0) {
        assert(p.x1>p.x0 && p.za>p.z0 && p.zb>p.z0);
        area+=(p.x1-p.x0)*((p.za+p.zb)*.5-p.z0);
        const double x=(p.x0+p.x1)*.5;
        for(const auto& h:holes)if(x>h.x0 && x<h.x1)assert(std::min(std::min(p.za,p.zb),h.z1)<=std::max(p.z0,h.z0)+1e-9);
    }
    assert(std::abs(area-(8*7-1.4-2.2-1.4))<1e-9);
    const auto blank=panels(8,6,8,{});assert(blank.size()==1 && blank[0].za==6 && blank[0].zb==8);
    std::cout<<"Sloped facade area conserved; no panels fill the window/door openings\n";
}
