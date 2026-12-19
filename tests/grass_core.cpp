#include "../Source/TruthTracks/GrassCore.h"
#include <cassert>
#include <iostream>
#include <map>
#include <utility>
int main() {
    // Adjacent camera selections share exactly the same world-space plants.
    std::map<std::pair<int,int>,truthgrass::Candidate> seen;
    size_t overlap=0;
    for(int camera=-50;camera<=50;++camera) {
        const double center=camera*4.,r=truthgrass::SelectionRadius,s=truthgrass::Spacing;
        int checked=0;
        for(int x=int(std::floor((center-r)/s));x<=int(std::ceil((center+r)/s));++x)
        for(int y=int(std::floor(-r/s));y<=int(std::ceil(r/s));++y) {
            ++checked;const auto c=truthgrass::candidate(x,y);
            assert(c.east>x*s && c.east<(x+1)*s && c.north>y*s && c.north<(y+1)*s);
            assert(c.scale>=.85 && c.scale<1.15 && c.random>=0 && c.random<1);
            auto [it,inserted]=seen.emplace(std::make_pair(x,y),c);
            if(!inserted){++overlap;assert(it->second.east==c.east && it->second.north==c.north && it->second.yaw==c.yaw);}
        }
        assert(checked<=truthgrass::MaxCandidates);
    }
    assert(overlap>100000);
    // The advertised displacement limit must hold across clocks/locations;
    // temporal integration must not be needed to reproduce a frozen pose.
    for(int i=0;i<10000;++i) {
        const double t=i*.017,a=truthgrass::sway(t,i*.13,-i*.19,.37);
        assert(std::isfinite(a) && std::abs(a)<=1.);
        assert(a==truthgrass::sway(t,i*.13,-i*.19,.37));
    }
    assert(std::abs(truthgrass::sway(0,0,0,0)-truthgrass::sway(.7,0,0,0))>.1);
    std::cout<<"Grass lattice overlap, budgets, frozen pose and wind bounds passed\n";
}
