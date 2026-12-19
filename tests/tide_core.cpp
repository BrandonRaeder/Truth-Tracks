#include "../Source/TruthTracks/TideCurve.h"
#include <cassert>
#include <limits>
#include <iostream>
int main() {
    using namespace truthtide;
    Curve c={{1781956800.,-.6},{1781957160.,1.2},{1781957520.,3.}};
    assert(valid(c));double h=99;
    assert(at(c,c.front().first,h)&&h==-.6);assert(at(c,c.back().first,h)&&h==3.);
    for(int i=0;i<=720000;++i) {
        const double offset=i/1000.;assert(at(c,c.front().first+offset,h));
        assert(std::abs(h-(-.6+offset*.005))<2.e-9);
    }
    assert(!at(c,c.front().first-.001,h));assert(!at(c,c.back().first+.001,h));
    assert(!at(c,std::numeric_limits<double>::quiet_NaN(),h));assert(!at({},0,h));
    auto bad=c;bad[1].first=bad[0].first;assert(!valid(bad));
    bad=c;bad[1].second=std::numeric_limits<double>::infinity();assert(!valid(bad));
    bad=c;bad[1].second=20.001;assert(!valid(bad));
    bad=c;bad[1].first+=1;assert(!valid(bad));assert(!valid({c.front()}));
    std::cout<<"PASS tide interpolation: 720001 subsecond samples, signed heights, endpoint/invalid/no-extrapolation checks\n";
}
