#include "../Source/TruthTracks/TruthCloudSettings.h"
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    using namespace truthcloud;Settings p;assert(valid(p));
    p.coverage=std::numeric_limits<double>::quiet_NaN();assert(!valid(p));p=Settings{};
    p.wind_mps=-1;assert(!valid(p));p=Settings{};p.preset=5;assert(!valid(p));p=Settings{};
    const auto north=wind_velocity(10,0),east=wind_velocity(10,270),west=wind_velocity(10,90);
    assert(std::abs(north[0])<1e-12&&std::abs(north[1]+10)<1e-12);
    assert(std::abs(east[0]-10)<1e-12&&std::abs(west[0]+10)<1e-12);
    const auto first=phases(p,86399.8,47.5792,-122.4093,4.98299);phases(p,1000000,47.5792,-122.4093,4.98299);
    assert(first==phases(p,86399.8,47.5792,-122.4093,4.98299));
    const double dt=.0005;const auto second=phases(p,86399.8+dt,47.5792,-122.4093,4.98299);
    for(int band=0;band<3;++band)for(int axis=0;axis<3;++axis) {
        assert(first[band][axis]>=0&&first[band][axis]<1);
        const double actual=std::remainder(second[band][axis]-first[band][axis],1.),expected=-east[axis]*dt/PeriodsM[band];
        assert(std::abs(actual-expected)<3e-12);
    }
    const auto lower=phases(p,0,47,-122,100),higher=phases(p,0,47,-122,2100);
    for(int band=0;band<3;++band)assert(std::abs(std::remainder(higher[band][2]-2000/PeriodsM[band]-lower[band][2],1.))<3e-12);
    const auto before_date_line=phases(p,0,0,180,0),after_date_line=phases(p,0,0,-180,0);
    for(int band=0;band<3;++band)for(int axis=0;axis<3;++axis)assert(std::abs(std::remainder(before_date_line[band][axis]-after_date_line[band][axis],1.))<1e-10);
    p.preset=1;assert((layer_bounds(p)==std::array<double,2>{1500,9200}));p.preset=4;assert((layer_bounds(p)==std::array<double,2>{1500,4000}));
    p.preset=1;p.cirrus_coverage=0;assert((layer_bounds(p)==std::array<double,2>{1500,4000}));
    assert(quality(0,true).view==quality(2,false).view);assert(quality(0,false).view<quality(1,false).view);
    {Settings v;v.model=2;v.preset=7;assert(valid(v));v.preset=8;assert(!valid(v));v.preset=4;assert((layer_bounds(v)==std::array<double,2>{1500,9200}));
     v.model=3;v.preset=7;assert(valid(v));v.preset=8;assert(!valid(v));v.preset=4;assert((layer_bounds(v)==std::array<double,2>{1500,9200}));
     v.model=4;v.preset=1;assert(!valid(v));
     assert(quality_v3(1,true).shadow_km==4&&quality_v3(2,true).shadow_km==5&&quality_v3(0,false).shadow_km==3&&quality_v3(1,true).view==quality_v2(1,true).view);
     assert(quality_v2(1,true).view==4&&quality_v2(0,true).view==2&&quality_v2(2,true).view==8&&quality_v2(1,false).view==quality(1,false).view);
     assert(fiber_direction(270)==0&&fiber_direction(90)==0&&fiber_direction(180)==4&&fiber_direction(0)==4&&fiber_direction(225)==2&&fiber_direction(135)==6&&fiber_direction(360)==4);}
    std::cout<<"TRUTHTRACKS_CLOUD_SETTINGS_PHASE_DATUM_QUALITY_PASSED\n";
}
