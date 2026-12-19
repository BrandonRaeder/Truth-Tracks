#include "../Source/TruthTracks/GroundVehicleSupport.h"
#include <iostream>
#include <stdexcept>
void require(bool v,const char* message){if(!v)throw std::runtime_error(message);}
int main(){
    try {
        truthcontact::RoadSurface road;
        const auto p=[](double x,double y){return truthtraffic::Vec{x,y,.1*x+.04*y+3};};
        road.add(p(-100,-100),p(100,-100),p(100,100));
        road.add(p(-100,-100),p(100,100),p(-100,100));
        for(const truthground::Dimensions d: {truthground::Dimensions{2.,.65,1.2,1.3}, {4.8,1.9,1.5,2.8}, {12.,2.5,3.5,6.}}) {
            const auto body=truthground::support(road,{5,2,3.58},{1,0,.1},d);
            require(body.valid,"Supported bike/car/bus footprint rejected");
            require(std::abs(body.position.z-3.585)<1e-8,"Metre ground origin or tilt regression");
            require(body.sampleResidualM<1e-8,"Planar road must produce no footprint residual");
            require(std::abs(body.rotation.forward.z/body.rotation.forward.x-.1)<1e-8,"Longitudinal grade wrong");
            require(std::abs(body.rotation.up.x/body.rotation.up.z+.1)<1e-8,"Support normal wrong");
        }
        const auto missing=truthground::support(road,{500,0,10},{1,0,0},{});
        require(!missing.valid&&missing.position.z==10,"Missing road support fabricated contact");
        std::cout<<"PASS ground support: bike/car/bus scale, graded/cambered road and missing-surface rejection\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
