#include "../Source/TruthTracks/VehicleContact.h"
#include <iostream>
#include <stdexcept>
using namespace truthcontact;
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
RoadSurface plane(double xSlope=0,double ySlope=0,double z=0){
    RoadSurface surface;
    Vec a{-20,-20,z-20*xSlope-20*ySlope},b{20,-20,z+20*xSlope-20*ySlope};
    Vec c{20,20,z+20*xSlope+20*ySlope},d{-20,20,z-20*xSlope+20*ySlope};
    surface.add(a,b,c);surface.add(a,c,d);return surface;
}
int main(){try{
    auto flat=plane();const auto p=solve(flat,{0,0,0},{1,0,0});
    require(p.valid,"Flat contact failed");
    require((p.rotation.up-Vec{0,0,1}).norm()<1e-12,"Source tyre asymmetry must not tilt level body");
    for(int i=0;i<4;++i){require(std::abs(p.contact[i].z)<1e-6,"Flat tyre contact is not on road");require(std::abs(p.travel[i])<.004,"Unexpected flat-road wheel travel");}
    for(int heading=0;heading<12;++heading){
        const double angle=heading*.5235987756;auto road=plane(.13,-.08,7);
        const auto pose=solve(road,{1,2,7},{std::cos(angle),std::sin(angle),0},{.25,.2,0,0});
        require(pose.valid,"Graded/crossfall road contact failed");
        require((pose.rotation.up-Vec{-.13,.08,1}.unit()).norm()<1e-10,"Body normal differs from planar road");
        require(std::abs(dot(pose.rotation.forward,pose.rotation.left))<1e-12,"Frame not orthogonal");
        for(const auto& c:pose.contact)require(std::abs(c.z-(7+.13*c.x-.08*c.y))<1e-6,"Tilted wheel does not touch road plane");
    }
    auto edge=solve(flat,{19.5,0,0},{1,0,0});require(!edge.valid,"Off-road wheels falsely accepted");
    for(double sign:{-1.,1.}){
        RoadSurface crease;crease.add({-2,-2,sign},{0,-2,0},{0,2,0});crease.add({-2,-2,sign},{0,2,0},{-2,2,sign});
        crease.add({0,-2,0},{2,-2,sign},{2,2,sign});crease.add({0,-2,0},{2,2,sign},{0,2,0});
        const double r=.35,z=sign<0?r:r*std::sqrt(1.25);
        const auto contact=crease.wheel({0,0,z},{0,1,0},r);
        require(contact.valid&&std::abs(contact.gap)<1e-12,"Wheel contact at ridge/valley edge is incorrect");
    }
    RoadSurface twist;
    twist.add({-5,-5,.2},{5,-5,-.2},{5,5,.2});twist.add({-5,-5,.2},{5,5,.2},{-5,5,-.2});
    auto twisted=solve(twist,{0,0,0},{1,0,0});require(twisted.valid,"Bounded non-planar road needs independent wheel travel");
    require(std::abs(twisted.travel[0]-twisted.travel[1])>.001,"Twisted road did not move suspension");
    RoadSurface absent;require(!solve(absent,{0,0,0},{1,0,0}).valid,"Missing surface accepted");
    RoadSurface overlap=plane(0,0,0);overlap.add({-20,-20,5},{20,-20,5},{20,20,5});overlap.add({-20,-20,5},{20,20,5},{-20,20,5});
    require(std::abs(overlap.at(1,2,4.8).height-5)<1e-12,"Reference level lookup chose wrong overlapping surface");
    require(std::abs(overlap.at(1,2,.2).height)<1e-12,"Reference level lookup chose wrong lower surface");
    // A wheel-sized step under one corner exceeds the explicit travel limit.
    RoadSurface step=plane();step.add({.8,.3,.8},{2,.3,.8},{2,1.2,.8});step.add({.8,.3,.8},{2,1.2,.8},{.8,1.2,.8});
    // Distinct elevated region without an underlying road, to avoid layer ambiguity.
    RoadSurface broken;broken.add({-5,-5,0},{5,-5,0},{5,.2,0});broken.add({-5,-5,0},{5,.2,0},{-5,.2,0});
    broken.add({-5,.3,0},{.2,.3,0},{.2,5,0});broken.add({-5,.3,0},{.2,5,0},{-5,5,0});
    broken.add({.3,.3,.8},{5,.3,.8},{5,5,.8});broken.add({.3,.3,.8},{5,5,.8},{.3,5,.8});
    require(!solve(broken,{0,0,0},{1,0,0}).valid,"Extreme step exceeded travel but was accepted");
    RoadSurface wavy;
    for(int i=-20;i<20;++i){
        const double x=double(i),z=.1*std::sin(x/2),next=.1*std::sin((x+1)/2);
        wavy.add({x,-10,z},{x+1,-10,next},{x+1,10,next});wavy.add({x,-10,z},{x+1,10,next},{x,10,z});
    }
    const auto path=truthtraffic::makePath({{-15,0,0},{15,0,0}},10,0);
    BodyProfile profile;profile.build(wavy,path);
    auto height=[&](double s){return profile.at(path,s).position.z;};
    auto first=[&](double s){return (height(s+.0001)-height(s-.0001))/.0002;};
    auto second=[&](double s){return (height(s+.0001)-2*height(s)+height(s-.0001))/1e-8;};
    for(double s=3;s<27;s+=.5){
        require(std::abs(first(s-.0002)-first(s+.0002))<.0001,"Profile first derivative jumps at sample knot");
        require(std::abs(second(s-.0002)-second(s+.0002))<.001,"Profile second derivative jumps at sample knot");
        const auto body=profile.at(path,s);const auto p0=path.at(s);
        require(solve(wavy,p0.position,p0.tangent,{},&body).valid,"Smoothed body broke bounded wheel contact");
    }
    std::cout<<"PASS vehicle contact: flat, grade, crossfall, steering, twist, edges, missing surface, stacked levels, excessive travel\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
