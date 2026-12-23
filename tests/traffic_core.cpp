#include "../Source/TruthTracks/TrafficCore.h"
#include <iostream>
#include <stdexcept>
using namespace truthtraffic;
void require(bool condition,const char* message) {if(!condition)throw std::runtime_error(message);}
void requireSame(const Vehicle& a,const Vehicle& b) {
    require(a.path==b.path&&a.distance==b.distance&&a.speed==b.speed&&a.acceleration==b.acceleration&&
            a.preference==b.preference&&a.length==b.length&&a.time==b.time&&a.maximumSpeed==b.maximumSpeed&&
            a.maximumAcceleration==b.maximumAcceleration&&a.comfortableBraking==b.comfortableBraking&&
            a.timeHeadway==b.timeHeadway&&a.emergencyBraking==b.emergencyBraking&&a.maximumJerk==b.maximumJerk,
            "Scratch and default traffic steps diverged");
}
int main() {
    try {
        Path straight=makePath({{0,0,0},{500,0,0}},20,1.8);
        Path bend=makePath({{0,0,0},{60,0,0},{60,60,0},{160,60,4}},15,1.8);
        require(straight.at(10).position.y<0,"ENU right lane must lie south for eastbound travel");
        require(bend.desired(55)<8,"Sharp curve must reduce desired speed");
        std::vector<Path> paths{straight,bend};
        std::vector<Vehicle> vehicles{{0,0,0,0,1},{0,30,0,0,.45},{1,0,0,0,1}};
        double maxError=0,maxAccel=0,minGap=1e9;
        for(int frame=0;frame<6000;++frame) {
            auto before=vehicles;
            for(int sub=0;sub<4;++sub)step(paths,vehicles,1.0/120);
            for(size_t i=0;i<vehicles.size();++i) {
                auto p=paths[before[i].path].at(before[i].distance),q=paths[vehicles[i].path].at(vehicles[i].distance);
                Vec u=p.tangent*before[i].speed,v=q.tangent*vehicles[i].speed;
                maxError=std::max(maxError,(q.position-p.position-(u+v)*(1.0/60)).norm());
                maxAccel=std::max(maxAccel,(v-u).norm()*30);
                require(std::isfinite(v.norm()),"Non-finite motion");
                require(vehicles[i].distance<paths[vehicles[i].path].length(),"Vehicle left bounded route");
            }
            minGap=std::min(minGap,vehicles[1].distance-vehicles[0].distance-4.4);
        }
        require(minGap>2,"Follower overlaps or violates standstill gap");
        require(maxError<.02,"Position and exported velocity disagree");
        require(maxAccel<6,"Vector acceleration exceeds physical audit bound");
        require(vehicles[0].speed<.01 && vehicles[2].speed<.01,"Vehicles failed to brake to a stop");
        auto slow=makePath({{0,0,0},{1000,0,0}},5,0),fast=makePath({{0,0,0},{1000,0,0}},25,0);
        std::vector<Path> limits{slow,fast};std::vector<Vehicle> free{{0},{1}};
        for(int i=0;i<3600;++i)step(limits,free,1.0/120);
        require(free[0].speed<=5.01&&free[1].speed>15,"Road speed limits have no effect");
        auto longRoad=makePath({{0,0,0},{4000,0,0}},40,0);
        std::vector<Path> types{longRoad,longRoad};std::vector<Vehicle> mixed{{0},{1}};
        mixed[1].length=12.;mixed[1].maximumSpeed=18.;mixed[1].maximumAcceleration=.85;mixed[1].comfortableBraking=1.8;mixed[1].maximumJerk=1.5;
        for(int i=0;i<1200;++i)step(types,mixed,1./120);
        require(mixed[0].speed>mixed[1].speed+5,"Heavy-vehicle acceleration prior ignored");
        for(int i=0;i<6000;++i)step(types,mixed,1./120);
        require(mixed[1].speed<=18.001,"Vehicle maximum-speed prior ignored");
        // lanes_v1 prepared schedule: exact path, inactive (-1) before entry, Hermite replay at 120 Hz.
        Path exact=makeExactPath({{0,0,0},{50,0,0},{100,0,0}},30);
        require(exact.length()>99.99&&exact.length()<100.01,"Exact path must keep the prepared polyline");
        exact.scheduleDt=.1;
        for(int k=0;k<=40;++k){double t=k*.1;exact.scheduleS.push_back(k<5?-1:5*(t-.5));exact.scheduleV.push_back(k<5?0:5);}
        std::vector<Path> scheduled{exact};std::vector<Vehicle> trip(1);
        double s0=0,v0=0;exact.scheduleAt(0,s0,v0);trip[0].distance=s0;trip[0].speed=v0;
        require(trip[0].distance<0,"Trip must start outside the scene");
        for(int i=0;i<480;++i){
            step(scheduled,trip,1./120);
            double expect=0,speed=0;exact.scheduleAt(trip[0].time,expect,speed);
            require(std::abs(trip[0].distance-expect)<1e-9,"Scheduled replay drifted");
            if(trip[0].time>.65)require(std::abs(trip[0].distance-5*(trip[0].time-.5))<1e-6&&std::abs(trip[0].speed-5)<1e-9,"Constant-speed schedule not reproduced");
        }
        require(std::abs(trip[0].distance-17.5)<1e-6,"Scheduled trip end state wrong");
        std::vector<Vehicle> reference=vehicles,reused=vehicles,scratch;
        scratch.reserve(reused.size());const auto* storage=scratch.data();
        for(int i=0;i<1000;++i) {
            step(paths,reference,1./120);step(paths,reused,1./120,&scratch);
            require(scratch.data()==storage,"Traffic scratch buffer reallocated");
            for(size_t j=0;j<reference.size();++j)requireSame(reference[j],reused[j]);
        }
        auto aliasReference=reused,alias=reused;
        step(paths,aliasReference,1./120);step(paths,alias,1./120,&alias);
        for(size_t j=0;j<alias.size();++j)requireSame(aliasReference[j],alias[j]);
        std::vector<Vehicle> scheduledReference=trip,scheduledReuse=trip,scheduledScratch;
        scheduledScratch.reserve(trip.size());
        for(int i=0;i<100;++i) {
            step(scheduled,scheduledReference,1./120);step(scheduled,scheduledReuse,1./120,&scheduledScratch);
            for(size_t j=0;j<trip.size();++j)requireSame(scheduledReference[j],scheduledReuse[j]);
        }
        std::cout<<"PASS traffic core: 200 s queue, 90-degree bend, end braking, speed limits; max integration error="<<maxError<<" m, max acceleration="<<maxAccel<<" m/s2, minimum gap="<<minGap<<" m\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
