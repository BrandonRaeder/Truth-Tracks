#pragma once
// Engine-independent SI-unit traffic kernel. Fixed-step integration is shared
// by the Unreal runtime and the native regression tests.
#include <algorithm>
#include <cmath>
#include <vector>

namespace truthtraffic {
struct Vec {
    double x=0,y=0,z=0;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double n) const {return {x*n,y*n,z*n};}
    double norm() const {return std::sqrt(x*x+y*y+z*z);}
    Vec unit() const {double n=norm();return n>1e-10?(*this)*(1/n):Vec{1,0,0};}
};
inline double dot(Vec a,Vec b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
struct Pose {Vec position,tangent;};
struct Path {
    std::vector<Vec> points,tangents;
    std::vector<double> distances,limits;
    double speedLimit=11.18;
    // Optional prepared schedule (lanes_v1 traffic): distance/speed samples every scheduleDt seconds.
    // Negative distance marks "not in the scene" (before entry / after exit).
    std::vector<double> scheduleS,scheduleV;
    double scheduleDt=0;
    bool scheduled() const {return scheduleDt>0 && scheduleS.size()>1;}
    void scheduleAt(double t,double& s,double& v) const {
        const double last=double(scheduleS.size()-1);
        const double k=std::clamp(t/scheduleDt,0.0,last);
        const size_t i=std::min(size_t(k),scheduleS.size()-2);const double u=k-double(i);
        const double a=scheduleS[i],b=scheduleS[i+1];
        if(a<0||b<0){s=u<.5?a:b;v=0;if(s>=0)v=u<.5?scheduleV[i]:scheduleV[i+1];return;}
        const double va=scheduleV[i]*scheduleDt,vb=scheduleV[i+1]*scheduleDt,u2=u*u,u3=u2*u;
        s=std::clamp((2*u3-3*u2+1)*a+(u3-2*u2+u)*va+(-2*u3+3*u2)*b+(u3-u2)*vb,std::min(a,b),std::max(a,b));
        v=scheduleV[i]+(scheduleV[i+1]-scheduleV[i])*u;
    }
    double length() const {return distances.empty()?0:distances.back();}
    Pose at(double s) const {
        if(points.size()<2)return {};
        s=std::clamp(s,0.0,length());
        auto it=std::upper_bound(distances.begin(),distances.end(),s);
        size_t i=std::min(size_t(it-distances.begin()),points.size()-1);i=std::max(size_t(1),i)-1;
        double h=distances[i+1]-distances[i],t=(s-distances[i])/h,t2=t*t,t3=t2*t;
        Vec a=points[i],b=points[i+1],u=tangents[i]*h,v=tangents[i+1]*h;
        Vec p=a*(2*t3-3*t2+1)+u*(t3-2*t2+t)+b*(-2*t3+3*t2)+v*(t3-t2);
        Vec derivative=(a*(6*t2-6*t)+u*(3*t2-4*t+1)+b*(-6*t2+6*t)+v*(3*t2-2*t))*(1/h);
        return {p,derivative};
    }
    double desired(double s) const {
        if(limits.empty())return 0;
        auto it=std::upper_bound(distances.begin(),distances.end(),s);
        size_t i=std::min(size_t(it-distances.begin()),limits.size()-1);
        return std::min(limits[i],limits[i?i-1:0]);
    }
};
// Input must use a consistent right-handed ENU coordinate frame. Shift the
// entire lane before smoothing, so lane offset never jumps at a polyline bend.
inline Path makePath(const std::vector<Vec>& source,double speedLimit,double rightOffset) {
    Path path;path.speedLimit=speedLimit;
    if(source.size()<2)return path;
    std::vector<Vec> dense;
    for(size_t i=1;i<source.size();++i) {
        Vec d=source[i]-source[i-1];double len=d.norm();
        if(len<.01)continue;
        int n=std::max(1,int(std::ceil(len/2.0)));
        for(int j=0;j<n;++j)dense.push_back(source[i-1]+d*(double(j)/n));
    }
    dense.push_back(source.back());if(dense.size()<2)return path;
    std::vector<Vec> lane;
    for(size_t i=0;i<dense.size();++i) {
        Vec d=(dense[std::min(i+1,dense.size()-1)]-dense[i?i-1:0]).unit();
        Vec right=Vec{d.y,-d.x,0}.unit();lane.push_back(dense[i]+right*rightOffset);
    }
    for(int pass=0;pass<4;++pass) {
        auto next=lane;
        for(size_t i=1;i+1<lane.size();++i)next[i]=lane[i-1]*.25+lane[i]*.5+lane[i+1]*.25;
        lane=std::move(next);
    }
    for(Vec p:lane)if(path.points.empty()||(p-path.points.back()).norm()>.01)path.points.push_back(p);
    if(path.points.size()<2)return {};
    path.distances.push_back(0);
    for(size_t i=1;i<path.points.size();++i)path.distances.push_back(path.distances.back()+(path.points[i]-path.points[i-1]).norm());
    for(size_t i=0;i<path.points.size();++i) {
        size_t a=i?i-1:0,b=std::min(i+1,path.points.size()-1);
        path.tangents.push_back((path.points[b]-path.points[a])*(1/(path.distances[b]-path.distances[a])));
    }
    // Sample actual spline curvature (including vertical curvature), rather than
    // assuming the road tag alone determines safe speed. Conservative lateral
    // acceleration leaves room for longitudinal braking within the vector bound.
    path.limits.assign(path.points.size(),speedLimit);
    for(size_t i=0;i+1<path.points.size();++i) {
        double curvature=0;
        for(int k=0;k<=8;++k) {
            double s=path.distances[i]+(path.distances[i+1]-path.distances[i])*k/8.0;
            double a=std::max(0.0,s-.02),b=std::min(path.length(),s+.02);
            curvature=std::max(curvature,(path.at(b).tangent.unit()-path.at(a).tangent.unit()).norm()/(b-a));
        }
        double limit=std::min(speedLimit,std::sqrt(1.8/std::max(curvature,1e-8)));
        path.limits[i]=std::min(path.limits[i],limit);path.limits[i+1]=std::min(path.limits[i+1],limit);
    }
    // Backward braking envelope anticipates curves; longitudinal controller
    // still controls actual acceleration and follows leaders at runtime.
    path.limits.back()=0;
    for(size_t i=path.limits.size()-1;i>0;--i)
        path.limits[i-1]=std::min(path.limits[i-1],std::sqrt(path.limits[i]*path.limits[i]+2*1.5*(path.distances[i]-path.distances[i-1])));
    return path;
}
// Prepared lanes_v1 path: dense, already smooth ENU polyline used exactly (no offset/smoothing).
inline Path makeExactPath(const std::vector<Vec>& source,double speedLimit) {
    Path path;path.speedLimit=speedLimit;
    for(Vec p:source)if(path.points.empty()||(p-path.points.back()).norm()>1e-4)path.points.push_back(p);
    if(path.points.size()<2)return {};
    path.distances.push_back(0);
    for(size_t i=1;i<path.points.size();++i)path.distances.push_back(path.distances.back()+(path.points[i]-path.points[i-1]).norm());
    for(size_t i=0;i<path.points.size();++i) {
        size_t a=i?i-1:0,b=std::min(i+1,path.points.size()-1);
        path.tangents.push_back((path.points[b]-path.points[a])*(1/(path.distances[b]-path.distances[a])));
    }
    path.limits.assign(path.points.size(),speedLimit);
    return path;
}
struct Vehicle {
    size_t path=0;
    double distance=0,speed=0,acceleration=0,preference=1,length=4.4,time=0;
    double maximumSpeed=1000,maximumAcceleration=1.8,comfortableBraking=2.5;
    double timeHeadway=1.6,emergencyBraking=4.5,maximumJerk=3;
};
// Original implementation of the published Intelligent Driver Model equation:
// https://traffic-simulation.de/info/info_IDM.html (no external source copied).
inline double idm(double speed,double desired,double gap,double leaderSpeed,double a=1.8,double b=2.5,double headway=1.6) {
    constexpr double standstill=2.5;
    double wanted=standstill+std::max(0.0,speed*headway+speed*(speed-leaderSpeed)/(2*std::sqrt(a*b)));
    return a*(1-std::pow(speed/std::max(.1,desired),4)-std::pow(wanted/std::max(.1,gap),2));
}
inline void step(const std::vector<Path>& paths,std::vector<Vehicle>& vehicles,double dt,std::vector<Vehicle>* beforeScratch=nullptr) {
    // Optional caller-owned storage reuses its capacity across fixed steps. Alias protection keeps the public API safe.
    std::vector<Vehicle> local;
    auto* storage=beforeScratch&&beforeScratch!=&vehicles?beforeScratch:&local;
    auto& before=*storage;
    before.assign(vehicles.begin(),vehicles.end());
    for(size_t i=0;i<vehicles.size();++i) {
        auto& v=vehicles[i];const auto& old=before[i];const auto& path=paths[v.path];
        if(path.scheduled()) {   // prepared lane-level traffic replays its own interaction-resolved schedule
            v.time=old.time+dt;double s=0,speed=0;path.scheduleAt(v.time,s,speed);
            v.acceleration=s>=0&&old.distance>=0?(speed-old.speed)/dt:0;v.distance=s;v.speed=speed;continue;
        }
        double gap=std::max(0.0,path.length()-old.distance-old.length*.5),leaderSpeed=0;
        for(size_t j=0;j<before.size();++j)if(i!=j&&before[j].path==old.path&&before[j].distance>old.distance) {
            double candidate=before[j].distance-old.distance-(old.length+before[j].length)*.5;
            if(candidate<gap){gap=candidate;leaderSpeed=before[j].speed;}
        }
        double desired=std::min(path.desired(old.distance)*old.preference,old.maximumSpeed);
        double acceleration=std::clamp(idm(old.speed,desired,gap,leaderSpeed,old.maximumAcceleration,old.comfortableBraking,old.timeHeadway),-old.emergencyBraking,old.maximumAcceleration);
        acceleration=std::clamp(acceleration,old.acceleration-old.maximumJerk*dt,old.acceleration+old.maximumJerk*dt);
        // Hard-braking safety takes priority over comfort jerk when stopping
        // distance is exhausted. Normal planned stops do not reach this branch.
        if(gap<old.speed*old.speed/(2*old.emergencyBraking)+.5)acceleration=-old.emergencyBraking;
        v.speed=std::max(0.0,old.speed+acceleration*dt);
        v.distance=old.distance+(old.speed+v.speed)*.5*dt;
        v.acceleration=(v.speed-old.speed)/dt;
    }
}
}
