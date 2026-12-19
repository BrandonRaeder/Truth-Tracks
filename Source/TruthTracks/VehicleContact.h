#pragma once
// Deterministic, engine-independent quasi-static wheel support on the actual
// rendered asphalt triangles. SI / ENU. This is not a tyre-force simulation.
#include "TrafficCore.h"
#include <array>
#include <cstdint>
#include <unordered_map>

namespace truthcontact {
using truthtraffic::Vec;
using truthtraffic::dot;
inline Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct SurfacePoint {bool valid=false;double height=0;Vec normal{0,0,1};int triangle=-1;};
struct Triangle {Vec a,b,c,n;double determinant=0;};
struct WheelSupport {bool valid=false;Vec roadPoint,radial;double gap=1.;};
class RoadSurface {
    static constexpr double Cell=4.;
    std::vector<Triangle> triangles;
    std::unordered_map<uint64_t,std::vector<int>> cells;
    static uint64_t key(int x,int y){return (uint64_t(uint32_t(x))<<32)|uint32_t(y);}
public:
    void clear(){triangles.clear();cells.clear();}
    void add(Vec a,Vec b,Vec c){
        const double det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        if(std::abs(det)<1e-10)return;
        Vec n=cross(b-a,c-a).unit();if(n.z<0)n=n*(-1);
        if(n.z<.1)return;
        const int index=int(triangles.size());triangles.push_back({a,b,c,n,det});
        int x0=int(std::floor(std::min({a.x,b.x,c.x})/Cell)),x1=int(std::floor(std::max({a.x,b.x,c.x})/Cell));
        int y0=int(std::floor(std::min({a.y,b.y,c.y})/Cell)),y1=int(std::floor(std::max({a.y,b.y,c.y})/Cell));
        for(int x=x0;x<=x1;++x)for(int y=y0;y<=y1;++y)cells[key(x,y)].push_back(index);
    }
    SurfacePoint at(double x,double y,double referenceZ)const{
        SurfacePoint result;double nearest=1e30;
        const auto found=cells.find(key(int(std::floor(x/Cell)),int(std::floor(y/Cell))));
        if(found==cells.end())return result;
        for(int index:found->second){
            const auto& t=triangles[index];const double dx=x-t.a.x,dy=y-t.a.y;
            const double u=(dx*(t.c.y-t.a.y)-dy*(t.c.x-t.a.x))/t.determinant;
            const double v=((t.b.x-t.a.x)*dy-(t.b.y-t.a.y)*dx)/t.determinant;
            if(u< -1e-8||v< -1e-8||u+v>1+1e-8)continue;
            const double z=t.a.z+u*(t.b.z-t.a.z)+v*(t.c.z-t.a.z),distance=std::abs(z-referenceZ);
            if(distance<nearest){nearest=distance;result={true,z,t.n,index};}
        }
        return result;
    }
    WheelSupport wheel(Vec centre,Vec axle,double radius)const{
        WheelSupport result;double best=1e30;
        // Intersect each nearby triangle with the tyre's circular plane, then
        // find the closest point on that segment. This includes face interiors,
        // edges and vertices and cannot oscillate between adjacent normals.
        const double reach=radius+.15;
        const int x0=int(std::floor((centre.x-reach)/Cell)),x1=int(std::floor((centre.x+reach)/Cell));
        const int y0=int(std::floor((centre.y-reach)/Cell)),y1=int(std::floor((centre.y+reach)/Cell));
        for(int x=x0;x<=x1;++x)for(int y=y0;y<=y1;++y){
            const auto found=cells.find(key(x,y));if(found==cells.end())continue;
            for(int index:found->second){
                const auto& t=triangles[index];const Vec v[3]={t.a,t.b,t.c};
                Vec hits[6];int count=0;
                for(int i=0;i<3;++i){
                    const Vec a=v[i],b=v[(i+1)%3];const double da=dot(a-centre,axle),db=dot(b-centre,axle);
                    if(std::abs(da)<1e-10)hits[count++]=a;
                    if((da<0&&db>0)||(da>0&&db<0))hits[count++]=a+(b-a)*(da/(da-db));
                }
                if(count==0)continue;
                Vec closest=hits[0];double distance=(centre-closest).norm();
                for(int i=0;i<count;++i)for(int j=i+1;j<count;++j){
                    const Vec edge=hits[j]-hits[i];const double length2=dot(edge,edge);
                    if(length2<1e-20)continue;
                    const Vec p=hits[i]+edge*std::clamp(dot(centre-hits[i],edge)/length2,0.,1.);
                    const double d=(centre-p).norm();if(d<distance){closest=p;distance=d;}
                }
                if(closest.z>centre.z || distance>radius+.5)continue;
                if(distance<best){best=distance;result={true,closest,(centre-closest).unit(),distance-radius};}
            }
        }
        return result;
    }
};

inline constexpr std::array<Vec,4> Pivots={Vec{1.43442023,.74128109,.35388595},Vec{1.43442023,-.74071437,.34760100},Vec{-1.24594069,-.74071437,.34760100},Vec{-1.24594069,.74128109,.35388595}};
inline constexpr std::array<double,4> Radii={.347604679,.347600977,.347600977,.347604679};
struct Frame {
    Vec forward{1,0,0},left{0,1,0},up{0,0,1};
    Vec rotate(Vec v)const{return forward*v.x+left*v.y+up*v.z;}
};
struct Pose {
    Vec position;
    Frame rotation;
    std::array<double,4> travel{}; // local-Z wheel/caliper offset, metres
    std::array<double,4> gap{}; // signed radial tyre/road separation, metres
    std::array<bool,4> supported{};
    std::array<Vec,4> contact{};
    std::array<double,4> steering{};
    bool valid=false;
};

inline Frame frame(Vec flatForward,double along,double across){
    const Vec flatLeft{-flatForward.y,flatForward.x,0};
    const Vec up=(Vec{0,0,1}-flatForward*along-flatLeft*across).unit();
    const Vec forward=(flatForward+Vec{0,0,along}).unit(),left=cross(up,forward).unit();
    return {cross(left,up).unit(),left,up};
}

inline Pose solve(const RoadSurface& road,Vec pathPosition,Vec tangent,const std::array<double,4>& steering={},const Pose* body=nullptr){
    Pose result;result.position=pathPosition;result.steering=steering;
    const Vec flat=Vec{tangent.x,tangent.y,0}.unit(),left{-flat.y,flat.x,0};
    double height[4]={};bool all=true;
    for(int i=0;i<4;++i){
        const Vec p=pathPosition+flat*Pivots[i].x+left*Pivots[i].y;
        const auto sample=road.at(p.x,p.y,pathPosition.z);
        if(!sample.valid){all=false;height[i]=pathPosition.z+.04;}
        else height[i]=sample.height;
    }
    const double along=((height[0]+height[1])-(height[2]+height[3]))/(2*(Pivots[0].x-Pivots[3].x));
    const double across=((height[0]+height[3])-(height[1]+height[2]))/(2*(Pivots[0].y-Pivots[1].y));
    result.rotation=frame(flat,along,across);
    const auto& rotation=result.rotation;
    double sum=0;
    for(int i=0;i<4;++i){
        const auto p=rotation.rotate(Pivots[i]);
        const auto sample=road.at(pathPosition.x+p.x,pathPosition.y+p.y,pathPosition.z);
        if(sample.valid){
            const Vec axle=rotation.rotate({-std::sin(steering[i]),std::cos(steering[i]),0});
            const double supportZ=Radii[i]*std::sqrt(std::max(0.,1-std::pow(dot(sample.normal,axle),2)))/sample.normal.z;
            sum+=sample.height+supportZ-p.z;
        }else{all=false;sum+=pathPosition.z+.04;}
    }
    result.position.z=sum/4;
    if(body){result.position=body->position;result.rotation=body->rotation;all=true;}
    for(int i=0;i<4;++i){
        const Vec axle=rotation.rotate({-std::sin(steering[i]),std::cos(steering[i]),0});
        double travel=0;WheelSupport sample;Vec centre;
        for(int iteration=0;iteration<12;++iteration){
            centre=result.position+rotation.rotate(Pivots[i]+Vec{0,0,travel});
            sample=road.wheel(centre,axle,Radii[i]);if(!sample.valid)break;
            if(std::abs(sample.gap)<1e-6)break;
            travel=std::clamp(travel-sample.gap/std::max(.1,dot(sample.radial,rotation.up)),-.12,.12);
        }
        // Evaluate after the final/clamped displacement as well.
        centre=result.position+rotation.rotate(Pivots[i]+Vec{0,0,travel});sample=road.wheel(centre,axle,Radii[i]);
        result.travel[i]=travel;result.supported[i]=sample.valid;result.contact[i]=centre-sample.radial*Radii[i];
        result.gap[i]=sample.valid?sample.gap:1.;
        all=all&&sample.valid&&std::abs(result.gap[i])<.002;
    }
    result.valid=all;return result;
}

// C2 body support profile. Sampling is tied to route distance, not rendering
// frame rate or vehicle speed. Wheel travel still resolves the exact surface.
class BodyProfile {
    std::vector<Vec> coefficients; // body-origin Z, longitudinal/cross slopes
    static constexpr double Spacing=.5;
public:
    void build(const RoadSurface& road,const truthtraffic::Path& path){
        coefficients.clear();const int count=int(std::ceil(path.length()/Spacing))+1;
        for(int i=0;i<count;++i){
            const auto p=path.at(std::min(i*Spacing,path.length()));const auto pose=solve(road,p.position,p.tangent);
            const Vec flat=Vec{p.tangent.x,p.tangent.y,0}.unit(),left{-flat.y,flat.x,0};
            coefficients.push_back({pose.position.z,-dot(pose.rotation.up,flat)/pose.rotation.up.z,-dot(pose.rotation.up,left)/pose.rotation.up.z});
        }
    }
    Pose at(const truthtraffic::Path& path,double distance)const{
        const auto p=path.at(distance);Pose result;result.position=p.position;
        const double coordinate=std::clamp(distance,0.,path.length())/Spacing;
        const int index=int(std::floor(coordinate));const double t=coordinate-index,t2=t*t,t3=t2*t;
        const double weights[4]={std::pow(1-t,3)/6,(3*t3-6*t2+4)/6,(-3*t3+3*t2+3*t+1)/6,t3/6};
        Vec value{};
        for(int k=0;k<4;++k)value=value+coefficients[std::clamp(index+k-1,0,int(coefficients.size())-1)]*weights[k];
        result.position.z=value.x;result.rotation=frame(Vec{p.tangent.x,p.tangent.y,0}.unit(),value.y,value.z);
        return result;
    }
};
}
