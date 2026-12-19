#pragma once
#include <array>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace truthlake {
struct Vertex {double x=0,y=0,z=0;float fade=0,spacing=2;};
struct Face {uint32_t a=0,b=0,c=0,parent=0;};
struct Mesh {std::vector<Vertex> vertices;std::vector<Face> faces;bool limited=false,cancelled=false;int passes=0;
    size_t contact_misses=0,contact_uncovered_regions=0;double maximum_contact_ratio=0,maximum_view_ratio=0;int contact_passes=0;};
struct ContactRect {double west=0,east=0,south=0,north=0,spacing=.25;};
struct RefineOptions {
    double radius_m=1024,edge_pixels=10,world_per_pixel=1./1000.,minimum_edge_m=.2,outer_fraction=.7;
    std::vector<std::array<double,3>> cameras;
    std::vector<ContactRect> contacts;
};
inline uint64_t edge(uint32_t a,uint32_t b){return (uint64_t(std::min(a,b))<<32)|std::max(a,b);}
inline double length(const Vertex& a,const Vertex& b){return std::hypot(a.x-b.x,a.y-b.y);}
inline double desired_spacing(const Vertex& p,const std::array<double,3>& camera) {
    const double d=std::sqrt(std::pow(p.x-camera[0],2)+std::pow(p.y-camera[1],2)+std::pow(p.z-camera[2],2));
    return std::max(.0625,.0075*d+.0003*d*d);
}
inline uint8_t spacing_byte(double spacing) {
    return uint8_t(std::clamp(std::ceil(std::log2(std::max(spacing,.03125)/.03125)*255/12),0.,255.));
}
inline double decode_spacing(uint8_t value){return .03125*std::exp2(double(value)*12/255);}
inline void measure_spacing(Mesh& mesh) {
    for(auto& v:mesh.vertices)v.spacing=0;
    for(const auto& f:mesh.faces) {
        const uint32_t ids[3]={f.a,f.b,f.c};
        for(int i=0;i<3;++i){auto& a=mesh.vertices[ids[i]];auto& b=mesh.vertices[ids[(i+1)%3]];const float d=float(length(a,b));a.spacing=std::max(a.spacing,d);b.spacing=std::max(b.spacing,d);}
    }
    for(auto& v:mesh.vertices)v.spacing=float(decode_spacing(spacing_byte(v.spacing)));
}
inline float conservative_spacing(double value) {
    float result=float(value);
    if(double(result)<value)result=std::nextafter(result,std::numeric_limits<float>::infinity());
    return result;
}
inline void measure_spacing_exact(Mesh& mesh) {
    for(auto& v:mesh.vertices)v.spacing=0;
    for(const auto& f:mesh.faces) {
        const uint32_t ids[3]={f.a,f.b,f.c};
        for(int i=0;i<3;++i){auto& a=mesh.vertices[ids[i]];auto& b=mesh.vertices[ids[(i+1)%3]];
            const float d=conservative_spacing(length(a,b));a.spacing=std::max(a.spacing,d);b.spacing=std::max(b.spacing,d);}
    }
}
inline double rectangle_distance(double west,double east,double south,double north,const ContactRect& r) {
    return std::hypot(std::max({0.,r.west-east,west-r.east}),std::max({0.,r.south-north,south-r.north}));
}
inline double contact_covered_area(const Mesh& mesh,const ContactRect& r) {
    double area=0;
    for(const auto& f:mesh.faces) {
        const auto& a=mesh.vertices[f.a];const auto& b=mesh.vertices[f.b];const auto& c=mesh.vertices[f.c];
        if(std::max({a.x,b.x,c.x})<=r.west||std::min({a.x,b.x,c.x})>=r.east||
           std::max({a.y,b.y,c.y})<=r.south||std::min({a.y,b.y,c.y})>=r.north)continue;
        std::vector<std::array<double,2>> p{{a.x,a.y},{b.x,b.y},{c.x,c.y}};
        for(int side=0;side<4&&!p.empty();++side) {
            const int axis=side/2;const double bound=side==0?r.west:side==1?r.east:side==2?r.south:r.north;
            auto inside=[&](const std::array<double,2>& v){return side%2?v[axis]<=bound:v[axis]>=bound;};
            std::vector<std::array<double,2>> q;
            for(size_t i=0;i<p.size();++i) {
                const auto& u=p[i];const auto& v=p[(i+1)%p.size()];const bool ui=inside(u),vi=inside(v);
                if(ui)q.push_back(u);
                if(ui!=vi){const double t=(bound-u[axis])/(v[axis]-u[axis]);q.push_back({u[0]+t*(v[0]-u[0]),u[1]+t*(v[1]-u[1])});}
            }
            p=std::move(q);
        }
        double twice=0;for(size_t i=1;i+1<p.size();++i)twice+=(p[i][0]-p[0][0])*(p[i+1][1]-p[0][1])-(p[i][1]-p[0][1])*(p[i+1][0]-p[0][0]);
        area+=std::abs(twice)*.5;
    }
    return area;
}
inline double contact_spacing(const Mesh& mesh,const Face& face,const RefineOptions& options,bool strict=false) {
    const auto& a=mesh.vertices[face.a];const auto& b=mesh.vertices[face.b];const auto& c=mesh.vertices[face.c];
    const double west=std::min({a.x,b.x,c.x}),east=std::max({a.x,b.x,c.x});
    const double south=std::min({a.y,b.y,c.y}),north=std::max({a.y,b.y,c.y});
    double target=std::numeric_limits<double>::infinity();
    for(const auto& r:options.contacts) {
        const double dx=std::max({0.,r.west-east,west-r.east}),dy=std::max({0.,r.south-north,south-r.north});
        if(strict){if(dx==0&&dy==0)target=std::min(target,r.spacing);continue;}
        if(dx>64+std::max(2.,r.spacing*4)||dy>64+std::max(2.,r.spacing*4))continue;
        const double distance=std::hypot(dx,dy);
        // A full support ring keeps long incident edges outside the required
        // contact footprint from contaminating its spacing/LOD attributes.
        const double d=std::max(0.,distance-std::max(2.,r.spacing*4));
        if(d<=64)target=std::min(target,r.spacing*(1+std::pow(d/(4+4*r.spacing),2)));
    }
    return target;
}
inline double view_spacing(const Vertex& point,const RefineOptions& options,double source_max_edge) {
    double target=std::numeric_limits<double>::infinity();
    for(size_t i=0;i<options.cameras.size();++i) {
        const auto& camera=options.cameras[i];const auto& end=options.cameras[std::min(i+1,options.cameras.size()-1)];
        const double dx=end[0]-camera[0],dy=end[1]-camera[1],dz=end[2]-camera[2];
        const double px=point.x-camera[0],py=point.y-camera[1],pz=point.z-camera[2];
        const double xy=dx*dx+dy*dy,xyz=xy+dz*dz;
        const double txy=xy>0?std::clamp((px*dx+py*dy)/xy,0.,1.):0.;
        const double horizontal=std::hypot(px-txy*dx,py-txy*dy);
        if(horizontal>=options.radius_m)continue;
        const double t=xyz>0?std::clamp((px*dx+py*dy+pz*dz)/xyz,0.,1.):0.;
        const double distance=std::sqrt(std::pow(px-t*dx,2)+std::pow(py-t*dy,2)+std::pow(pz-t*dz,2));
        double requested=std::max(options.minimum_edge_m,distance*options.world_per_pixel*options.edge_pixels);
        const double outer=std::clamp((horizontal/options.radius_m-options.outer_fraction)/(1-options.outer_fraction),0.,1.);
        const double blend=outer*outer*(3-2*outer);
        if(blend>0)requested=std::exp(std::log(requested)*(1-blend)+std::log(std::max(requested,source_max_edge))*blend);
        target=std::min(target,requested);
    }
    return target;
}
inline Mesh refine_coastal(const Mesh& source,const std::array<double,3>& camera,size_t extra_budget,
                           const std::atomic_bool* cancel,const RefineOptions& supplied) {
    RefineOptions options=supplied;if(options.cameras.empty())options.cameras.push_back(camera);
    if(!std::isfinite(options.radius_m)||options.radius_m<128||options.radius_m>4096||
       !std::isfinite(options.edge_pixels)||options.edge_pixels<2||options.edge_pixels>32||
       !std::isfinite(options.world_per_pixel)||options.world_per_pixel<=0||
       !std::isfinite(options.minimum_edge_m)||options.minimum_edge_m<.05||options.minimum_edge_m>2||
       !std::isfinite(options.outer_fraction)||options.outer_fraction<.3||options.outer_fraction>=1||options.cameras.size()>33||options.contacts.size()>32)
        throw std::invalid_argument("Invalid coastal refinement options");
    for(const auto& v:options.cameras)for(double x:v)if(!std::isfinite(x))throw std::invalid_argument("Invalid coastal camera");
    for(const auto& r:options.contacts)if(!std::isfinite(r.west)||!std::isfinite(r.east)||!std::isfinite(r.south)||!std::isfinite(r.north)||
        !std::isfinite(r.spacing)||r.west>r.east||r.south>r.north||r.spacing<.05||r.spacing>4)throw std::invalid_argument("Invalid coastal contact rectangle");
    Mesh mesh=source;const size_t limit=source.faces.size()+extra_budget;double source_max_edge=0;
    for(const auto& r:options.contacts) {
        const double requested=(r.east-r.west)*(r.north-r.south);
        if(requested>0&&contact_covered_area(source,r)<requested-std::max(1e-6,requested*1e-8))++mesh.contact_uncovered_regions;
    }
    for(const auto& f:source.faces)source_max_edge=std::max({source_max_edge,length(source.vertices[f.a],source.vertices[f.b]),
        length(source.vertices[f.b],source.vertices[f.c]),length(source.vertices[f.c],source.vertices[f.a])});
    // Mandatory contact geometry is completed before view detail can consume
    // the budget. Each committed pass is conforming, including budget exits.
    for(int phase=0;phase<2;++phase)for(int pass=0;pass<12;++pass) {
        if(cancel&&cancel->load()){mesh.cancelled=true;return mesh;}
        if(phase==0&&options.contacts.empty())break;
        std::unordered_set<uint64_t> split;
        std::vector<std::pair<uint64_t,double>> priorities;
        for(const auto& f:mesh.faces) {
            const double contact=contact_spacing(mesh,f,options);
            const uint32_t ids[3]={f.a,f.b,f.c};
            for(int i=0;i<3;++i) {
                const auto& a=mesh.vertices[ids[i]];const auto& b=mesh.vertices[ids[(i+1)%3]];
                double target=contact,view=std::numeric_limits<double>::infinity();
                if(phase==1){Vertex mid;mid.x=(a.x+b.x)*.5;mid.y=(a.y+b.y)*.5;mid.z=(a.z+b.z)*.5;
                    view=std::min({view_spacing(a,options,source_max_edge),view_spacing(b,options,source_max_edge),view_spacing(mid,options,source_max_edge)});target=std::min(target,view);}
                const double edge_length=length(a,b);
                if(edge_length>target*1.001){const auto key=edge(ids[i],ids[(i+1)%3]);const bool inserted=split.insert(key).second;
                    if(phase==1&&inserted)priorities.push_back({key,edge_length/view});}
            }
        }
        if(split.empty())break;
        size_t count=mesh.faces.size();for(const auto& f:mesh.faces)count+=split.count(edge(f.a,f.b))+split.count(edge(f.b,f.c))+split.count(edge(f.c,f.a));
        bool final_budget_pass=false;
        if(count>limit) {
            mesh.limited=true;if(phase==0)break;
            // A split shared edge adds one triangle per incident face. Select
            // worst projected edges first using that exact conforming cost;
            // deterministic edge-ID ties avoid unordered-container ordering.
            std::unordered_map<uint64_t,unsigned> costs;
            for(const auto& f:mesh.faces)for(const auto key:{edge(f.a,f.b),edge(f.b,f.c),edge(f.c,f.a)})if(split.count(key))++costs[key];
            std::sort(priorities.begin(),priorities.end(),[](const auto& a,const auto& b){return a.second==b.second?a.first<b.first:a.second>b.second;});
            split.clear();count=mesh.faces.size();
            for(const auto& item:priorities){const size_t cost=costs[item.first];if(cost&&count+cost<=limit){split.insert(item.first);count+=cost;}}
            if(split.empty())break;final_budget_pass=true;
        }
        std::unordered_map<uint64_t,uint32_t> midpoints;
        auto midpoint=[&](uint32_t a,uint32_t b)->uint32_t {
            const auto key=edge(a,b);auto found=midpoints.find(key);if(found!=midpoints.end())return found->second;
            const auto u=mesh.vertices[a],v=mesh.vertices[b];const auto id=uint32_t(mesh.vertices.size());
            mesh.vertices.push_back({(u.x+v.x)*.5,(u.y+v.y)*.5,(u.z+v.z)*.5,(u.fade+v.fade)*.5f,0});midpoints.emplace(key,id);return id;};
        std::vector<Face> faces;faces.reserve(count);
        for(const auto& f:mesh.faces) {
            const uint32_t v[3]={f.a,f.b,f.c};int mask=0;uint32_t m[3]={};
            for(int i=0;i<3;++i)if(split.count(edge(v[i],v[(i+1)%3]))){mask|=1<<i;m[i]=midpoint(v[i],v[(i+1)%3]);}
            auto add=[&](uint32_t a,uint32_t b,uint32_t c){faces.push_back({a,b,c,f.parent});};
            if(mask==0)add(v[0],v[1],v[2]);
            else if(mask==7){add(v[0],m[0],m[2]);add(m[0],v[1],m[1]);add(m[2],m[1],v[2]);add(m[0],m[1],m[2]);}
            else if(mask==1||mask==2||mask==4){const int i=mask==1?0:mask==2?1:2;add(v[i],m[i],v[(i+2)%3]);add(m[i],v[(i+1)%3],v[(i+2)%3]);}
            else {const int i=mask==3?0:mask==6?1:2;const auto a=v[i],b=v[(i+1)%3],c=v[(i+2)%3],ab=m[i],bc=m[(i+1)%3];add(ab,b,bc);
                if(length(mesh.vertices[a],mesh.vertices[bc])<length(mesh.vertices[ab],mesh.vertices[c])){add(a,ab,bc);add(a,bc,c);}
                else{add(a,ab,c);add(ab,bc,c);}}
        }
        mesh.faces=std::move(faces);++mesh.passes;if(phase==0)++mesh.contact_passes;
        if(final_budget_pass)break;
    }
    measure_spacing_exact(mesh);
    for(const auto& f:mesh.faces) {
        const double contact=contact_spacing(mesh,f,options,true);double actual=0;
        for(uint32_t i:{f.a,f.b,f.c})actual=std::max(actual,double(mesh.vertices[i].spacing));
        if(std::isfinite(contact)){const double ratio=actual/contact;mesh.maximum_contact_ratio=std::max(mesh.maximum_contact_ratio,ratio);if(ratio>1.001)++mesh.contact_misses;}
        Vertex mid;mid.x=(mesh.vertices[f.a].x+mesh.vertices[f.b].x+mesh.vertices[f.c].x)/3;
        mid.y=(mesh.vertices[f.a].y+mesh.vertices[f.b].y+mesh.vertices[f.c].y)/3;mid.z=(mesh.vertices[f.a].z+mesh.vertices[f.b].z+mesh.vertices[f.c].z)/3;
        const double desired=view_spacing(mid,options,source_max_edge);if(std::isfinite(desired))mesh.maximum_view_ratio=std::max(mesh.maximum_view_ratio,actual/desired);
    }
    return mesh;
}
inline Mesh refine(const Mesh& source,const std::array<double,3>& camera,size_t extra_budget=600000,const std::atomic_bool* cancel=nullptr,const RefineOptions* options=nullptr) {
    if(options)return refine_coastal(source,camera,extra_budget,cancel,*options);
    Mesh mesh=source;const size_t limit=source.faces.size()+extra_budget;
    for(int pass=0;pass<9;++pass) {
        if(cancel&&cancel->load()){mesh.cancelled=true;return mesh;}
        std::unordered_set<uint64_t> split;
        for(const auto& f:mesh.faces) {
            uint32_t ids[3]={f.a,f.b,f.c};
            for(int i=0;i<3;++i) {
                const auto& a=mesh.vertices[ids[i]];const auto& b=mesh.vertices[ids[(i+1)%3]];
                Vertex mid;mid.x=(a.x+b.x)*.5;mid.y=(a.y+b.y)*.5;mid.z=(a.z+b.z)*.5;
                // Distant source edges stay unchanged. Inside 128 m, each
                // shared edge receives one decision, independent of face order.
                if(std::hypot(mid.x-camera[0],mid.y-camera[1])<128&&length(a,b)>desired_spacing(mid,camera)*1.001)
                    split.insert(edge(ids[i],ids[(i+1)%3]));
            }
        }
        if(split.empty())break;
        size_t count=mesh.faces.size();
        for(const auto& f:mesh.faces)count+=split.count(edge(f.a,f.b))+split.count(edge(f.b,f.c))+split.count(edge(f.c,f.a));
        if(count>limit){mesh.limited=true;break;} // Retain a complete conforming pass.
        std::unordered_map<uint64_t,uint32_t> midpoints;
        auto midpoint=[&](uint32_t a,uint32_t b)->uint32_t {
            const auto key=edge(a,b);const auto found=midpoints.find(key);if(found!=midpoints.end())return found->second;
            const auto u=mesh.vertices[a],v=mesh.vertices[b];const auto id=uint32_t(mesh.vertices.size());
            mesh.vertices.push_back({(u.x+v.x)*.5,(u.y+v.y)*.5,(u.z+v.z)*.5,(u.fade+v.fade)*.5f,0});midpoints.emplace(key,id);return id;
        };
        std::vector<Face> faces;faces.reserve(count);
        for(const auto& f:mesh.faces) {
            const uint32_t v[3]={f.a,f.b,f.c};int mask=0;uint32_t m[3]={};
            for(int i=0;i<3;++i)if(split.count(edge(v[i],v[(i+1)%3]))){mask|=1<<i;m[i]=midpoint(v[i],v[(i+1)%3]);}
            auto add=[&](uint32_t a,uint32_t b,uint32_t c){faces.push_back({a,b,c,f.parent});};
            if(mask==0)add(v[0],v[1],v[2]);
            else if(mask==7){add(v[0],m[0],m[2]);add(m[0],v[1],m[1]);add(m[2],m[1],v[2]);add(m[0],m[1],m[2]);}
            else if(mask==1||mask==2||mask==4){const int i=mask==1?0:mask==2?1:2;add(v[i],m[i],v[(i+2)%3]);add(m[i],v[(i+1)%3],v[(i+2)%3]);}
            else {
                // Rotate until edges AB and BC are split. Triangulate the
                // remaining quad with its shorter diagonal, keeping winding.
                const int i=mask==3?0:mask==6?1:2;
                const auto a=v[i],b=v[(i+1)%3],c=v[(i+2)%3],ab=m[i],bc=m[(i+1)%3];add(ab,b,bc);
                if(length(mesh.vertices[a],mesh.vertices[bc])<length(mesh.vertices[ab],mesh.vertices[c])){add(a,ab,bc);add(a,bc,c);}
                else{add(a,ab,c);add(ab,bc,c);}
            }
        }
        mesh.faces=std::move(faces);++mesh.passes;
    }
    measure_spacing(mesh);
    // Red/green topology creates incidental extra-fine edges. Do not let those
    // locally admit higher wave bands than their neighbours: use the smooth
    // requested resolution as a lower bound on the incident-edge attribute.
    for(auto& v:mesh.vertices)v.spacing=std::max(v.spacing,float(std::min(128.,desired_spacing(v,camera))));
    return mesh;
}
}
