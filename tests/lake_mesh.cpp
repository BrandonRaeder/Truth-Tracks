#include "../Source/TruthTracks/AdaptiveLakeMesh.h"
#include <cassert>
#include <iostream>
#include <fstream>
#include <chrono>
using namespace truthlake;
double area(const Mesh& m){double sum=0;for(auto f:m.faces){auto a=m.vertices[f.a],b=m.vertices[f.b],c=m.vertices[f.c];double x=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);assert(x>0);sum+=x*.5;}return sum;}
int main(int argc,char** argv) {
    static_assert(sizeof(Vertex)==32&&sizeof(Face)==16);
    Mesh source;
    if(argc==6) {
        std::ifstream in(argv[1],std::ios::binary);char magic[8];uint32_t v=0,f=0;in.read(magic,8);in.read(reinterpret_cast<char*>(&v),4);in.read(reinterpret_cast<char*>(&f),4);
        assert(v<1000001&&f<2000001);source.vertices.resize(v);source.faces.resize(f);in.read(reinterpret_cast<char*>(source.vertices.data()),v*sizeof(Vertex));in.read(reinterpret_cast<char*>(source.faces.data()),f*sizeof(Face));assert(in.good());
        auto start=std::chrono::steady_clock::now();auto m=refine(source,{std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5])});
        std::ofstream out(argv[2],std::ios::binary);v=uint32_t(m.vertices.size());f=uint32_t(m.faces.size());out.write(magic,8);out.write(reinterpret_cast<const char*>(&v),4);out.write(reinterpret_cast<const char*>(&f),4);out.write(reinterpret_cast<const char*>(m.vertices.data()),v*sizeof(Vertex));out.write(reinterpret_cast<const char*>(m.faces.data()),f*sizeof(Face));assert(out.good());
        std::cout<<"LAKE_MESH_REAL vertices="<<v<<" faces="<<f<<" passes="<<m.passes<<" limited="<<m.limited<<" ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";return 0;
    }
    constexpr int n=50;
    for(int y=0;y<=n;++y)for(int x=0;x<=n;++x)source.vertices.push_back({x*2.-50,y*2.-50,0,1,2});
    for(int y=0;y<n;++y)for(int x=0;x<n;++x) {
        if(x>=23&&x<27&&y>=23&&y<27)continue;
        auto a=uint32_t(y*(n+1)+x),b=a+1,c=a+n+1,d=c+1;source.faces.push_back({a,b,c,uint32_t(source.faces.size())});source.faces.push_back({b,d,c,uint32_t(source.faces.size())});
    }
    const double original=area(source);
    for(auto camera:std::vector<std::array<double,3>>{{8,0,1.8},{-8,0,1.8},{0,0,500}}) {
        auto mesh=refine(source,camera,600000);assert(std::abs(area(mesh)-original)<1e-7);
        std::unordered_map<uint64_t,int> counts;
        for(auto f:mesh.faces){const uint32_t v[3]={f.a,f.b,f.c};for(int i=0;i<3;++i){++counts[edge(v[i],v[(i+1)%3])];const auto& a=mesh.vertices[v[i]];const auto& b=mesh.vertices[v[(i+1)%3]];assert(a.spacing+1e-5>=length(a,b)&&b.spacing+1e-5>=length(a,b));}}
        for(auto [e,count]:counts){assert(count==1||count==2);if(count==1){auto a=mesh.vertices[uint32_t(e>>32)],b=mesh.vertices[uint32_t(e)];const double x=(a.x+b.x)*.5,y=(a.y+b.y)*.5;assert(std::abs(x)==50||std::abs(y)==50||(std::abs(x)==4&&std::abs(y)<=4)||(std::abs(y)==4&&std::abs(x)<=4));}}
        assert(mesh.faces.size()<=source.faces.size()+600000);
    }
    auto limited=refine(source,{0,0,0},0);assert(limited.limited&&limited.faces.size()==source.faces.size());
    std::atomic_bool cancel=true;assert(refine(source,{0,0,0},600000,&cancel).cancelled);
    for(double x=.032;x<100;x*=1.02){const double encoded=decode_spacing(spacing_byte(x));assert(encoded>=x-1e-12&&encoded/x<1.034);}
    std::cout<<"LAKE_MESH_PASS area="<<original<<" conforming_island=1 spacing_conservative=1 budget_and_cancel=1\n";
}
