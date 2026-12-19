// Copyright (c) 2026 TruthTracks contributors. SPDX-License-Identifier: MIT
#include "../Source/TruthTracks/AdaptiveLakeMesh.h"
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
using namespace truthlake;
static Mesh grid(int n,double step,bool hole=false) {
    Mesh m;for(int y=0;y<=n;++y)for(int x=0;x<=n;++x)m.vertices.push_back({(x-n/2)*step,(y-n/2)*step,0,1,0});
    for(int y=0;y<n;++y)for(int x=0;x<n;++x) {
        if(hole&&x==n/2&&y==n/2)continue;
        const auto a=uint32_t(y*(n+1)+x),b=a+1,c=a+n+1,d=c+1;
        m.faces.push_back({a,b,c,uint32_t(m.faces.size())});m.faces.push_back({b,d,c,uint32_t(m.faces.size())});
    }return m;
}
static double area(const Mesh& m) {
    double total=0;for(const auto& f:m.faces){const auto& a=m.vertices[f.a];const auto& b=m.vertices[f.b];const auto& c=m.vertices[f.c];
        const double v=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);assert(v>0);total+=v*.5;}return total;
}
static void check(const Mesh& source,const Mesh& m) {
    assert(std::abs(area(source)-area(m))<1e-6);
    std::unordered_map<uint64_t,int> counts;
    for(const auto& f:m.faces)for(int i=0;i<3;++i){const uint32_t ids[3]={f.a,f.b,f.c};const auto a=ids[i],b=ids[(i+1)%3];
        ++counts[edge(a,b)];assert(m.vertices[a].spacing>=length(m.vertices[a],m.vertices[b]));assert(m.vertices[b].spacing>=length(m.vertices[a],m.vertices[b]));}
    // Every remaining boundary must be on an original boundary, so hanging
    // shared edges cannot masquerade as valid one-sided mesh boundaries.
    std::unordered_map<uint64_t,int> originals;for(const auto& f:source.faces){++originals[edge(f.a,f.b)];++originals[edge(f.b,f.c)];++originals[edge(f.c,f.a)];}
    for(const auto& [e,count]:counts){assert(count==1||count==2);if(count!=1)continue;
        const auto& a=m.vertices[uint32_t(e>>32)];const auto& b=m.vertices[uint32_t(e)];bool found=false;
        for(const auto& [oe,oc]:originals)if(oc==1){const auto& p=source.vertices[uint32_t(oe>>32)];const auto& q=source.vertices[uint32_t(oe)];
            auto on=[&](const Vertex& v){return std::abs((v.x-p.x)*(q.y-p.y)-(v.y-p.y)*(q.x-p.x))<1e-9&&v.x>=std::min(p.x,q.x)-1e-9&&v.x<=std::max(p.x,q.x)+1e-9&&v.y>=std::min(p.y,q.y)-1e-9&&v.y<=std::max(p.y,q.y)+1e-9;};
            if(on(a)&&on(b)){found=true;break;}}
        assert(found);
    }
}
int main(int argc,char** argv) {
    if(argc==3) {
        std::ifstream input(argv[1],std::ios::binary);char magic[8];uint32_t v=0,f=0;input.read(magic,8);input.read(reinterpret_cast<char*>(&v),4);input.read(reinterpret_cast<char*>(&f),4);
        assert(v<1000001&&f<2000001);Mesh source;source.vertices.resize(v);source.faces.resize(f);input.read(reinterpret_cast<char*>(source.vertices.data()),v*sizeof(Vertex));input.read(reinterpret_cast<char*>(source.faces.data()),f*sizeof(Face));assert(input.good());
        std::ifstream options(argv[2]);int jobs=0;options>>jobs;assert(jobs>0&&jobs<=16);
        for(int job=0;job<jobs;++job){std::string name;size_t budget=0,nc=0,nr=0;RefineOptions o;options>>name>>budget>>o.radius_m>>o.edge_pixels>>o.world_per_pixel>>o.minimum_edge_m>>o.outer_fraction>>nc>>nr;
            assert(nc<=33&&nr<=32);o.cameras.resize(nc);o.contacts.resize(nr);for(auto& p:o.cameras)options>>p[0]>>p[1]>>p[2];for(auto& r:o.contacts)options>>r.west>>r.east>>r.south>>r.north>>r.spacing;assert(options.good());
            const auto start=std::chrono::steady_clock::now();auto m=refine(source,o.cameras.front(),budget,nullptr,&o);
            std::cout<<"COASTAL_REAL name="<<name<<" vertices="<<m.vertices.size()<<" faces="<<m.faces.size()<<" passes="<<m.passes<<" contact_passes="<<m.contact_passes<<" limited="<<m.limited<<" misses="<<m.contact_misses<<" uncovered="<<m.contact_uncovered_regions<<" contact_ratio="<<m.maximum_contact_ratio<<" view_ratio="<<m.maximum_view_ratio<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
        }return 0;
    }
    const auto source=grid(12,4,true);RefineOptions o;o.cameras={{{-18,-12,22}},{{18,-12,22}}};o.contacts={{-18,-14,-2,2,.25}};o.world_per_pixel=36./28/1280;
    const auto m=refine(source,o.cameras[0],300000,nullptr,&o);check(source,m);assert(!m.cancelled&&!m.contact_misses&&!m.contact_uncovered_regions&&m.maximum_contact_ratio<=1.001);
    auto limited=refine(source,o.cameras[0],0,nullptr,&o);check(source,limited);assert(limited.limited&&limited.contact_misses>0);
    auto viewOnly=o;viewOnly.contacts.clear();viewOnly.cameras={{{0,-12,1.8}}};
    auto bounded=refine(source,viewOnly.cameras[0],3000,nullptr,&viewOnly);check(source,bounded);
    assert(bounded.limited&&bounded.faces.size()<=source.faces.size()+3000&&bounded.faces.size()>source.faces.size()+2500);
    auto repeat=refine(source,viewOnly.cameras[0],3000,nullptr,&viewOnly);assert(repeat.faces.size()==bounded.faces.size());
    for(size_t i=0;i<repeat.faces.size();++i){const auto& a=repeat.faces[i];const auto& b=bounded.faces[i];assert(a.a==b.a&&a.b==b.b&&a.c==b.c&&a.parent==b.parent);}
    auto hole=o;hole.contacts={{0,4,0,4,.25}};assert(refine(source,hole.cameras[0],0,nullptr,&hole).contact_uncovered_regions==1);
    auto outside=o;outside.contacts={{100,104,0,4,.25}};assert(refine(source,outside.cameras[0],0,nullptr,&outside).contact_uncovered_regions==1);
    auto contactOnly=o;contactOnly.cameras={{{0,0,100000}}};auto priority=refine(source,contactOnly.cameras[0],300000,nullptr,&contactOnly);assert(!priority.contact_misses&&priority.contact_passes==m.contact_passes);
    Vertex middle;middle.x=0;middle.y=-12;assert(std::abs(view_spacing(middle,o,6)-22*o.world_per_pixel*o.edge_pixels)<1e-12);
    std::atomic_bool cancel=true;assert(refine(source,o.cameras[0],300000,&cancel,&o).cancelled);
    auto invalid=o;invalid.edge_pixels=0;bool caught=false;try{refine(source,o.cameras[0],300000,nullptr,&invalid);}catch(const std::invalid_argument&){caught=true;}assert(caught);
    std::cout<<"COASTAL_PASS contact_priority=1 conservative_edges=1 conforming_hole=1 uncovered_refusal=1 budget_and_cancel=1 continuous_camera=1 priority_budget_determinism=1\n";
}
