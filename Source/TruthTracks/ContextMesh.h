#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace truthcontext {
enum class Bounds {Context,Horizon};
struct Vertex {float east,north,up,waveFade;};
struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    bool avoids_rectangle(double west,double south,double east,double north) const {
        // Test the open interior, allowing quantized vertices on the seam.
        west+=.01;south+=.01;east-=.01;north-=.01;
        for(size_t face=0;face<indices.size();face+=3) {
            const auto& a=vertices[indices[face]];const auto& b=vertices[indices[face+1]];const auto& c=vertices[indices[face+2]];
            if((a.east<=west&&b.east<=west&&c.east<=west)||(a.east>=east&&b.east>=east&&c.east>=east)||
               (a.north<=south&&b.north<=south&&c.north<=south)||(a.north>=north&&b.north>=north&&c.north>=north))continue;
            const Vertex* points[]={&a,&b,&c};
            for(int edge=0;edge<3;++edge) {
                const auto& p=*points[edge];const auto& q=*points[(edge+1)%3];
                double enter=0,leave=1;bool intersects=true;
                const double start[]={p.east,p.north},delta[]={q.east-p.east,q.north-p.north},low[]={west,south},high[]={east,north};
                for(int axis=0;axis<2;++axis) {
                    if(std::abs(delta[axis])<1e-12){if(start[axis]<=low[axis]||start[axis]>=high[axis])intersects=false;}
                    else {double x=(low[axis]-start[axis])/delta[axis],y=(high[axis]-start[axis])/delta[axis];if(x>y)std::swap(x,y);enter=std::max(enter,x);leave=std::min(leave,y);}
                }
                if(intersects&&leave>enter&&leave>0&&enter<1)return false;
            }
            const double x=(west+east)*.5,y=(south+north)*.5;
            const double ab=(b.east-a.east)*(y-a.north)-(b.north-a.north)*(x-a.east);
            const double bc=(c.east-b.east)*(y-b.north)-(c.north-b.north)*(x-b.east);
            const double ca=(a.east-c.east)*(y-c.north)-(a.north-c.north)*(x-c.east);
            if((ab>=0&&bc>=0&&ca>=0)||(ab<=0&&bc<=0&&ca<=0))return false;
        }
        return true;
    }
    bool load(const void* source,size_t bytes,std::string& error,Bounds bounds=Bounds::Context) {
        vertices.clear();indices.clear();
        auto fail=[&](const char* text){error=text;vertices.clear();indices.clear();return false;};
        if(bytes<16||bytes>48*1024*1024)return fail("Context file size");
        uint32_t header[4];std::memcpy(header,source,16);
        const uint32_t count=header[2],length=header[3];
        if(header[0]!=0x31435454||header[1]!=1||count>1000000||length>6000000||length%3||
           ((count==0)!=(length==0))||(count>0&&count<3)||bytes!=16ull+count*16ull+length*4ull)return fail("Context header or length");
        const auto* data=static_cast<const uint8_t*>(source);
        vertices.resize(count);indices.resize(length);
        if(count)std::memcpy(vertices.data(),data+16,count*16ull);
        if(length)std::memcpy(indices.data(),data+16+count*16ull,length*4ull);
        const float maximum=bounds==Bounds::Horizon?200000.f:40000.f;
        for(const auto& v:vertices)if(!std::isfinite(v.east)||!std::isfinite(v.north)||!std::isfinite(v.up)||!std::isfinite(v.waveFade)||
            std::abs(v.east)>maximum||std::abs(v.north)>maximum||std::abs(v.up)>20000||v.waveFade<0||v.waveFade>1)return fail("Context vertex bounds");
        for(auto index:indices)if(index>=count)return fail("Context index bounds");
        return true;
    }
};
}
