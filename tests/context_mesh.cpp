#include "../Source/TruthTracks/ContextMesh.h"
#include <cassert>
#include <iostream>
#include <limits>
int main() {
    const uint32_t h[]={0x31435454,1,3,3};
    const truthcontext::Vertex v[]={{0,0,0,0},{10,0,1,1},{0,10,2,.5f}};
    const uint32_t i[]={0,1,2};std::vector<uint8_t> bytes(16+sizeof(v)+sizeof(i));
    std::memcpy(bytes.data(),h,16);std::memcpy(bytes.data()+16,v,sizeof(v));std::memcpy(bytes.data()+16+sizeof(v),i,sizeof(i));
    truthcontext::Mesh mesh;std::string error;assert(mesh.load(bytes.data(),bytes.size(),error));assert(mesh.vertices.size()==3&&mesh.indices.size()==3);
    assert(!mesh.load(bytes.data(),bytes.size()-1,error));assert(mesh.vertices.empty());
    auto bad=bytes;uint32_t count=0xffffffff;std::memcpy(bad.data()+8,&count,4);assert(!mesh.load(bad.data(),bad.size(),error));
    bad=bytes;count=3;std::memcpy(bad.data()+16+sizeof(v),&count,4);assert(!mesh.load(bad.data(),bad.size(),error));
    bad=bytes;float nan=std::numeric_limits<float>::quiet_NaN();std::memcpy(bad.data()+16,&nan,4);assert(!mesh.load(bad.data(),bad.size(),error));
    bad=bytes;float fade=1.01f;std::memcpy(bad.data()+28,&fade,4);assert(!mesh.load(bad.data(),bad.size(),error));
    const uint32_t empty[]={0x31435454,1,0,0};assert(mesh.load(empty,sizeof(empty),error));
    bad=bytes;float far=100000;std::memcpy(bad.data()+16,&far,4);
    assert(!mesh.load(bad.data(),bad.size(),error));
    assert(mesh.load(bad.data(),bad.size(),error,truthcontext::Bounds::Horizon));
    far=200001;std::memcpy(bad.data()+16,&far,4);assert(!mesh.load(bad.data(),bad.size(),error,truthcontext::Bounds::Horizon));
    mesh.vertices={{-3,-3,0,0},{3,-3,0,0},{0,3,0,0}};mesh.indices={0,1,2};assert(!mesh.avoids_rectangle(-1,-1,1,1));
    mesh.vertices={{1,-3,0,0},{3,-3,0,0},{1,3,0,0}};assert(mesh.avoids_rectangle(-1,-1,1,1));
    mesh.vertices={{-2,0,0,0},{0,-2,0,0},{-2,-2,0,0}};assert(mesh.avoids_rectangle(-1,-1,1,1));
    mesh.vertices={{-2,.5f,0,0},{.5f,-2,0,0},{-2,-2,0,0}};assert(!mesh.avoids_rectangle(-1,-1,1,1));
    std::cout<<"Context mesh rejects truncated files, oversized allocations, invalid indices, nonfinite vertices and invalid wave weights.\n";
}
