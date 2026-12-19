// Original TruthTracks implementation, MIT; see Plugins/TruthOcean/LICENSE.
// Standalone bounded binary query process. No Unreal or third-party runtime.
#include "../Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

template<class T>void read(std::ifstream& s,T& value){s.read(reinterpret_cast<char*>(&value),sizeof(T));if(!s)throw std::invalid_argument("Truncated ocean request");}
template<class T>void write(std::ofstream& s,const T& value){s.write(reinterpret_cast<const char*>(&value),sizeof(T));}
int main(int argc,char** argv) {
    try {
        if(argc!=3)return 2;std::ifstream input(argv[1],std::ios::binary|std::ios::ate);if(!input)return 3;
        const auto size=input.tellg();if(size<64||size>64*1024*1024)throw std::invalid_argument("Ocean request size outside bounds");input.seekg(0);
        char magic[8];input.read(magic,8);if(std::memcmp(magic,"TTOSQRY2",8))throw std::invalid_argument("Invalid ocean request magic");
        uint32_t grid,seed,times,points;double wind,fetch,from;read(input,grid);read(input,seed);read(input,wind);read(input,fetch);read(input,from);read(input,times);read(input,points);
        if(grid>256||times==0||points==0||times>500000||points>4096||uint64_t(times)*points>2000000)throw std::invalid_argument("Ocean request exceeds bounded query budget");
        const uint64_t expected=48+uint64_t(times)*(8+uint64_t(points)*16);if(uint64_t(size)!=expected)throw std::invalid_argument("Ocean request length mismatch");
        truthocean::Parameters parameters;parameters.grid=int(grid);parameters.seed=seed;parameters.wind_u10_mps=wind;parameters.fetch_m=fetch;parameters.wind_from_deg=from;
        const auto spectrum=truthocean::generate(parameters);
        std::ofstream output(argv[2],std::ios::binary);if(!output)return 4;output.write("TTOSANS2",8);write(output,times);write(output,points);
        for(uint32_t t=0;t<times;++t){double time;read(input,time);const auto frame=truthocean::surface_frame(spectrum,time);
            for(uint32_t p=0;p<points;++p){double east,north;read(input,east);read(input,north);const auto sample=truthocean::sample_surface(frame,east,north);for(double value:sample)write(output,value);}}
        output.close();if(!output)return 5;return 0;
    }catch(const std::exception& error){std::cerr<<"OCEAN_QUERY_REJECTED "<<error.what()<<"\n";return 6;}
}
