// Original TruthTracks C ABI, MIT; see Plugins/TruthOcean/LICENSE.
#include "../Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h"
#include <limits>
#include <string>
#ifdef _WIN32
#define TTFLUID_API extern "C" __declspec(dllexport)
#else
#define TTFLUID_API extern "C"
#endif
namespace {
thread_local std::string Error;
struct Sampler {
    truthocean::Spectrum spectrum;
    std::vector<double> depths;
    double hz=0,time=std::numeric_limits<double>::quiet_NaN(),fraction=0;bool pressure_only=false;
    std::unique_ptr<truthocean::FluidFrame> lower,upper;
    void advance(double value) {
        if(!std::isfinite(value)||std::abs(value)>86400)throw std::invalid_argument("Invalid fluid time");
        if(hz==0){if(!lower||lower->time!=value)lower=std::make_unique<truthocean::FluidFrame>(truthocean::fluid_frame(spectrum,value,depths,pressure_only));upper.reset();fraction=0;}
        else {
            const double index=value==86400?std::round(value*hz)-1:std::floor(value*hz);
            const double start=index/hz,end=std::min(86400.,(index+1)/hz);
            if(!lower||lower->time!=start) {
                if(upper&&upper->time==start)lower=std::move(upper);
                else lower=std::make_unique<truthocean::FluidFrame>(truthocean::fluid_frame(spectrum,start,depths,pressure_only));
                upper=std::make_unique<truthocean::FluidFrame>(truthocean::fluid_frame(spectrum,end,depths,pressure_only));
            }
            fraction=std::clamp((value-start)/(end-start),0.,1.);
        }
        time=value;
    }
};
}
TTFLUID_API const char* ttfluid_error(){return Error.c_str();}
TTFLUID_API void* ttfluid_create(int grid,double wind,double fetch,double from,int seed,const double* depths,int depth_count,double field_hz) {
    try {
        Error.clear();if(!depths||depth_count<2||depth_count>64||!std::isfinite(field_hz)||(field_hz!=0&&(field_hz<15||field_hz>120)))throw std::invalid_argument("Invalid fluid initialization");
        truthocean::Parameters p;p.grid=grid;p.wind_u10_mps=wind;p.fetch_m=fetch;p.wind_from_deg=from;p.seed=uint32_t(seed);
        auto sampler=std::make_unique<Sampler>();sampler->spectrum=truthocean::generate(p);sampler->depths.assign(depths,depths+depth_count);truthocean::validate_depths(sampler->depths,grid);sampler->hz=field_hz;
        return sampler.release();
    }catch(const std::exception& error){Error=error.what();return nullptr;}
}
TTFLUID_API void ttfluid_destroy(void* handle){delete static_cast<Sampler*>(handle);}
// Same field, omitting unused velocity FFTs for offline pressure integration.
TTFLUID_API void* ttfluid_create_pressure(int grid,double wind,double fetch,double from,int seed,const double* depths,int depth_count,double field_hz) {
    auto* handle=static_cast<Sampler*>(ttfluid_create(grid,wind,fetch,from,seed,depths,depth_count,field_hz));
    if(handle)handle->pressure_only=true;return handle;
}
TTFLUID_API int ttfluid_advance(void* handle,double time) {
    try {Error.clear();if(!handle)throw std::invalid_argument("Missing fluid handle");static_cast<Sampler*>(handle)->advance(time);return 0;}
    catch(const std::exception& error){Error=error.what();return 1;}
}
TTFLUID_API int ttfluid_sample(void* handle,const double* points,int count,double* output) {
    try {
        Error.clear();if(!handle||!points||!output||count<1||count>200000)throw std::invalid_argument("Invalid fluid sample request");
        auto& sampler=*static_cast<Sampler*>(handle);if(!sampler.lower)throw std::invalid_argument("Advance the fluid clock before sampling");
        for(int i=0;i<count;++i){const double* p=points+size_t(i)*3;if(!std::isfinite(p[0])||!std::isfinite(p[1])||!std::isfinite(p[2])||std::max(std::abs(p[0]),std::abs(p[1]))>50000||p[2]>0||p[2]<sampler.depths.back())throw std::invalid_argument("Fluid sample outside ENU/depth bounds");}
        for(int i=0;i<count;++i){const double* p=points+size_t(i)*3;auto a=truthocean::sample_fluid(*sampler.lower,p[0],p[1],p[2]);
            if(sampler.upper){const auto b=truthocean::sample_fluid(*sampler.upper,p[0],p[1],p[2]);for(int c=0;c<5;++c)a[c]=(1-sampler.fraction)*a[c]+sampler.fraction*b[c];}
            for(int c=0;c<5;++c)output[size_t(i)*5+c]=a[c];}
        return 0;
    }catch(const std::exception& error){Error=error.what();return 1;}
}
TTFLUID_API int ttfluid_interval(void* handle,double* output) {
    try {Error.clear();if(!handle||!output)throw std::invalid_argument("Invalid fluid interval request");const auto& sampler=*static_cast<Sampler*>(handle);
        if(!sampler.lower)throw std::invalid_argument("Fluid clock not initialized");output[0]=sampler.time;output[1]=sampler.lower->time;output[2]=sampler.upper?sampler.upper->time:sampler.lower->time;return 0;
    }catch(const std::exception& error){Error=error.what();return 1;}
}
