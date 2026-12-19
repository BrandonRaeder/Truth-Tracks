#pragma once
// Original TruthTracks implementation, MIT. Linear deep-water Airy pressure
// head and particle velocity from the same directional Fourier realization.
// External CPU physics support; no Unreal or third-party runtime dependency.
#include "TruthOceanSpectrum.h"
#include <memory>

namespace truthocean {
using FluidSample=std::array<double,5>; // surface eta, pressure/(rho*g), uE,uN,uUp
struct FluidLayer {double z=0;std::array<std::array<std::vector<double>,4>,CascadeCount> fields;};
struct FluidFrame {Parameters parameters;double time=0;bool pressure_only=false;std::vector<FluidLayer> layers;};
inline void validate_depths(const std::vector<double>& depths,int grid) {
    if(depths.size()<2||depths.size()>64||depths[0]!=0||grid>256||uint64_t(depths.size())*grid*grid*128>256ull*1024*1024)
        throw std::invalid_argument("Fluid depth grid exceeds bounds");
    for(size_t i=0;i<depths.size();++i)if(!std::isfinite(depths[i])||depths[i]<-100||(i&&depths[i]>=depths[i-1]))
        throw std::invalid_argument("Fluid depths must decrease from zero");
}
inline std::vector<double> fluid_inverse(std::vector<Complex> values,int n) {
    std::vector<Complex> line(n);
    for(int y=0;y<n;++y){for(int x=0;x<n;++x)line[x]=values[size_t(y)*n+x];inverse_fft(line);for(int x=0;x<n;++x)values[size_t(y)*n+x]=line[x];}
    for(int x=0;x<n;++x){for(int y=0;y<n;++y)line[y]=values[size_t(y)*n+x];inverse_fft(line);for(int y=0;y<n;++y)values[size_t(y)*n+x]=line[y];}
    std::vector<double> result;result.reserve(values.size());for(const auto& value:values)result.push_back(value.real());return result;
}
inline FluidFrame fluid_frame(const Spectrum& spectrum,double time,const std::vector<double>& depths,bool pressure_only=false) {
    validate(spectrum.parameters);validate_depths(depths,spectrum.parameters.grid);
    if(!std::isfinite(time)||std::abs(time)>86400)throw std::invalid_argument("Invalid fluid clock");
    FluidFrame result;result.parameters=spectrum.parameters;result.time=time;result.pressure_only=pressure_only;result.layers.resize(depths.size());
    for(size_t layer=0;layer<depths.size();++layer)result.layers[layer].z=depths[layer];
    const int n=spectrum.parameters.grid;const size_t size=size_t(n)*n;
    for(int c=0;c<CascadeCount;++c) {
        std::vector<Complex> elevation(size),difference(size);
        for(int y=0;y<n;++y)for(int x=0;x<n;++x) {
            const size_t index=size_t(y)*n+x,opposite=size_t((n-y)%n)*n+(n-x)%n;const auto& mode=spectrum.modes[c][index];
            const Complex phase=std::polar(1.,-mode.omega*time);
            const Complex a=mode.h0*phase,b=std::conj(spectrum.modes[c][opposite].h0)*std::conj(phase);
            elevation[index]=a+b;difference[index]=a-b;
        }
        for(size_t layer=0;layer<depths.size();++layer)for(int channel=0;channel<(pressure_only?1:4);++channel) {
            std::vector<Complex> values(size);
            for(size_t i=0;i<size;++i) {
                const auto& mode=spectrum.modes[c][i];const double k=std::hypot(mode.kx,mode.ky),decay=std::exp(k*depths[layer]);
                if(channel==0)values[i]=elevation[i]*decay;
                else if(channel==3)values[i]=Complex(0,-mode.omega)*difference[i]*decay;
                else if(k>0)values[i]=mode.omega*(channel==1?mode.kx:mode.ky)/k*difference[i]*decay;
            }
            result.layers[layer].fields[c][channel]=fluid_inverse(std::move(values),n);
        }
    }
    return result;
}
struct FluidWeights {std::array<size_t,4> indices;std::array<double,4> weights;};
inline FluidWeights fluid_weights(int n,double period,double east,double north) {
    auto wrap=[&](double value){const double raw=std::fmod(value/period*n,double(n)),positive=raw<0?raw+n:raw;return positive>=n?0.:positive;};
    const double x=wrap(east),y=wrap(north);const int ix=int(std::floor(x)),iy=int(std::floor(y));const double fx=x-ix,fy=y-iy;
    return {{size_t(iy)*n+ix,size_t(iy)*n+(ix+1)%n,size_t((iy+1)%n)*n+ix,size_t((iy+1)%n)*n+(ix+1)%n},
            {(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx}};
}
inline double fluid_bilinear(const std::vector<double>& values,const FluidWeights& weights) {
    double result=0;for(int i=0;i<4;++i)result+=weights.weights[i]*values[weights.indices[i]];return result;
}
inline FluidSample sample_fluid(const FluidFrame& frame,double east,double north,double z) {
    if(!std::isfinite(east)||!std::isfinite(north)||!std::isfinite(z)||std::max(std::abs(east),std::abs(north))>50000||frame.layers.size()<2||z>0||z<frame.layers.back().z)
        throw std::invalid_argument("Fluid query outside bounded ENU/depth domain");
    size_t lower=0;while(lower+2<frame.layers.size()&&z<frame.layers[lower+1].z)++lower;
    const auto& a=frame.layers[lower];const auto& b=frame.layers[lower+1];const double fraction=(a.z-z)/(a.z-b.z);FluidSample result{0,0,0,0,0};const int n=frame.parameters.grid;
    for(int c=0;c<CascadeCount;++c) {
        const auto weights=fluid_weights(n,frame.parameters.lengths_m[c],east,north);result[0]+=fluid_bilinear(frame.layers[0].fields[c][0],weights);
        for(int channel=0;channel<(frame.pressure_only?1:4);++channel)result[channel+1]+=(1-fraction)*fluid_bilinear(a.fields[c][channel],weights)+fraction*fluid_bilinear(b.fields[c][channel],weights);
    }
    return result;
}
}
