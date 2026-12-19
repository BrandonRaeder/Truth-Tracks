#pragma once
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

// Deep-water, steady-wind JONSWAP approximation. This is a declared scenario,
// not a weather observation, shallow-water solution, or calibrated lake model.
namespace truthlake {
constexpr double Pi=3.14159265358979323846, G=9.80665;
constexpr int Count=32;
struct Mode { double kx=0,ky=0,omega=0,phase=0,amplitude=0,geometry=0; };
struct Spectrum { std::array<Mode,Count> modes{};double variance=0,displaced_bound=0,peak_omega=0,shore_power=1,alpha=0,gamma=3.3; };
inline uint32_t hash(uint32_t x) { x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x; }
inline double unit(uint32_t x) {return (hash(x)&0xffffff)/16777216.;}
inline double density(double w,double peak,double alpha,double gamma=3.3) {
    const double sigma=w<=peak?.07:.09;
    const double r=std::exp(-.5*std::pow((w-peak)/(sigma*peak),2));
    return alpha*G*G/std::pow(w,5)*std::exp(-1.25*std::pow(peak/w,4))*std::pow(gamma,r);
}
inline Spectrum spectrum(double wind,double fetch,double from_degrees,uint32_t seed=20261013) {
    Spectrum s;
    if(!std::isfinite(wind)||!std::isfinite(fetch)||!std::isfinite(from_degrees)||wind<0||wind>12||fetch<=0)return s;
    if(wind<.25)return s; // outside this gravity-wave approximation's useful range
    s.peak_omega=22*std::cbrt(G*G/(wind*fetch));
    s.alpha=.076*std::pow(wind*wind/(fetch*G),.22);
    // The 0.877 PM coefficient belongs to wind at 19.5 m, not U10.
    // Use SWAN's U10 fully-developed frequency and the PM limiting shape.
    const double developed=.13*2*Pi*G/wind;
    if(s.peak_omega<developed){s.peak_omega=developed;s.alpha=.0081;s.gamma=1;}
    // Resolve gravity wavelengths down to 5 cm; no capillary-tail claim.
    const double lo=.4*s.peak_omega,hi=std::sqrt(G*2*Pi/.05);
    if(lo>=hi)return s;
    const double angle=(270-from_degrees)*Pi/180.; // east/north travel direction
    for(int i=0;i<Count;++i) {
        const double a=lo*std::pow(hi/lo,double(i)/Count),b=lo*std::pow(hi/lo,double(i+1)/Count);
        double energy=0,moment=0;
        for(int j=0;j<16;++j){const double w=a+(b-a)*(j+.5)/16,e=density(w,s.peak_omega,s.alpha,s.gamma)*(b-a)/16;energy+=e;moment+=w*e;}
        const double w=energy>0?moment/energy:(a+b)*.5,k=w*w/G;
        // Invert the normalized cos^2 spreading CDF on +/- 90 degrees.
        const double q=unit(seed+uint32_t(i)*31);double l=-Pi/2,r=Pi/2;
        for(int n=0;n<40;++n){const double m=(l+r)*.5,cdf=(m+Pi/2+.5*std::sin(2*m))/Pi;if(cdf<q)l=m;else r=m;}
        auto& m=s.modes[i];const double theta=angle+(l+r)*.5;
        m.kx=k*std::cos(theta);m.ky=k*std::sin(theta);m.omega=w;m.phase=2*Pi*unit(seed+uint32_t(i)*79+901);
        m.amplitude=std::sqrt(2*energy);
        // Existing lake meshes have 2 m nominal spacing: displace wavelengths
        // >= 8 m only. Shorter bands affect normals/BRDF variance, not geometry.
        const double wavelength=2*Pi/k;
        m.geometry=std::clamp((wavelength-8)/4.,0.,1.);
        s.variance+=energy;s.displaced_bound+=m.amplitude*m.geometry;
    }
    // Absorbing shoreline band keeps source DEM surface-fill fragments covered
    // at half of the existing 4 m fade band; no shoaling/breaking is inferred.
    if(s.displaced_bound>.025)s.shore_power=std::max(1.,std::log(.025/s.displaced_bound)/std::log(.5));
    return s;
}
}
