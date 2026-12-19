#pragma once
// Original TruthTracks implementation, MIT. SI units, east/north/up coordinates.
// Linear deep-water JONSWAP scenario; no claim of measured weather, breaking,
// shallow-water transformation, currents or a calibrated ship response.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace truthocean {
constexpr double Pi=3.14159265358979323846, Gravity=9.80665;
constexpr int CascadeCount=4;
using Complex=std::complex<double>;
struct Parameters {
    int grid=128;
    double wind_u10_mps=5,fetch_m=20000,wind_from_deg=270;
    uint32_t seed=42;
    std::array<double,CascadeCount> lengths_m{47.3,211.7,947.9,4273.1};
};
struct Mode { Complex h0{0,0};double kx=0,ky=0,omega=0,expected_energy=0; };
struct Spectrum {
    Parameters parameters;
    std::array<std::vector<Mode>,CascadeCount> modes;
    double peak_omega=0,alpha=0,gamma=3.3,expected_variance=0,realized_variance=0,expected_slope_variance=0;
};
inline void validate(const Parameters& p) {
    if(p.grid<64||p.grid>512||(p.grid&(p.grid-1))||!std::isfinite(p.wind_u10_mps)||p.wind_u10_mps<0||p.wind_u10_mps>35||
       !std::isfinite(p.fetch_m)||p.fetch_m<100||p.fetch_m>1e6||!std::isfinite(p.wind_from_deg)||p.wind_from_deg<0||p.wind_from_deg>=360)
        throw std::invalid_argument("Invalid spectral ocean parameters");
    for(int i=0;i<CascadeCount;++i)if(!std::isfinite(p.lengths_m[i])||p.lengths_m[i]<=0||(i&&p.lengths_m[i]<=p.lengths_m[i-1]))
        throw std::invalid_argument("Ocean cascade lengths must be finite, positive and increasing");
}
inline uint32_t hash(uint32_t value) {value^=value>>16;value*=0x7feb352du;value^=value>>15;value*=0x846ca68bu;value^=value>>16;return value;}
inline double uniform(uint32_t value) {return (double(hash(value))+.5)/4294967296.;}
inline Complex gaussian(uint32_t value) {
    const double radius=std::sqrt(-2*std::log(uniform(value))),angle=2*Pi*uniform(value^0x9e3779b9u);
    return radius*Complex(std::cos(angle),std::sin(angle));
}
inline double frequency_density(double omega,const Spectrum& s) {
    if(omega<=0||s.peak_omega<=0)return 0;
    const double sigma=omega<=s.peak_omega?.07:.09;
    const double peak_shape=std::exp(-.5*std::pow((omega-s.peak_omega)/(sigma*s.peak_omega),2));
    return s.alpha*Gravity*Gravity/std::pow(omega,5)*std::exp(-1.25*std::pow(s.peak_omega/omega,4))*std::pow(s.gamma,peak_shape);
}
inline double smooth(double a,double b,double x) {const double t=std::clamp((x-a)/(b-a),0.,1.);return t*t*(3-2*t);}
inline double cascade_window(double k,int cascade,const Parameters& p) {
    const double lo=2*Pi*2/p.lengths_m[cascade],hi=2*Pi*(p.grid/4.)/p.lengths_m[cascade];
    if(k<=lo||k>=hi)return 0;
    const double x=std::log(k),a=std::log(lo),b=std::log(hi),width=.15*(b-a);
    return smooth(a,a+width,x)*(1-smooth(b-width,b,x));
}
inline double cascade_weight(double k,int cascade,const Parameters& p) {
    double total=0;for(int c=0;c<CascadeCount;++c)total+=cascade_window(k,c,p);
    return total>0?cascade_window(k,cascade,p)/total:0;
}
inline int signed_index(int index,int grid) {return index<grid/2?index:index-grid;}
inline Spectrum generate(const Parameters& p) {
    validate(p);Spectrum s;s.parameters=p;
    for(auto& modes:s.modes)modes.resize(size_t(p.grid)*p.grid);
    if(p.wind_u10_mps<.25)return s;
    s.peak_omega=22*std::cbrt(Gravity*Gravity/(p.wind_u10_mps*p.fetch_m));
    s.alpha=.076*std::pow(p.wind_u10_mps*p.wind_u10_mps/(p.fetch_m*Gravity),.22);
    const double fully_developed=.13*2*Pi*Gravity/p.wind_u10_mps;
    if(s.peak_omega<fully_developed){s.peak_omega=fully_developed;s.alpha=.0081;s.gamma=1;}
    const double direction=(270-p.wind_from_deg)*Pi/180.;
    for(int cascade=0;cascade<CascadeCount;++cascade) {
        const double dk=2*Pi/p.lengths_m[cascade];
        for(int y=0;y<p.grid;++y)for(int x=0;x<p.grid;++x) {
            auto& mode=s.modes[cascade][size_t(y)*p.grid+x];
            mode.kx=signed_index(x,p.grid)*dk;mode.ky=signed_index(y,p.grid)*dk;
            const double k=std::hypot(mode.kx,mode.ky);
            mode.omega=std::sqrt(Gravity*k);
            // DC and Nyquist lines are omitted. A real derivative at an aliased
            // Nyquist mode is ambiguous; zeroing them preserves Hermitian slopes.
            if(k==0||x==p.grid/2||y==p.grid/2)continue;
            const double cosine=(mode.kx*std::cos(direction)+mode.ky*std::sin(direction))/k;
            const double spreading=cosine>0?2/Pi*cosine*cosine:0;
            const double jacobian=Gravity/(2*mode.omega*k);
            mode.expected_energy=frequency_density(mode.omega,s)*spreading*jacobian*dk*dk*cascade_weight(k,cascade,p);
            // Energy is partitioned, not amplitude: sqrt(weight) is essential.
            // H(k,t)=h0(k)e^-iwt + conj(h0(-k))e^+iwt. With complex unit-normal
            // noise E|h0|^2=energy/2, hence field variance sums to expected energy.
            const uint32_t key=p.seed^hash(uint32_t(cascade)*0xa511e9b3u+uint32_t(y*p.grid+x));
            mode.h0=gaussian(key)*std::sqrt(mode.expected_energy/4);
            s.expected_variance+=mode.expected_energy;s.realized_variance+=2*std::norm(mode.h0);
            s.expected_slope_variance+=mode.expected_energy*k*k;
        }
    }
    return s;
}
inline std::vector<Complex> at_time(const Spectrum& s,int cascade,double time,int derivative=0) {
    if(cascade<0||cascade>=CascadeCount||!std::isfinite(time)||std::abs(time)>86400||derivative<0||derivative>2)
        throw std::invalid_argument("Invalid ocean sample");
    const int n=s.parameters.grid;std::vector<Complex> result(size_t(n)*n);
    for(int y=0;y<n;++y)for(int x=0;x<n;++x) {
        const size_t index=size_t(y)*n+x,opposite=size_t((n-y)%n)*n+(n-x)%n;
        const auto& mode=s.modes[cascade][index];const Complex rotation=std::polar(1.,-mode.omega*time);
        result[index]=mode.h0*rotation+std::conj(s.modes[cascade][opposite].h0)*std::conj(rotation);
        if(derivative)result[index]*=Complex(0,derivative==1?mode.kx:mode.ky);
    }
    return result;
}
// Independent CPU inverse FFT: iterative bit-reversal Cooley-Tukey. No 1/N
// normalization: spectral coefficients are physical metres per Fourier mode.
// GPU scheduling is verified separately against NumPy and direct Fourier sums.
inline void inverse_fft(std::vector<Complex>& values) {
    const size_t n=values.size();if(!n||(n&(n-1)))throw std::invalid_argument("FFT requires a power of two");
    for(size_t i=1,j=0;i<n;++i){size_t bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)std::swap(values[i],values[j]);}
    for(size_t length=2;length<=n;length<<=1) {
        const Complex step=std::polar(1.,2*Pi/double(length));
        for(size_t start=0;start<n;start+=length){Complex phase(1,0);for(size_t j=0;j<length/2;++j){
            const Complex a=values[start+j],b=values[start+j+length/2]*phase;
            values[start+j]=a+b;values[start+j+length/2]=a-b;phase*=step;}}
    }
}
inline std::vector<Complex> field(const Spectrum& s,int cascade,double time,int derivative=0) {
    auto values=at_time(s,cascade,time,derivative);const int n=s.parameters.grid;std::vector<Complex> line(n);
    for(int y=0;y<n;++y){for(int x=0;x<n;++x)line[x]=values[size_t(y)*n+x];inverse_fft(line);for(int x=0;x<n;++x)values[size_t(y)*n+x]=line[x];}
    for(int x=0;x<n;++x){for(int y=0;y<n;++y)line[y]=values[size_t(y)*n+x];inverse_fft(line);for(int y=0;y<n;++y)values[size_t(y)*n+x]=line[y];}
    return values;
}
// A bounded CPU frame for offline buoyancy/trajectory queries. Grid node i
// represents i*L/N, matching TruthOceanGridUV's half-texel texture correction.
// Bilinear interpolation matches the visual base field, not an exact continuous
// Fourier evaluation between nodes. Analytic slopes are interpolated separately.
using SurfaceSample=std::array<double,3>; // height metres, dH/dEast, dH/dNorth
struct SurfaceFrame {
    Parameters parameters;
    double time=0;
    std::array<std::array<std::vector<double>,3>,CascadeCount> fields;
};
inline SurfaceFrame surface_frame(const Spectrum& s,double time) {
    SurfaceFrame frame;frame.parameters=s.parameters;frame.time=time;
    for(int c=0;c<CascadeCount;++c)for(int d=0;d<3;++d) {
        const auto values=field(s,c,time,d);auto& target=frame.fields[c][d];target.reserve(values.size());
        for(const auto& value:values)target.push_back(value.real());
    }
    return frame;
}
inline SurfaceSample sample_surface(const SurfaceFrame& frame,double east,double north) {
    if(!std::isfinite(east)||!std::isfinite(north)||std::max(std::abs(east),std::abs(north))>50000)
        throw std::invalid_argument("Ocean query outside bounded local ENU domain");
    const int n=frame.parameters.grid;SurfaceSample result{0,0,0};
    for(int c=0;c<CascadeCount;++c) {
        const double period=frame.parameters.lengths_m[c];
        auto coordinate=[&](double value){const double wrapped=std::fmod(value/period*n,double(n));const double positive=wrapped<0?wrapped+n:wrapped;return positive>=n?0.:positive;};
        const double x=coordinate(east),y=coordinate(north);const int ix=int(std::floor(x)),iy=int(std::floor(y));const double fx=x-ix,fy=y-iy;
        const size_t a=size_t(iy)*n+ix,b=size_t(iy)*n+(ix+1)%n,cc=size_t((iy+1)%n)*n+ix,d=size_t((iy+1)%n)*n+(ix+1)%n;
        for(int channel=0;channel<3;++channel){const auto& values=frame.fields[c][channel];if(values.size()!=size_t(n)*n)throw std::invalid_argument("Incomplete ocean frame");
            result[channel]+=(1-fy)*((1-fx)*values[a]+fx*values[b])+fy*((1-fx)*values[cc]+fx*values[d]);}
    }
    return result;
}
}
