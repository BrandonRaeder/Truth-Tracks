#include "../Source/TruthTracks/LakeWaves.h"
#include <cassert>
#include <iostream>
#include <limits>
int main() {
    using namespace truthlake;
    assert(spectrum(0,300,0).variance==0);
    assert(spectrum(-1,300,0).variance==0);
    assert(spectrum(13,300,0).variance==0);
    assert(spectrum(3,0,0).variance==0);
    assert(spectrum(std::numeric_limits<double>::quiet_NaN(),300,0).variance==0);
    double maximum=0;
    for(double wind:{.5,1.,3.,6.,12.})for(double fetch:{1.,25.,300.,1000.,5000.}) {
        auto s=spectrum(wind,fetch,0),rotated=spectrum(wind,fetch,90);
        double energy=0,bound=0;
        for(int i=0;i<Count;++i) {
            auto m=s.modes[i],r=rotated.modes[i];
            assert(std::isfinite(m.amplitude)&&m.amplitude>=0&&m.geometry>=0&&m.geometry<=1);
            assert(std::abs(m.omega*m.omega/G-std::hypot(m.kx,m.ky))<1e-9);
            assert(m.ky<=1e-10); // Wind from north travels south.
            assert(std::abs(m.kx+r.ky)<1e-9&&std::abs(m.ky-r.kx)<1e-9);
            assert(m.amplitude==r.amplitude&&m.phase==r.phase);
            energy+=m.amplitude*m.amplitude*.5;bound+=m.amplitude*m.geometry;
        }
        assert(std::abs(energy-s.variance)<1e-12&&std::abs(bound-s.displaced_bound)<1e-12);
        assert(bound*std::pow(.5,s.shore_power)<=.025+1e-12);
        assert(bound<3); // Authored material's conservative WPO bound, tested domain.
        const double lo=.4*s.peak_omega,hi=std::sqrt(G*2*Pi/.05);
        if(lo<hi) {
            double reference=0;
            for(int j=0;j<200000;++j)reference+=density(lo+(hi-lo)*(j+.5)/200000,s.peak_omega,s.alpha,s.gamma)*(hi-lo)/200000;
            const double error=std::abs(reference-energy)/std::max(reference,1e-20);maximum=std::max(maximum,error);assert(error<.001);
        }
    }
    assert(spectrum(6,300,0).variance>spectrum(3,300,0).variance);
    assert(spectrum(3,1000,0).variance>spectrum(3,300,0).variance);
    const auto developed=spectrum(.5,5000,0);assert(developed.gamma==1&&developed.alpha==.0081);
    assert(std::abs(developed.peak_omega-.13*2*Pi*G/.5)<1e-12);
    std::cout<<"LAKE_WAVES_PASS cases=25 maximum_energy_relative_error="<<maximum<<"\n";
}
