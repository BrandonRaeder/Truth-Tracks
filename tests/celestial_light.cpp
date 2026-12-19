#include "CelestialLight.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <initializer_list>
int main(int argc,char** argv) {
    truthsky::State state;
    if(argc==10) {
        if(!truthsky::Calculate(std::atoi(argv[1]),std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]),std::atoi(argv[5]),std::atof(argv[6]),std::atof(argv[7]),std::atof(argv[8]),std::atof(argv[9]),state)) return 2;
        std::printf("{\"sun_altitude_deg\":%.9f,\"sun_azimuth_deg\":%.9f,\"moon_altitude_deg\":%.9f,\"moon_azimuth_deg\":%.9f,\"moon_fraction\":%.9f,\"moon_lux\":%.9f}\n",state.sun.altitude_deg,state.sun.azimuth_deg,state.moon.altitude_deg,state.moon.azimuth_deg,state.moon_illuminated_fraction,state.moon_directional_lux);
        return 0;
    }
    assert(truthsky::Calculate(2024,4,8,18,17,0,25.29,-104.14,0,state));
    assert(state.moon_illuminated_fraction<.0001); // Mexican total solar eclipse.
    assert(std::abs(state.sun.altitude_deg-state.moon.altitude_deg)<.6);
    assert(std::abs(state.sun.azimuth_deg-state.moon.azimuth_deg)<.6);
    assert(state.moon_directional_lux<.003);
    assert(truthsky::Calculate(2024,1,25,7,0,0,39.7486,-104.995,1600,state));
    assert(state.sun.altitude_deg< -50 && state.moon.altitude_deg>60);
    assert(state.moon_illuminated_fraction>.99 && state.moon_directional_lux>.1 && state.moon_directional_lux<.4);
    assert(truthsky::Calculate(2024,1,25,19,0,0,39.7486,-104.995,1600,state));
    assert(state.sun.altitude_deg>25 && state.moon.altitude_deg<0 && state.moon_directional_lux==0);
    // Polar night/day must remain finite and respect geography.
    assert(truthsky::Calculate(2026,12,21,12,0,0,89,0,0,state) && state.sun.altitude_deg<0);
    assert(truthsky::Calculate(2026,6,21,12,0,0,89,0,0,state) && state.sun.altitude_deg>0);
    // Celestial map transform preserves angles and places the north celestial
    // pole at the observer latitude (allowing J2000 precession since 2000).
    for(double latitude:{-70.,-30.,0.,40.,80.}) {
        assert(truthsky::Calculate(2026,6,21,12,0,0,latitude,15,0,state));
        for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
            double dot=0;for(int k=0;k<3;++k)dot+=state.equatorial_axes_esu[i][k]*state.equatorial_axes_esu[j][k];
            assert(std::abs(dot-(i==j?1:0))<1e-12);
        }
        assert(std::abs(std::asin(state.equatorial_axes_esu[2][2])*180/3.141592653589793-latitude)<.3);
    }
    assert(!truthsky::Calculate(2026,2,29,12,0,0,39,0,0,state));
    assert(!truthsky::Calculate(2026,2,28,12,0,0,std::numeric_limits<double>::quiet_NaN(),0,0,state));
    assert(!truthsky::Calculate(2026,2,28,12,0,0,91,0,0,state));
    std::puts("Celestial lighting geometry, lunar phase, horizon and input tests passed");
}
