#include "CelestialLight.h"
#include <algorithm>
#include <cmath>

// Unmodified MIT-licensed source, pinned with hashes in provenance.json.
// Isolated from Unreal's PCH/unity macros and exported through a small wrapper.
#include "../../ThirdParty/AstronomyEngine/astronomy.c"

bool truthsky::Calculate(int year,int month,int day,int hour,int minute,
    double second,double latitude,double longitude,double height_m,State& output) {
    if(year<1900 || year>2100 || month<1 || month>12 || day<1 || day>31 ||
       hour<0 || hour>23 || minute<0 || minute>59 || !std::isfinite(second) || second<0 || second>=60 ||
       !std::isfinite(latitude) || std::abs(latitude)>90 || !std::isfinite(longitude) || std::abs(longitude)>180 ||
       !std::isfinite(height_m) || height_m < -1000 || height_m>100000) return false;
    const bool leap=(year%4==0 && (year%100!=0 || year%400==0));
    const int days[]={31,leap?29:28,31,30,31,30,31,31,30,31,30,31};
    if(day>days[month-1]) return false;
    auto time=Astronomy_MakeTime(year,month,day,hour,minute,second);
    const auto observer=Astronomy_MakeObserver(latitude,longitude,height_m);
    State state;
    const auto sky_rotation=Astronomy_Rotation_EQJ_HOR(&time,observer);
    if(sky_rotation.status!=ASTRO_SUCCESS)return false;
    for(int i=0;i<3;++i) {
        astro_vector_t axis={ASTRO_SUCCESS,i==0?1.:0.,i==1?1.:0.,i==2?1.:0.,time};
        const auto hor=Astronomy_RotateVector(sky_rotation,axis);
        if(hor.status!=ASTRO_SUCCESS)return false;
        state.equatorial_axes_esu[i][0]=-hor.y;state.equatorial_axes_esu[i][1]=-hor.x;state.equatorial_axes_esu[i][2]=hor.z;
    }
    auto body=[&](astro_body_t id,double radius_km,Body& result) {
        auto equ=Astronomy_Equator(id,&time,observer,EQUATOR_OF_DATE,ABERRATION);
        if(equ.status!=ASTRO_SUCCESS || !std::isfinite(equ.dist) || equ.dist<=0) return false;
        auto horizon=Astronomy_Horizon(&time,observer,equ.ra,equ.dec,REFRACTION_NORMAL);
        result.altitude_deg=horizon.altitude;result.azimuth_deg=horizon.azimuth;
        result.angular_diameter_deg=2*std::asin(radius_km/(equ.dist*149597870.7))*180/3.14159265358979323846;
        return std::isfinite(result.altitude_deg) && std::isfinite(result.azimuth_deg);
    };
    if(!body(BODY_SUN,695700,state.sun) || !body(BODY_MOON,1737.4,state.moon)) return false;
    const auto illumination=Astronomy_Illumination(BODY_MOON,time);
    if(illumination.status!=ASTRO_SUCCESS || !std::isfinite(illumination.mag)) return false;
    state.moon_illuminated_fraction=illumination.phase_fraction;
    state.moon_visual_magnitude=illumination.mag;
    // Epic's 0.26 lux full-moon reference scaled by apparent visual magnitude
    // (includes phase and distance). This is a broadband rendering prior, not
    // a measured/spectral lunar radiometry model. Atmosphere handles extinction.
    const double full_moon_reference_magnitude=-12.74;
    const double half_disk=state.moon.angular_diameter_deg*.5;
    const double horizon=std::clamp((state.moon.altitude_deg+half_disk)/(2*half_disk),0.,1.);
    const double visible=horizon*horizon*(3-2*horizon);
    state.moon_directional_lux=.26*std::pow(10.,-.4*(illumination.mag-full_moon_reference_magnitude))*visible;
    output=state;
    return true;
}
