#pragma once
#ifndef TRUTHASTRONOMY_STANDALONE
#include "HAL/Platform.h"
#endif

namespace truthsky {
struct Body {
    double altitude_deg=0, azimuth_deg=0, angular_diameter_deg=0;
};
struct State {
    Body sun, moon;
    double moon_illuminated_fraction=0, moon_visual_magnitude=0;
    double moon_directional_lux=0;
    // Equatorial J2000 unit axes expressed in local east/south/up. Transpose
    // converts a view ray back to the celestial map; includes date precession.
    double equatorial_axes_esu[3][3]={{1,0,0},{0,1,0},{0,0,1}};
};
// UTC civil time; observer height in metres (the current scene's approximate
// source elevation). Angles use north-clockwise azimuth and apparent altitude.
// Call on one thread: upstream Astronomy Engine maintains internal caches.
TRUTHASTRONOMY_API bool Calculate(int year,int month,int day,int hour,int minute,
    double second,double latitude,double longitude,double height_m,State& output);
}
