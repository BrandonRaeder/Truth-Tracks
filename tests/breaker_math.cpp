// Original TruthTracks breaker appearance invariants, MIT. No GPU proof.
#include "../Source/TruthTracks/TruthBreakerMath.h"
#include "../Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"
#include <cassert>
#include <iostream>
int main(){using namespace truthbreaker;
    assert(bucket(.249999)==0&&bucket(.25)==1&&bucket(-.00001)==-1);
    for(int64_t x:{-100,-1,0,9})for(int64_t t:{-8,0,5}){auto k=key(x,23,t,42);assert(k==key(x,23,t,42));assert(k!=key(x,23,t,43));assert(site(x,k)>=x*CellM&&site(x,k)<(x+1)*CellM);}
    assert(crest_weight(2,1,1,1,1,.3)>0);assert(crest_weight(-2,1,-3,-3,1,.3)==0);assert(crest_weight(2,1,3,3,1,.3)==0);assert(crest_weight(0,0,0,0,1,.3)==0);
    assert(std::abs(snap_offset(1,2,1,1,1)-.5)<1e-12);assert(envelope(-.1)==0&&envelope(2)==0&&envelope(.1)>0);
    const auto f=flight(.5,30,5);assert(std::abs(f.drift-2.7)<1e-12&&std::abs(f.up-(2.5-Gravity*.125))<1e-12);
    truthocean::Parameters p;p.grid=64;p.wind_u10_mps=35;p.fetch_m=1e6;const auto spectrum=truthocean::generate(p);int born=0;
    const auto frame=truthocean::surface_frame(spectrum,1.25),repeat=truthocean::surface_frame(spectrum,1.25);const double rms=std::sqrt(spectrum.realized_variance),slope=std::sqrt(spectrum.expected_slope_variance);
    for(int x=-14;x<=14;++x)for(int y=-14;y<=14;++y){auto k=key(x,y,5,42);double e=site(x,k^1),n=site(y,k^2);auto a=truthocean::sample_surface(frame,e,n),b=truthocean::sample_surface(frame,e-2,n),c=truthocean::sample_surface(frame,e+2,n);const double d=snap_offset(a[1],a[0],b[0],c[0],2);e+=d;a=truthocean::sample_surface(frame,e,n);b=truthocean::sample_surface(frame,e-2,n);c=truthocean::sample_surface(frame,e+2,n);const double w=crest_weight(a[0],rms,b[0],c[0],2,slope);assert(a==truthocean::sample_surface(repeat,e,n));if(w>.04){assert(a[0]>=.2*rms&&2*a[0]>b[0]+c[0]);++born;}}
    assert(born>10&&born<841);std::cout<<"TRUTHTRACKS_BREAKER_MATH_BIRTH_FIELD_REPLAY_PASSED births="<<born<<" hs="<<4*rms<<"\n";
}
