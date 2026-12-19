#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace truthfacade {
struct Opening {double x0,x1,z0,z1;};
struct Panel {double x0,x1,z0,za,zb;};
inline std::vector<Panel> panels(double length,double ha,double hb,const std::vector<Opening>& openings) {
    std::vector<double> xs{0,length};for(const auto& o:openings){xs.push_back(o.x0);xs.push_back(o.x1);}
    std::sort(xs.begin(),xs.end());xs.erase(std::unique(xs.begin(),xs.end()),xs.end());std::vector<Panel> out;
    for(size_t i=1;i<xs.size();++i) {
        const double x0=xs[i-1],x1=xs[i],mid=(x0+x1)*.5;
        if(x1-x0<1e-8)continue;
        std::vector<Opening> holes;for(const auto& o:openings)if(mid>o.x0 && mid<o.x1)holes.push_back(o);
        std::sort(holes.begin(),holes.end(),[](const auto& a,const auto& b){return a.z0<b.z0;});double bottom=0;
        for(const auto& o:holes){if(o.z0>bottom)out.push_back({x0,x1,bottom,o.z0,o.z0});bottom=std::max(bottom,o.z1);}
        const double a=ha+(hb-ha)*x0/length,b=ha+(hb-ha)*x1/length;
        if(std::min(a,b)>bottom)out.push_back({x0,x1,bottom,a,b});
    }
    return out;
}
}
