#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace truthtide {
// UTC seconds remain double: float32 loses six-minute sample precision here.
using Curve = std::vector<std::pair<double,double>>;
inline bool valid(const Curve& samples) {
    if(samples.size()<2 || samples.size()>2000)return false;
    for(size_t i=0;i<samples.size();++i) {
        const auto [t,h]=samples[i];
        if(!std::isfinite(t)||!std::isfinite(h)||std::abs(h)>20 ||
           t<-2208988800. || t>4133980800. || (i && t-samples[i-1].first!=360.))return false;
    }
    return true;
}
inline bool at(const Curve& samples,double utc,double& height) {
    if(samples.empty() || !std::isfinite(utc) || utc<samples.front().first || utc>samples.back().first)return false;
    auto upper=std::lower_bound(samples.begin(),samples.end(),utc,[](const auto& p,double t){return p.first<t;});
    if(upper==samples.begin() || upper->first==utc){height=upper->second;return true;}
    const auto lower=upper-1;const double a=(utc-lower->first)/(upper->first-lower->first);
    height=lower->second+(upper->second-lower->second)*a;return true;
}
}
