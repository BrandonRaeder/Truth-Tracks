#pragma once
// Original MIT ground-reference visual support. This is a sampled road plane,
// not tyre contact, suspension dynamics or a swept-body clearance guarantee.
#include "VehicleContact.h"

namespace truthground {
struct Dimensions { double length=4.4,width=1.8,height=1.5,wheelbase=0; };
struct Support {
    truthtraffic::Vec position;
    truthcontact::Frame rotation;
    bool valid=false;
    double sampleResidualM=0;
};
inline Support support(const truthcontact::RoadSurface& road,truthtraffic::Vec position,
                       truthtraffic::Vec tangent,const Dimensions& dimensions) {
    using truthtraffic::Vec;
    Support result;result.position=position;
    const Vec forward=Vec{tangent.x,tangent.y,0}.unit(),left{-forward.y,forward.x,0};
    // Where wheel anchors are unavailable, use an explicitly approximate inset
    // footprint. The calibrated coupe's existing four-wheel solver is separate.
    const double x=dimensions.wheelbase>0?dimensions.wheelbase*.5:dimensions.length*.32;
    const double y=dimensions.width*.35;
    if(!std::isfinite(x)||!std::isfinite(y)||x<.1||y<.08)return result;
    const double offsets[4][2]={{x,y},{x,-y},{-x,-y},{-x,y}};
    double heights[4];
    for(int i=0;i<4;++i) {
        const Vec query=position+forward*offsets[i][0]+left*offsets[i][1];
        const auto sample=road.at(query.x,query.y,position.z);
        if(!sample.valid) {result.rotation=truthcontact::frame(forward,tangent.z/std::max(.01,std::hypot(tangent.x,tangent.y)),0);return result;}
        heights[i]=sample.height;
    }
    const double along=(heights[0]+heights[1]-heights[2]-heights[3])/(4*x);
    const double across=(heights[0]+heights[3]-heights[1]-heights[2])/(4*y);
    result.rotation=truthcontact::frame(forward,along,across);
    // Re-query the tilted footprint and place its local ground-reference plane
    // above all sampled points, rather than averaging a point below the road.
    double originZ=-1e30,minZ=1e30;
    for(int i=0;i<4;++i) {
        const Vec offset=result.rotation.rotate({offsets[i][0],offsets[i][1],0});
        const auto sample=road.at(position.x+offset.x,position.y+offset.y,position.z);
        if(!sample.valid)return result;
        const double z=sample.height-offset.z;
        originZ=std::max(originZ,z);minZ=std::min(minZ,z);
    }
    result.position.z=originZ+.005;
    result.sampleResidualM=originZ-minZ;
    result.valid=std::isfinite(originZ)&&result.sampleResidualM<.20;
    return result;
}
}
