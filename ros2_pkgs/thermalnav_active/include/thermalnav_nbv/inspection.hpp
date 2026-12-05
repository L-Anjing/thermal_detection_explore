#pragma once
#include "thermalnav_nbv/core.hpp"
#include <string>
namespace thermalnav {
struct Eye{V3 offset;M3 rotation,tilt,K;int width,height;std::vector<double> distortion;};
struct InspectionTarget{std::string id;V3 position;M3 covariance;double stamp,confidence,count;std::vector<V3> previous;};
struct InspectionConfig{double max_age=60,min_range=.8,max_range=8,reliable_sigma=.8,required_views=3,preferred_range=3,baseline=.12;bool monocular=true,stereo=false;};
struct InspectionTerm{std::string id;double weight,quality,novelty,sigma,remaining,gain;};
std::vector<InspectionTerm> inspect(const Snapshot&,const std::array<double,4>&,const std::vector<Eye>&,const std::vector<InspectionTarget>&,double,const InspectionConfig&);
}
