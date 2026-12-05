#include "thermalnav_nbv/inspection.hpp"
#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <algorithm>
namespace thermalnav {
std::vector<InspectionTerm> inspect(const Snapshot& s,const std::array<double,4>& pose,const std::vector<Eye>& eyes,const std::vector<InspectionTarget>& targets,double now,const InspectionConfig& cfg){
 double c=std::cos(pose[2]),sn=std::sin(pose[2]);M3 C;C<<c,-sn,0,sn,c,0,0,0,1;V3 body(pose[0],pose[1],pose[3]);V3 origin=body+C*eyes.front().tilt*eyes.front().offset;std::vector<InspectionTerm> out;if(!s.inside(s.cell(origin.head<2>())))return out;
 for(const auto& target:targets){double age=now-target.stamp;if(age<0||age>cfg.max_age)continue;double distance=(target.position-origin).norm();if(!(cfg.min_range<distance&&distance<cfg.max_range))continue;bool visible=true;
 for(const auto& eye:eyes){M3 eyeC=C*eye.tilt;V3 eo=body+eyeC*eye.offset,optical=(eyeC*eye.rotation).transpose()*(target.position-eo);if(optical[2]<=.1){visible=false;break;}
 cv::Matx33d K;for(int r=0;r<3;r++)for(int k=0;k<3;k++)K(r,k)=eye.K(r,k);std::vector<cv::Point3d> points{{optical[0],optical[1],optical[2]}};std::vector<cv::Point2d> uv;cv::projectPoints(points,cv::Vec3d(0,0,0),cv::Vec3d(0,0,0),K,eye.distortion,uv);double u=uv[0].x,v=uv[0].y;
 if(!(3<u&&u<eye.width-3&&3<v&&v<eye.height-3)){visible=false;break;}
 Cell a=s.cell(eo.head<2>()),end=s.cell(target.position.head<2>());if(!s.inside(a)||!s.inside(end)){visible=false;break;}int dx=std::abs(end[0]-a[0]),dy=std::abs(end[1]-a[1]),sx=a[0]<end[0]?1:-1,sy=a[1]<end[1]?1:-1,err=dx-dy;
 while(a!=end){if(s.occupancy[a[1]*s.size+a[0]]!=0){visible=false;break;}int twice=2*err;if(twice> -dy){err-=dy;a[0]+=sx;}if(twice<dx){err+=dx;a[1]+=sy;}}if(!visible)break;
 }
 if(!visible)continue;V3 direction=(origin-target.position)/distance;double novelty=1.;if(!target.previous.empty()){double angle=3.141592653589793;for(auto previous:target.previous){previous/=std::max(1e-9,previous.norm());angle=std::min(angle,std::acos(std::clamp(direction.dot(previous),-1.,1.)));}novelty=std::min(1.,angle/.6);}
 Eigen::SelfAdjointEigenSolver<M3> solver(target.covariance,Eigen::EigenvaluesOnly);double sigma=std::sqrt(std::max(0.,solver.eigenvalues().maxCoeff())),uncertainty=.35+.65*std::min(1.,sigma/cfg.reliable_sigma),remaining=std::max(0.,1-target.count/cfg.required_views),freshness=std::exp(-age/cfg.max_age),weight=std::clamp(target.confidence,0.,1.)*uncertainty*remaining*freshness;
 double quality=std::exp(-.5*std::pow((distance-cfg.preferred_range)/2.5,2));quality*=cfg.monocular?std::min(1.,4./distance):std::min(1.,cfg.baseline*eyes.front().K(0,0)/std::max(1.,distance*4.));double gain=weight*quality*novelty;out.push_back({target.id,weight,quality,novelty,sigma,remaining,gain});
 }return out;
}
}
