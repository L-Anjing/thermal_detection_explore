#include "thermalnav_nbv/core.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace thermalnav {
static bool segment_safe(V2 a,V2 b,const std::vector<uint8_t>& safe,int n){
 V2 p=a+V2::Constant(.5),q=b+V2::Constant(.5),delta=q-p;Cell cell{int(std::floor(p[0])),int(std::floor(p[1]))},end{int(std::floor(q[0])),int(std::floor(q[1]))},step;V2 stride,cross;double inf=std::numeric_limits<double>::infinity();
 for(int axis=0;axis<2;axis++){step[axis]=(delta[axis]>0)-(delta[axis]<0);stride[axis]=step[axis]?1./std::abs(delta[axis]):inf;cross[axis]=step[axis]?((step[axis]>0?cell[axis]+1-p[axis]:p[axis]-cell[axis])/std::abs(delta[axis])):inf;}
 auto free=[&](Cell c){return c[0]>=0&&c[1]>=0&&c[0]<n&&c[1]<n&&safe[c[1]*n+c[0]];};
 auto check=[&](Cell c){if(!free(c))return false;for(int axis=0;axis<2;axis++)if(!step[axis]&&std::abs(p[axis]-std::round(p[axis]))<1e-10){auto other=c;other[axis]--;if(!free(other))return false;}return true;};
 if(!check(cell))return false;int limit=std::abs(end[0]-cell[0])+std::abs(end[1]-cell[1])+4;
 for(int i=0;i<limit&&cell!=end;i++){
  if(std::abs(cross[0]-cross[1])<1e-10){if(!check({cell[0]+step[0],cell[1]})||!check({cell[0],cell[1]+step[1]}))return false;for(int axis=0;axis<2;axis++){cell[axis]+=step[axis];cross[axis]+=stride[axis];}}
  else{int axis=cross[0]<=cross[1]?0:1;cell[axis]+=step[axis];cross[axis]+=stride[axis];}if(!check(cell))return false;
 }
 return line_safe({int(std::floor(a[0]+.5)),int(std::floor(a[1]+.5))},{int(std::floor(b[0]+.5)),int(std::floor(b[1]+.5))},safe,n);
}
static bool safe_route(const std::vector<V2>& p,const std::vector<uint8_t>& safe,int n){if(p.empty()||!segment_safe(p[0],p[0],safe,n))return false;for(size_t i=1;i<p.size();i++)if(!segment_safe(p[i-1],p[i],safe,n))return false;return true;}
std::vector<std::array<double,2>> smooth_path(const std::vector<std::array<double,2>>& path,const std::vector<uint8_t>& safe,int n,double resolution,double sample_spacing,double trim,double minimum){
 if(path.size()<3)return path;double spacing=std::min(resolution*.25,sample_spacing)/resolution;if(spacing<=0)throw std::invalid_argument("positive smoothing spacing required");std::vector<V2> points;for(auto p:path)points.emplace_back(p[0],p[1]);std::vector<V2> out{points.front()};
 for(size_t i=1;i<points.size()-1;i++){
  V2 a=points[i-1],b=points[i],c=points[i+1],incoming=b-a,outgoing=c-b;double before=incoming.norm(),after=outgoing.norm();if(std::min(before,after)<1e-8)continue;V2 u=incoming/before,v=outgoing/after;double angle=std::acos(std::clamp(u.dot(v),-1.,1.));if(angle<.03||angle>2.8){out.push_back(b);continue;}
  double distance=std::min({trim/resolution,.45*before,.45*after});std::vector<V2> accepted;
  while(distance*resolution>=minimum){V2 left=b-distance*u,right=b+distance*v;int count=std::max(4,int(std::ceil(2*distance/spacing)));std::vector<V2> curve,trial{out.back()};for(int j=0;j<=count;j++){double t=j==count?1.:j*(1./count);curve.push_back((1-t)*(1-t)*left+2*(1-t)*t*b+t*t*right);}trial.insert(trial.end(),curve.begin(),curve.end());if(safe_route(trial,safe,n)){accepted=std::move(curve);break;}distance*=.7;}
  if(accepted.empty())out.push_back(b);else out.insert(out.end(),accepted.begin(),accepted.end());
 }
 out.push_back(points.back());if(!safe_route(out,safe,n))return path;std::vector<std::array<double,2>> result;for(auto p:out)result.push_back({p[0],p[1]});return result;
}
}
