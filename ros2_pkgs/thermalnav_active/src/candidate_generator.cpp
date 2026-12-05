#include "thermalnav_nbv/candidate_generator.hpp"
#include <opencv2/imgproc.hpp>
#include <map>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <limits>
namespace thermalnav {
CandidateResult generate_positions(const Snapshot& s,Cell start,const std::vector<uint8_t>& reachable,const std::vector<uint8_t>& safe,const std::vector<uint8_t>& covered,const std::vector<std::vector<Cell>>& clusters,const CandidateOptions& cfg){
 CandidateResult result;std::vector<Position> positions;auto distance=[](Cell a,Cell b){return std::hypot(a[0]-b[0],a[1]-b[1]);};auto separate=[&](Cell c,const std::vector<Position>& previous){return std::all_of(previous.begin(),previous.end(),[&](auto old){return distance(c,old.cell)*s.resolution>=cfg.separation;});};int radius=std::ceil(cfg.approach/s.resolution);cv::Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*radius+1,2*radius+1});
 for(size_t i=0;i<clusters.size();i++){
  cv::Mat mask=cv::Mat::zeros(s.size,s.size,CV_8U),dilated;V2 center=V2::Zero();for(auto c:clusters[i]){mask.at<uint8_t>(c[1],c[0])=1;center+=V2(c[0],c[1]);}center/=clusters[i].size();cv::dilate(mask,dilated,kernel);std::vector<Cell> choices;bool any=false;
  for(int y=0;y<s.size;y++)for(int x=0;x<s.size;x++)if(reachable[y*s.size+x]&&dilated.at<uint8_t>(y,x)){any=true;if(distance({x,y},start)*s.resolution>=.8)choices.push_back({x,y});}
  if(!any)continue;result.reachable_frontiers++;if(int(i)>=cfg.max_clusters||int(positions.size())>=cfg.max_positions)continue;
  std::stable_sort(choices.begin(),choices.end(),[&](Cell a,Cell b){return distance(a,start)+.3*(V2(a[0],a[1])-center).norm()<distance(b,start)+.3*(V2(b[0],b[1])-center).norm();});int taken=0;
  for(auto c:choices)if(separate(c,positions)){positions.push_back({c,int(i)});if(++taken>=cfg.positions_per_cluster)break;}
 }

 std::vector<Cell> remaining;for(int y=0;y<s.size;y++)for(int x=0;x<s.size;x++)if(reachable[y*s.size+x]&&!covered[y*s.size+x])remaining.push_back({x,y});
 std::stable_sort(remaining.begin(),remaining.end(),[&](Cell a,Cell b){return distance(a,start)<distance(b,start);});
 for(auto c:remaining){if(int(positions.size())>=cfg.max_positions)break;if(c[0]%5||c[1]%5||distance(c,start)*s.resolution<.8)continue;if(separate(c,positions))positions.push_back({c,-1});}
 if(int(positions.size())>cfg.max_positions)positions.resize(cfg.max_positions);if(cfg.turn_start)positions.insert(positions.begin(),{start,-1});
 if(cfg.hierarchical){
  struct Bucket{Cell key;std::vector<Position> choices;};std::vector<Bucket> buckets;std::map<Cell,size_t> index;
  auto key=[&](Cell c){auto p=s.world(c);return Cell{int(std::floor((p[0]+2)/4)),int(std::floor((p[1]+2)/4))};};
  auto add=[&](Position p,bool front){auto k=key(p.cell);if(!index.count(k)){index[k]=buckets.size();buckets.push_back({k,{}});}auto& list=buckets[index[k]].choices;if(front)list.insert(list.begin(),p);else list.push_back(p);};
  for(int y=0;y<s.size;y++)for(int x=0;x<s.size;x++)if(reachable[y*s.size+x]&&safe[y*s.size+x]&&x%4==0&&y%4==0&&distance({x,y},start)*s.resolution>=.8)add({{x,y},-1},false);
  for(auto it=positions.rbegin();it!=positions.rend();++it)if(it->cell!=start&&safe[it->cell[1]*s.size+it->cell[0]])add(*it,true);
  for(auto& bucket:buckets){std::map<Cell,size_t> seen;std::vector<Position> unique;for(auto p:bucket.choices){if(!seen.count(p.cell)){seen[p.cell]=unique.size();unique.push_back(p);}else unique[seen[p.cell]].cluster=p.cluster;}
   std::stable_sort(unique.begin(),unique.end(),[&](auto a,auto b){return distance(a.cell,start)<distance(b.cell,start);});bucket.choices=std::move(unique);}
  std::stable_sort(buckets.begin(),buckets.end(),[&](const auto& a,const auto& b){bool aa=a.key!=cfg.active,bb=b.key!=cfg.active;if(aa!=bb)return aa<bb;return distance(a.choices.front().cell,start)<distance(b.choices.front().cell,start);});
  std::vector<Position> chosen;for(int round=0;round<2;round++){
   for(auto& bucket:buckets){auto it=std::find_if(bucket.choices.begin(),bucket.choices.end(),[&](auto p){return separate(p.cell,chosen);});if(it==bucket.choices.end())continue;auto p=*it;
    if(p.cluster<0&&!clusters.empty()){double closest=std::numeric_limits<double>::infinity();for(size_t i=0;i<clusters.size();i++)for(auto c:clusters[i]){double d=distance(c,p.cell);if(d<closest){closest=d;p.cluster=i;}}}
    chosen.push_back(p);if(int(chosen.size())>=cfg.max_positions)break;
   }if(int(chosen.size())>=cfg.max_positions)break;
  }
  positions=std::move(chosen);if(safe[start[1]*s.size+start[0]])positions.insert(positions.begin(),{start,-1});
 }
 result.positions=positions;return result;
}
}
