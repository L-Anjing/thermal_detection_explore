#include "thermalnav_nbv/geometry_mapping.hpp"
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace thermalnav {
std::vector<int32_t> expand_regions(std::vector<int32_t> labels,const std::vector<uint8_t>& free,int rows,int cols){
 if(rows<0||cols<0||labels.size()!=std::size_t(rows)*std::size_t(cols)||free.size()!=labels.size())throw std::invalid_argument("region expansion dimensions");
 for(std::size_t i=0;i<labels.size();i++)if(!free[i])labels[i]=0;
 const int dx[4]={0,0,-1,1},dy[4]={-1,1,0,0};std::vector<std::size_t> queue;queue.reserve(labels.size());
 for(int y=0;y<rows;y++)for(int x=0;x<cols;x++){
  auto i=std::size_t(y)*cols+x;if(!free[i]||labels[i]!=0)continue;int32_t seed=0;
  for(int k=0;k<4;k++){int nx=x+dx[k],ny=y+dy[k];if(nx<0||ny<0||nx>=cols||ny>=rows)continue;auto value=labels[std::size_t(ny)*cols+nx];if(value>0&&(seed==0||value<seed))seed=value;}
  if(seed){labels[i]=seed;queue.push_back(i);}
 }
 for(std::size_t head=0;head<queue.size();head++){
  auto i=queue[head];int x=int(i%cols),y=int(i/cols);
  for(int k=0;k<4;k++){int nx=x+dx[k],ny=y+dy[k];if(nx<0||ny<0||nx>=cols||ny>=rows)continue;auto next=std::size_t(ny)*cols+nx;if(free[next]&&labels[next]==0){labels[next]=labels[i];queue.push_back(next);}}
 }
 return labels;
}

GeometryResult trace_geometry(GeometryState state,MapCell start,std::array<double,2> sensor,double sensor_height,bool ground_ready,
 const std::vector<MapCell>& ends,const std::vector<std::array<double,2>>& deltas,const std::vector<double>& heights,
 const std::vector<uint8_t>& flags,const std::vector<int>& hit_bins){
 const int n=state.size;
 if(n<1||state.resolution<=0||state.log.size()!=std::size_t(n*n)||state.clearance.size()!=state.log.size()||state.support.size()!=state.log.size()
  ||start[0]<0||start[1]<0||start[0]>=n||start[1]>=n||ends.size()!=deltas.size()||ends.size()!=heights.size()||ends.size()!=flags.size()||ends.size()!=hit_bins.size())throw std::invalid_argument("geometry input dimensions");
 std::unordered_set<MapCell,MapHash> hit,free,occupied;
 std::unordered_set<MapVoxel,MapHash> free_voxels,hit_voxels;
 GeometryResult result;
 for(std::size_t i=0;i<ends.size();i++){
  MapCell end=ends[i];if(end[0]<0||end[1]<0||end[0]>=n||end[1]>=n)continue;
  bool ground=flags[i]&1,obstacle=flags[i]&2;
  if(ground)state.support[end[1]*n+end[0]]=1;
  if(obstacle){hit.insert(end);hit_voxels.insert({end[0],end[1],hit_bins[i]});}
  MapCell c=start;int dx=std::abs(end[0]-c[0]),dy=std::abs(end[1]-c[1]),sx=c[0]<end[0]?1:-1,sy=c[1]<end[1]?1:-1,err=dx-dy;
  for(;;){
   result.ray_cells++;double enter=0.,leave=1.;
   for(int axis=0;axis<2;axis++){
    if(std::abs(deltas[i][axis])<1e-10)continue;
    double lower=c[axis]*state.resolution+state.origin;
    double ta=(lower-sensor[axis])/deltas[i][axis],tb=(lower+state.resolution-sensor[axis])/deltas[i][axis];
    enter=std::max(enter,std::min(ta,tb));leave=std::min(leave,std::max(ta,tb));
   }
   bool stopped=false;
   if(leave>enter&&!(c==end&&obstacle)){
    double ha=sensor_height+(heights[i]-sensor_height)*enter,hb=sensor_height+(heights[i]-sensor_height)*leave;
    double lo=std::max(.12,std::min(ha,hb)),hi=std::min(state.height,std::max(ha,hb));
    if(lo<=hi){
     for(int z=int(lo/.1);z<=int(hi/.1);z++){
      MapVoxel voxel{c[0],c[1],z};free_voxels.insert(voxel);auto old=state.voxels.find(voxel);
      if(old!=state.voxels.end()&&old->second>=.8){stopped=true;break;}
     }
     if(!stopped&&lo<=.65&&ground_ready){
      free.insert(c);auto& bits=state.clearance[c[1]*n+c[0]];if(lo<.35)bits|=1;if(hi>=.35)bits|=2;
     }
    }
   }
   if(stopped||c==end)break;
   int twice=2*err;if(twice> -dy){err-=dy;c[0]+=sx;}if(twice<dx){err+=dx;c[1]+=sy;}
  }
  result.rays++;
 }
 for(auto voxel:free_voxels)if(!hit_voxels.count(voxel)){
  auto found=state.voxels.find(voxel);if(found!=state.voxels.end()){
   double value=found->second-.4;if(value<=0)state.voxels.erase(found);else found->second=value;
  }
 }
 for(auto voxel:hit_voxels){auto found=state.voxels.find(voxel);double old=found==state.voxels.end()?0.:found->second;state.voxels[voxel]=std::min(3.,old+1.);}
 for(const auto& item:state.voxels)if(item.second>=.8)occupied.insert({item.first[0],item.first[1]});
 for(auto c:free)if(!hit.count(c)&&!occupied.count(c)&&state.clearance[c[1]*n+c[0]]==3){auto& value=state.log[c[1]*n+c[0]];value=float(std::max(-3.,double(value)-.4));}
 for(auto c:hit){auto& value=state.log[c[1]*n+c[0]];value=float(std::min(3.,double(value)+1.));}
 result.hits=hit.size();result.free_voxels=free_voxels.size();result.state=std::move(state);return result;
}
}
