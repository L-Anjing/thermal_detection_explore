#include "thermalnav_nbv/core.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <tuple>
#include <map>
#include <set>
#include <stdexcept>
namespace thermalnav {
static constexpr double inf=std::numeric_limits<double>::infinity();
static double wrap(double v){return std::atan2(std::sin(v),std::cos(v));}
Snapshot::Snapshot(int n,double r,double o,std::vector<int8_t> cells,V3 normal_,double offset,VisibilityConfig cfg,std::vector<Camera> cams):size(n),resolution(r),origin(o),ground_offset(offset),normal(normal_),config(std::move(cfg)),cameras(std::move(cams)),occupancy(std::move(cells)),boundary(n*n,0){
 if(n<1||r<=0||occupancy.size()!=size_t(n*n)||normal[2]<=0)throw std::invalid_argument("invalid immutable grid");
 for(int y=0;y<n;y++)for(int x=0;x<n;x++)if(occupancy[y*n+x]<0)for(Cell d:std::vector<Cell>{{1,0},{-1,0},{0,1},{0,-1}}){Cell c{x+d[0],y+d[1]};if(inside(c)&&occupancy[c[1]*n+c[0]]==0)boundary[y*n+x]=1;}
}
bool Snapshot::inside(Cell c)const{return c[0]>=0&&c[1]>=0&&c[0]<size&&c[1]<size;}
Cell Snapshot::cell(V2 p)const{return {int(std::floor((p[0]-origin)/resolution)),int(std::floor((p[1]-origin)/resolution))};}
V2 Snapshot::world(Cell c)const{return V2(origin+(c[0]+.5)*resolution,origin+(c[1]+.5)*resolution);}
double Snapshot::ground(V2 p)const{return (ground_offset-normal[0]*p[0]-normal[1]*p[1])/normal[2];}
bool Snapshot::free_ray(V2 p0,Cell end,V2 endpoint)const{
 V2 p=(p0-V2::Constant(origin))/resolution,q=(endpoint-V2::Constant(origin))/resolution,delta=q-p;
 Cell cur{int(std::floor(p[0])),int(std::floor(p[1]))},step;V2 stride,cross;
 for(int a=0;a<2;a++){step[a]=(delta[a]>0)-(delta[a]<0);stride[a]=std::abs(delta[a])>1e-12?1/std::abs(delta[a]):inf;cross[a]=std::abs(delta[a])>1e-12?((step[a]>0?cur[a]+1:cur[a])-p[a])/delta[a]:inf;}
 auto free=[&](Cell c){return inside(c)&&occupancy[c[1]*size+c[0]]==0;};
 int limit=std::abs(end[0]-cur[0])+std::abs(end[1]-cur[1])+4;
 for(int i=0;i<limit;i++){
  if(!free(cur))return false;
  for(int a=0;a<2;a++)if(!step[a]&&std::abs(p[a]-std::round(p[a]))<1e-10){auto c=cur;c[a]--;if(!free(c))return false;}
  if(cur==end)return true;
  bool tie=std::abs(cross[0]-cross[1])<1e-10;
  if(tie&&(!free({cur[0]+step[0],cur[1]})||!free({cur[0],cur[1]+step[1]})))return false;
  bool ax=tie||cross[0]<cross[1],ay=tie||cross[1]<cross[0];
  if(ax){cur[0]+=step[0];cross[0]+=stride[0];}if(ay){cur[1]+=step[1];cross[1]+=stride[1];}
 }
 return false;
}
static double entry(const Snapshot& s,V3 origin,const M3& rotation,const M3& K,int width,int height,double angle){
 double cs=std::cos(angle),sn=std::sin(angle),slope=-(s.normal[0]*cs+s.normal[1]*sn)/s.normal[2];V3 a=rotation.transpose()*V3(cs,sn,slope);
 double coeff[5]={a[2],K(0,0)*a[0]+K(0,2)*a[2],(width-K(0,2))*a[2]-K(0,0)*a[0],K(1,1)*a[1]+K(1,2)*a[2],(height-K(1,2))*a[2]-K(1,1)*a[1]};
 double result=s.config.all_bands?0:inf,upper_all=inf;
 for(double z:s.config.bands){
  V3 b=rotation.transpose()*V3(0,0,s.ground(origin.head<2>())+z-origin[2]);double constants[5]={b[2]-.1,K(0,0)*b[0]+K(0,2)*b[2],(width-K(0,2))*b[2]-K(0,0)*b[0],K(1,1)*b[1]+K(1,2)*b[2],(height-K(1,2))*b[2]-K(1,1)*b[1]};
  double lower=s.config.min_range,upper=inf;bool valid=true;
  for(int i=0;i<5;i++){double aa=coeff[i],bb=constants[i];if(aa>1e-12)lower=std::max(lower,-bb/aa);else if(aa< -1e-12)upper=std::min(upper,-bb/aa);else if(bb< -1e-10)valid=false;}
  double value=valid&&upper>=lower&&lower>=0?lower:inf;
  if(s.config.all_bands)result=std::max(result,value);else result=std::min(result,value);upper_all=std::min(upper_all,upper);
 }
 return s.config.all_bands&&result>upper_all?inf:result;
}
static bool projected(V2 xy,const Snapshot& s,V3 origin,const M3& rotation,const M3& K,int width,int height){
 bool aggregate=s.config.all_bands;
 for(double band:s.config.bands){V3 optical=rotation.transpose()*(V3(xy[0],xy[1],s.ground(xy)+band)-origin),uv=K*optical;double divisor=std::max(optical[2],1e-9);bool hit=optical[2]>.1&&uv[0]/divisor>=0&&uv[0]/divisor<width&&uv[1]/divisor>=0&&uv[1]/divisor<height;
 if(s.config.all_bands)aggregate&=hit;else aggregate|=hit;}
 return aggregate;
}
Visibility Snapshot::predict(std::array<double,4> pose,double max_range)const{
 std::vector<uint8_t> known(size*size,0),unknown(size*size,0);double co=std::cos(pose[2]),si=std::sin(pose[2]);M3 C;C<<co,-si,0,si,co,0,0,0,1;V3 body(pose[0],pose[1],pose[3]);
 for(const auto& camera:cameras){
 V3 eye=body+C*camera.offset;M3 rotation=C*camera.rotation;Cell start=cell(eye.head<2>());if(!inside(start))continue;
 double range=std::min(max_range,config.range),yaw=std::atan2(rotation(1,2),rotation(0,2)),half=std::atan2(camera.width,2*camera.K(0,0));V2 forward(std::cos(yaw),std::sin(yaw)),left(-std::sin(yaw),std::cos(yaw));
 if(config.enabled&&rotation.block<2,1>(0,2).norm()>=1e-6){
  double extent=std::max({range,config.range,(eye.head<2>()-body.head<2>()).norm()+config.body_extent})+resolution;int r=std::ceil(extent/resolution);
  std::vector<V2> normals{forward,std::sin(half)*forward-std::cos(half)*left,std::sin(half)*forward+std::cos(half)*left};
  for(int y=std::max(0,start[1]-r);y<std::min(size,start[1]+r+1);y++)for(int x=std::max(0,start[0]-r);x<std::min(size,start[0]+r+1);x++){
   int id=y*size+x;if(occupancy[id]!=0)continue;Cell cell_={x,y};V2 xy=world(cell_),delta=xy-eye.head<2>();double dist=delta.norm(),along=delta.dot(forward),angle=std::atan2(delta[1],delta[0]);bool possible=along>=-1e-10&&dist<=config.range+resolution;
   for(auto n:normals)possible&=delta.dot(n)+resolution*.5*(std::abs(n[0])+std::abs(n[1]))>=-1e-10;
   V2 representative=xy;
   bool center=std::abs(wrap(angle-yaw))<=half+1e-10&&along>=0;
   if(possible&&!center){
    std::vector<V2> poly;for(V2 q:std::vector<V2>{{-.5,-.5},{.5,-.5},{.5,.5},{-.5,.5}})poly.push_back(delta+resolution*q);
    for(auto n:normals){std::vector<V2> clipped;for(size_t i=0;i<poly.size();i++){V2 a=poly[i],b=poly[(i+1)%poly.size()];double aa=a.dot(n),bb=b.dot(n);if(aa>=0)clipped.push_back(a);if((aa>=0)!=(bb>=0))clipped.push_back(a+(b-a)*(aa/(aa-bb)));}poly=std::move(clipped);if(poly.empty())break;}
    double area=0;V2 sum=V2::Zero();for(size_t i=0;i<poly.size();i++){auto a=poly[i],b=poly[(i+1)%poly.size()];area+=a[0]*b[1]-a[1]*b[0];sum+=a;}if(std::abs(area)*.5>1e-12)representative=eye.head<2>()+sum/double(poly.size());
   }
   std::array<V2,5> samples{xy,xy+resolution*V2(-.499999,-.499999),xy+resolution*V2(.499999,-.499999),xy+resolution*V2(.499999,.499999),xy+resolution*V2(-.499999,.499999)};
   bool near=false,far=false;V2 near_point=xy,far_point=xy;
   if(possible)for(int i=0;i<6;i++){
    V2 p=i<5?samples[i]:representative,d=p-eye.head<2>();double a=std::atan2(d[1],d[0]),e=entry(*this,eye,rotation,camera.K,camera.width,camera.height,a);
    if(std::abs(wrap(a-yaw))<=half+1e-10&&std::isfinite(e)&&e<=config.range&&d.norm()<=e+resolution+1e-9){near=true;near_point=p;break;}
   }
   for(auto p:samples){double d=(p-eye.head<2>()).norm();if(projected(p,*this,eye,rotation,camera.K,camera.width,camera.height)&&d>config.min_range&&d<=range){far=true;far_point=p;break;}}
   far&=along>=-1e-10;
   V2 local(co*(xy[0]-pose[0])+si*(xy[1]-pose[1]),-si*(xy[0]-pose[0])+co*(xy[1]-pose[1]));bool footprint=false;
   for(auto rect:config.rectangles)footprint|=std::abs(local[0]-rect[0])<=rect[2]+1e-10&&std::abs(local[1]-rect[1])<=rect[3]+1e-10;
   if(footprint||(near&&free_ray(eye.head<2>(),cell_,near_point))||(far&&free_ray(eye.head<2>(),cell_,far_point)))known[id]=1;
  }
 }
 int r=std::ceil(max_range/resolution),lo_x=std::max(0,start[0]-r),lo_y=std::max(0,start[1]-r);
 for(int y=lo_y;y<std::min(size,start[1]+r+1);y++)for(int x=lo_x;x<std::min(size,start[0]+r+1);x++){
  int id=y*size+x;bool selected=config.enabled?boundary[id]:((x-lo_x)%2==0&&(y-lo_y)%2==0)||boundary[id];if(!selected)continue;
  V2 xy=world({x,y});double distance=(xy-eye.head<2>()).norm();if(distance<=.5||distance>max_range||occupancy[id]==100)continue;
  if(!projected(xy,*this,eye,rotation,camera.K,camera.width,camera.height))continue;
  Cell c=start;int dx=std::abs(x-c[0]),dy=std::abs(y-c[1]),sx=c[0]<x?1:-1,sy=c[1]<y?1:-1,err=dx-dy;bool visible=false;
  while(inside(c)){int value=occupancy[c[1]*size+c[0]];if(c==Cell{x,y}){if(value==0)visible=true;else if(value<0)unknown[id]=1;break;}if(value!=0)break;int twice=2*err;if(twice> -dy){err-=dy;c[0]+=sx;}if(twice<dx){err+=dx;c[1]+=sy;}}
  if(!config.enabled&&visible)known[id]=1;
 }
 }
 Visibility out;for(int y=0;y<size;y++)for(int x=0;x<size;x++){int id=y*size+x;if(known[id])out.known.push_back({x,y});if(unknown[id])out.unknown.push_back({x,y});}return out;
}
WorkerPool::WorkerPool(int count){if(count<1||count>64)throw std::invalid_argument("worker count");try{for(int i=0;i<count;i++)threads_.emplace_back([this]{for(;;){std::function<void()> work;{std::unique_lock<std::mutex> lock(mutex_);cv_.wait(lock,[&]{return stopped_||!jobs_.empty();});if(stopped_&&jobs_.empty())return;work=std::move(jobs_.front());jobs_.pop();}work();}});}catch(...){ {std::lock_guard<std::mutex> lock(mutex_);stopped_=true;}cv_.notify_all();for(auto& t:threads_)t.join();throw;}}
WorkerPool::~WorkerPool(){{std::lock_guard<std::mutex> lock(mutex_);stopped_=true;}cv_.notify_all();for(auto& t:threads_)t.join();}
std::future<std::vector<Visibility>> WorkerPool::submit(std::function<std::vector<Visibility>()> job){auto task=std::make_shared<std::packaged_task<std::vector<Visibility>()>>(std::move(job));auto f=task->get_future();{std::lock_guard<std::mutex> lock(mutex_);if(stopped_)throw std::runtime_error("stopped pool");jobs_.push([task]{(*task)();});}cv_.notify_one();return f;}
bool line_safe(Cell a,Cell b,const std::vector<uint8_t>& safe,int n){int dx=std::abs(b[0]-a[0]),dy=std::abs(b[1]-a[1]),sx=a[0]<b[0]?1:-1,sy=a[1]<b[1]?1:-1,err=dx-dy;for(;;){if(a[0]<0||a[1]<0||a[0]>=n||a[1]>=n||!safe[a[1]*n+a[0]])return false;if(a==b)return true;Cell previous=a;int twice=2*err;if(twice> -dy){err-=dy;a[0]+=sx;}if(twice<dx){err+=dx;a[1]+=sy;}if(a[0]<0||a[1]<0||a[0]>=n||a[1]>=n)return false;if(a[0]!=previous[0]&&a[1]!=previous[1]&&(!safe[previous[1]*n+a[0]]||!safe[a[1]*n+previous[0]]))return false;}}
std::vector<Cell> astar(Cell start,Cell goal,const std::vector<uint8_t>& safe,int n){
 if(!line_safe(start,start,safe,n)||!line_safe(goal,goal,safe,n))return {};
 using Item=std::tuple<double,int,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>> q;q.emplace(0,start[0],start[1]);std::vector<double> costs(n*n,inf);std::vector<int> parent(n*n,-1);costs[start[1]*n+start[0]]=0;
 while(!q.empty()){auto [f,x,y]=q.top();q.pop();Cell a{x,y};int id=y*n+x;if(a==goal){std::vector<Cell> path{a};while(parent[id]>=0){id=parent[id];path.push_back({id%n,id/n});}std::reverse(path.begin(),path.end());std::vector<Cell> smooth{path.front()};size_t i=0;while(i<path.size()-1){size_t j=path.size()-1;while(j>i+1&&!line_safe(path[i],path[j],safe,n))j--;smooth.push_back(path[j]);i=j;}return smooth;}
 for(Cell d:std::vector<Cell>{{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}}){Cell b{x+d[0],y+d[1]};if(!line_safe(a,b,safe,n))continue;if(d[0]&&d[1]&&(!safe[y*n+b[0]]||!safe[b[1]*n+x]))continue;double cost=costs[y*n+x]+std::hypot(d[0],d[1]);int next=b[1]*n+b[0];if(cost<costs[next]){costs[next]=cost;parent[next]=y*n+x;q.emplace(cost+std::hypot(b[0]-goal[0],b[1]-goal[1]),b[0],b[1]);}}
 }return {};
}
}

namespace thermalnav {
WeightedVisibility merge_visibility(const std::vector<std::array<double,3>>& initial,const std::vector<std::vector<Cell>>& known,const std::vector<std::vector<Cell>>& unknown,const std::vector<double>& qualities){
 if(known.size()!=qualities.size())throw std::invalid_argument("quality group count");
 WeightedVisibility out;std::map<Cell,size_t> index;std::set<Cell> unseen;
 auto add=[&](Cell cell,double quality){auto found=index.find(cell);if(found==index.end()){index[cell]=out.weights.size();out.weights.push_back({double(cell[0]),double(cell[1]),std::max(0.,quality)});}else out.weights[found->second][2]=std::max(out.weights[found->second][2],quality);};
 for(auto w:initial)add({int(w[0]),int(w[1])},w[2]);
 for(size_t i=0;i<known.size();i++)for(auto cell:known[i])add(cell,qualities[i]);
 for(const auto& group:unknown)unseen.insert(group.begin(),group.end());
 // Preserve first-insertion order, including floating-point summation order.
 for(auto w:out.weights){Cell cell{int(w[0]),int(w[1])};out.known.push_back(cell);unseen.erase(cell);}
 out.unknown.assign(unseen.begin(),unseen.end());return out;
}
std::array<double,4> next_gain(const std::vector<std::array<double,3>>& first,const std::vector<std::array<double,3>>& second,const std::vector<Cell>& current_unknown,const std::vector<Cell>& next_unknown,const std::vector<double>& novel_terms,const std::vector<uint8_t>& covered,int size,double res,double equivalent,double future,double future_weight){
 std::map<Cell,double> previous;for(auto w:first)previous[{int(w[0]),int(w[1])}]=w[2];double marginal=0;
 for(auto w:second){Cell c{int(w[0]),int(w[1])};if(c[0]<0||c[1]<0||c[0]>=size||c[1]>=size)throw std::out_of_range("visibility weight cell");if(!covered[c[1]*size+c[0]]){auto old=previous.find(c);marginal+=std::max(0.,w[2]-(old==previous.end()?0.:old->second));}}
 marginal*=res*res;double raw=0;for(double term:novel_terms)raw+=term;double target=equivalent*raw/(1.+raw);
 std::set<Cell> seen(current_unknown.begin(),current_unknown.end()),next(next_unknown.begin(),next_unknown.end());size_t overlap=0;for(auto c:next)overlap+=seen.count(c);
 double novelty=1.-double(overlap)/std::max(size_t(1),next.size());return {marginal,target,novelty,marginal+target+future_weight*future*novelty};
}
}
