#include "thermalnav_nbv/core.hpp"
#include "thermalnav_nbv/geometry_mapping.hpp"
#include "thermalnav_nbv/inspection.hpp"
#include "thermalnav_nbv/candidate_generator.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <limits>
#include <opencv2/imgproc.hpp>
namespace py=pybind11;using namespace thermalnav;
struct Engine{
 std::shared_ptr<const Snapshot> snapshot;WorkerPool workers;std::vector<uint8_t> covered,visits;
 Engine(py::array_t<int8_t,py::array::c_style|py::array::forcecast> occ,double res,double origin,V3 normal,double offset,py::dict cfg,py::list views,int threads):workers(threads){
 if(occ.ndim()!=2||occ.shape(0)!=occ.shape(1))throw std::invalid_argument("square occupancy required");VisibilityConfig c;
 auto value=[&](const char* k,double fallback){return cfg.contains(k)?py::cast<double>(cfg[k]):fallback;};
 c.enabled=cfg.contains("enabled")?py::cast<bool>(cfg["enabled"]):false;c.all_bands=!c.enabled||!cfg.contains("aggregation")||py::cast<std::string>(cfg["aggregation"])=="AND";c.min_range=value("min_range_m",.5);c.range=value("observation_range_m",7.);c.body_extent=value("body_extent_m",.6);
 if(c.enabled&&cfg.contains("z_bands"))c.bands=py::cast<std::vector<double>>(cfg["z_bands"]);if(cfg.contains("rectangles"))c.rectangles=py::cast<std::vector<std::array<double,4>>>(cfg["rectangles"]);
 std::vector<Camera> cameras;for(auto item:views){auto v=py::cast<py::tuple>(item);cameras.push_back({v[0].cast<V3>(),v[1].cast<M3>(),v[2].cast<M3>(),v[3].cast<int>(),v[4].cast<int>()});}
 covered.assign(occ.size(),0);visits.assign(occ.size(),0);
 for(auto key:{"_covered","_visited"})if(cfg.contains(key)&&!cfg[key].is_none()){auto array=py::array_t<uint8_t,py::array::c_style|py::array::forcecast>(cfg[key]);if(array.size()!=occ.size())throw std::invalid_argument("snapshot field shape");auto& out=std::string(key)=="_covered"?covered:visits;out.assign(array.data(),array.data()+array.size());}
 std::vector<int8_t> data(occ.data(),occ.data()+occ.size());snapshot=std::make_shared<const Snapshot>(occ.shape(0),res,origin,std::move(data),normal,offset,std::move(c),std::move(cameras));
 }
 std::vector<std::vector<Visibility>> batch(const std::vector<std::vector<std::array<double,4>>>& positions,double range){
 std::vector<std::future<std::vector<Visibility>>> futures;auto s=snapshot;
 for(auto group:positions)futures.push_back(workers.submit([s,group,range]{std::vector<Visibility> out;for(auto pose:group)out.push_back(s->predict(pose,range));return out;}));
 std::vector<std::vector<Visibility>> result;for(auto& f:futures)result.push_back(f.get());return result;
 }
};

static std::map<std::string,double> motion(const std::vector<std::array<double,2>>& points,double yaw,double goal,double vx,double wz,double accel,double angular,double cruise,double speed,double rate,double look){
 auto wrap=[](double a){return std::atan2(std::sin(a),std::cos(a));};std::vector<double> length,tangent;
 for(size_t i=1;i<points.size();i++){double dx=points[i][0]-points[i-1][0],dy=points[i][1]-points[i-1][1],d=std::hypot(dx,dy);if(d>1e-8){length.push_back(d);tangent.push_back(std::atan2(dy,dx));}}
 if(length.empty()){double angle=std::abs(wrap(goal-yaw)),rotate=std::max(angle/std::max(.05,rate),2*std::sqrt(angle/angular));return {{"seconds",std::max(2.,rotate+look+std::abs(vx)/accel)},{"translation_s",0},{"initial_align_s",0},{"initial_turn_rad",0},{"final_turn_rad",angle}};}
 double first=std::abs(wrap(tangent.front()-yaw)),last=std::abs(wrap(goal-tangent.back()));bool align=first>.18;
 double initial=align?std::max(first/std::max(.05,rate),2*std::sqrt(first/angular))+std::abs(wz)/angular:0;
 std::vector<double> cap(length.size()+1,std::max(.05,std::min(speed,cruise)));
 for(size_t i=1;i<length.size();i++){double angle=std::abs(wrap(tangent[i]-tangent[i-1])),curvature=angle/std::max(.05,(length[i-1]+length[i])*.5);cap[i]=std::min({cap[i],std::sqrt(.6/std::max(.001,curvature)),rate/std::max(.001,curvature)});}
 if(!align&&first>.05)cap[0]=std::min(cap[0],std::max(.1,(std::abs(wz)+angular*.25)*.8/std::max(.05,first)));
 cap[0]=std::min(cap[0],align?0:std::abs(vx));cap.back()=0;
 for(size_t i=0;i<length.size();i++)cap[i+1]=std::min(cap[i+1],std::sqrt(cap[i]*cap[i]+2*accel*length[i]));
 for(int i=int(length.size())-1;i>=0;i--)cap[i]=std::min(cap[i],std::sqrt(cap[i+1]*cap[i+1]+2*accel*length[i]));
 double translation=0;for(size_t i=0;i<length.size();i++){double peak=std::min(speed,std::sqrt(accel*length[i]+(cap[i]*cap[i]+cap[i+1]*cap[i+1])/2)),ramp=std::max(0.,(2*peak*peak-cap[i]*cap[i]-cap[i+1]*cap[i+1])/(2*accel));translation+=(2*peak-cap[i]-cap[i+1])/accel+std::max(0.,length[i]-ramp)/std::max(.05,peak);}
 double final=std::max(last/std::max(.05,rate),2*std::sqrt(last/angular));return {{"seconds",std::max(2.,initial+translation+final+look)},{"translation_s",translation},{"initial_align_s",initial},{"initial_turn_rad",first},{"final_turn_rad",last}};
}
PYBIND11_MODULE(_thermalnav_nbv,m){
 m.def("expand_regions",[](py::array_t<int32_t,py::array::c_style|py::array::forcecast> labels,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> free){
  if(labels.ndim()!=2||free.ndim()!=2||labels.shape(0)!=free.shape(0)||labels.shape(1)!=free.shape(1)||labels.shape(0)>std::numeric_limits<int>::max()||labels.shape(1)>std::numeric_limits<int>::max())throw std::invalid_argument("matching 2D region labels/free mask required");
  int rows=int(labels.shape(0)),cols=int(labels.shape(1));std::vector<int32_t> owned;std::vector<uint8_t> mask;if(labels.size()){owned.assign(labels.data(),labels.data()+labels.size());mask.assign(free.data(),free.data()+free.size());}
  {py::gil_scoped_release release;owned=expand_regions(std::move(owned),mask,rows,cols);}
  py::array_t<int32_t> out({rows,cols});std::copy(owned.begin(),owned.end(),out.mutable_data());return out;
 });
 m.def("trace_geometry",[](py::array_t<float,py::array::c_style|py::array::forcecast> log,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> clearance,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> support,py::dict voxels,double res,double origin,double height,MapCell start,std::array<double,2> sensor,double sensor_height,bool ready,const std::vector<MapCell>& ends,const std::vector<std::array<double,2>>& deltas,const std::vector<double>& heights,const std::vector<uint8_t>& flags,const std::vector<int>& bins){
 if(log.ndim()!=2||log.shape(0)!=log.shape(1)||clearance.ndim()!=2||support.ndim()!=2||clearance.shape(0)!=log.shape(0)||clearance.shape(1)!=log.shape(1)||support.shape(0)!=log.shape(0)||support.shape(1)!=log.shape(1))throw std::invalid_argument("square geometry arrays required");
 GeometryState state;state.size=log.shape(0);state.resolution=res;state.origin=origin;state.height=height;
 state.log.assign(log.data(),log.data()+log.size());state.clearance.assign(clearance.data(),clearance.data()+clearance.size());state.support.assign(support.data(),support.data()+support.size());state.voxels.reserve(voxels.size()*2+1);
 for(auto pair:voxels)state.voxels[py::cast<MapVoxel>(pair.first)]=py::cast<double>(pair.second);
 GeometryResult result;{py::gil_scoped_release release;result=trace_geometry(std::move(state),start,sensor,sensor_height,ready,ends,deltas,heights,flags,bins);}
 py::array_t<float> new_log({log.shape(0),log.shape(1)});py::array_t<uint8_t> new_clearance({log.shape(0),log.shape(1)}),new_support({log.shape(0),log.shape(1)});
 std::copy(result.state.log.begin(),result.state.log.end(),new_log.mutable_data());std::copy(result.state.clearance.begin(),result.state.clearance.end(),new_clearance.mutable_data());std::copy(result.state.support.begin(),result.state.support.end(),new_support.mutable_data());
 py::dict new_voxels;for(const auto& pair:result.state.voxels)new_voxels[py::make_tuple(pair.first[0],pair.first[1],pair.first[2])]=pair.second;
 py::dict counts;counts["rays"]=result.rays;counts["hits"]=result.hits;counts["ray_cells"]=result.ray_cells;counts["free_voxel_count"]=result.free_voxels;
 return py::make_tuple(new_log,new_clearance,new_support,new_voxels,counts);
 });

 m.def("merge_visibility",[](const std::vector<std::array<double,3>>& initial,const std::vector<std::vector<Cell>>& known,const std::vector<std::vector<Cell>>& unknown,const std::vector<double>& qualities){WeightedVisibility result;{py::gil_scoped_release release;result=merge_visibility(initial,known,unknown,qualities);}return py::make_tuple(result.weights,result.known,result.unknown);});
 m.def("pair_utility",[](double base,double first_gain,double next_gain,double first_time,double next_time,double revisit,double switch_cost,double floor){double paired=(first_gain+.25*next_gain)/(first_time+floor+.25*next_time)-revisit-switch_cost,bonus=std::max(0.,std::min(.25*std::max(0.,base),paired-base));return std::array<double,2>{paired,bonus};});

 m.def("motion_time",[](const std::vector<std::array<double,2>>& points,double yaw,double goal,double vx,double wz,py::dict cfg,double speed,double rate,double look){
 auto get=[&](const char* key,double value){return cfg.contains(key)?cfg[key].cast<double>():value;};double accel=get("motion_acceleration_m_s2",.6),angular=get("motion_angular_acceleration_rad_s2",.8),cruise=get("tracking_cruise_speed_m_s",1.2);py::gil_scoped_release release;return motion(points,yaw,goal,vx,wz,accel,angular,cruise,speed,rate,look);});
 m.def("smooth_path",[](const std::vector<std::array<double,2>>& path,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> safe,double res,double spacing,double trim,double minimum){if(safe.ndim()!=2||safe.shape(0)!=safe.shape(1))throw std::invalid_argument("square safe mask required");std::vector<uint8_t> mask(safe.data(),safe.data()+safe.size());int n=safe.shape(0);py::gil_scoped_release release;return smooth_path(path,mask,n,res,spacing,trim,minimum);});
 py::class_<Visibility>(m,"Visibility").def_readonly("known",&Visibility::known).def_readonly("unknown",&Visibility::unknown);
 py::class_<Engine>(m,"Engine").def(py::init<py::array_t<int8_t,py::array::c_style|py::array::forcecast>,double,double,V3,double,py::dict,py::list,int>())





 .def("target_yaws",[](Engine& e,Cell c,const std::vector<V3>& targets,double offset){auto xy=e.snapshot->world(c);std::vector<double> out;for(auto t:targets){double a=std::atan2(t[1]-xy[1],t[0]-xy[0])-offset;out.push_back(std::atan2(std::sin(a),std::cos(a)));}return out;})
 .def("inspection_positions",[](Engine& e,const std::vector<V3>& targets,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> reachable,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> safe,const std::vector<Cell>& existing,const std::vector<std::array<double,3>>& angles,double offset){
 const auto& s=*e.snapshot;if(reachable.size()!=s.occupancy.size()||safe.size()!=s.occupancy.size())throw std::invalid_argument("inspection mask shape");std::vector<uint8_t> reach(reachable.data(),reachable.data()+reachable.size()),goals(safe.data(),safe.data()+safe.size());std::vector<std::pair<Cell,double>> out;
 {py::gil_scoped_release release;std::set<Cell> used(existing.begin(),existing.end());for(auto t:targets)for(double distance:{2.,3.5,5.})for(auto a:angles){Cell c=s.cell({t[0]+distance*a[1],t[1]+distance*a[2]});if(used.count(c)||!s.inside(c)||!reach[c[1]*s.size+c[0]]||!goals[c[1]*s.size+c[0]])continue;used.insert(c);auto xy=s.world(c);double yaw=std::atan2(t[1]-xy[1],t[0]-xy[0])-offset;out.emplace_back(c,std::atan2(std::sin(yaw),std::cos(yaw)));}}
 return out;
 })
 .def("frontier_clusters",[](Engine& e,int minimum){const auto& s=*e.snapshot;std::vector<std::vector<Cell>> result;{py::gil_scoped_release release;cv::Mat border=cv::Mat::zeros(s.size,s.size,CV_8U),labels,stats,centroids;for(int y=0;y<s.size;y++)for(int x=0;x<s.size;x++)if(s.occupancy[y*s.size+x]==0)for(Cell d:std::vector<Cell>{{1,0},{-1,0},{0,1},{0,-1}}){Cell c{x+d[0],y+d[1]};if(s.inside(c)&&s.occupancy[c[1]*s.size+c[0]]<0)border.at<uint8_t>(y,x)=1;}
 int count=cv::connectedComponentsWithStats(border,labels,stats,centroids,8,CV_32S);std::vector<int> index(count,-1);for(int i=1;i<count;i++)if(stats.at<int>(i,cv::CC_STAT_AREA)>=minimum){index[i]=result.size();result.emplace_back();result.back().reserve(stats.at<int>(i,cv::CC_STAT_AREA));}for(int y=0;y<s.size;y++)for(int x=0;x<s.size;x++){int id=index[labels.at<int>(y,x)];if(id>=0)result[id].push_back({x,y});}}
 return result;
 })
 .def("generate_positions",[](Engine& e,Cell start,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> reachable,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> safe,const std::vector<std::vector<Cell>>& clusters,py::dict cfg,bool hierarchical,bool turn_start,Cell active){
 CandidateOptions o;o.max_clusters=cfg["max_clusters"].cast<int>();o.max_positions=cfg["max_positions"].cast<int>();o.positions_per_cluster=cfg["positions_per_cluster"].cast<int>();o.approach=cfg["approach_distance"].cast<double>();o.separation=cfg["position_separation"].cast<double>();o.hierarchical=hierarchical;o.turn_start=turn_start;o.active=active;
 if(reachable.size()!=e.covered.size()||safe.size()!=e.covered.size())throw std::invalid_argument("candidate mask shape");std::vector<uint8_t> reach(reachable.data(),reachable.data()+reachable.size()),goals(safe.data(),safe.data()+safe.size());CandidateResult result;
 {py::gil_scoped_release release;result=generate_positions(*e.snapshot,start,reach,goals,e.covered,clusters,o);}py::list out;for(auto p:result.positions)out.append(py::make_tuple(p.cell,p.cluster));return py::make_tuple(out,result.reachable_frontiers);
 })
 .def("generate_yaws",[](Engine& e,Cell c,std::array<double,4> pose,const std::vector<Cell>& cluster,int max_look,int move_count){
 const auto& s=*e.snapshot;double fov=1e9;for(const auto& camera:s.cameras)fov=std::min(fov,2*std::atan(camera.width/(2*camera.K(0,0))));fov=std::max(.1,fov);int n=std::min(max_look,std::max(4,int(std::ceil(2*3.141592653589793/(.8*fov)))));std::vector<double> result;auto wrap=[](double a){return std::atan2(std::sin(a),std::cos(a));};
 if(c==s.cell({pose[0],pose[1]})){for(int i=0;i<n;i++){double a=i*2*3.141592653589793/n;if(std::abs(wrap(a))>=.35)result.push_back(wrap(pose[2]+a));}return result;}
 auto world=s.world(c);double base;
 if(!cluster.empty()){Cell edge=cluster.front();double best=1e100;for(auto p:cluster){double d=std::hypot(p[0]-c[0],p[1]-c[1]);if(d<best){best=d;edge=p;}}V2 center=V2::Zero();int count=0;for(Cell d:std::vector<Cell>{{1,0},{-1,0},{0,1},{0,-1}}){Cell p{edge[0]+d[0],edge[1]+d[1]};if(s.inside(p)&&s.occupancy[p[1]*s.size+p[0]]<0){center+=V2(p[0],p[1]);count++;}}center=count?V2(center/double(count)):V2(edge[0],edge[1]);center=V2::Constant(s.origin)+(center+V2::Constant(.5))*s.resolution;base=std::atan2(center[1]-world[1],center[0]-world[0]);}
 else base=std::atan2(world[1]-pose[1],world[0]-pose[0]);for(int i=0;i<move_count;i++){double a=move_count==1?-.5*fov:(i==move_count-1?.5*fov:-.5*fov+i*fov/(move_count-1));result.push_back(wrap(base+a));}return result;
 })
 .def("inspect",[](Engine& e,std::array<double,4> pose,py::dict camera,py::list target_data,double now,py::dict cfg){
 auto get=[&](const char* key,double fallback){return cfg.contains(key)?cfg[key].cast<double>():fallback;};InspectionConfig c;c.max_age=get("target_max_age_seconds",60);c.min_range=get("inspection_min_range_m",.8);c.max_range=get("inspection_max_range_m",8);c.reliable_sigma=get("target_reliable_sigma_m",.8);c.required_views=get("target_required_views",3);c.preferred_range=get("inspection_preferred_range_m",3);c.baseline=camera.contains("baseline_m")?camera["baseline_m"].cast<double>():.12;
 std::string modality=camera.contains("modality")?camera["modality"].cast<std::string>():"thermal_stereo";c.monocular=modality=="thermal_monocular_lidar";c.stereo=camera.contains("right")&&!camera["right"].is_none()&&py::len(camera["right"])>0;
 auto eye=[](py::dict d){Eye out;out.offset=d["offset"].cast<V3>();out.rotation=d["rotation"].cast<M3>();out.K=d["K"].cast<M3>();out.tilt=d.contains("tilt")?d["tilt"].cast<M3>():M3::Identity();out.width=d["width"].cast<int>();out.height=d["height"].cast<int>();if(d.contains("distortion"))out.distortion=d["distortion"].cast<std::vector<double>>();return out;};std::vector<Eye> eyes{eye(camera)};if(!c.monocular)eyes.push_back(eye(camera["right"].cast<py::dict>()));
 std::vector<InspectionTarget> targets;for(auto item:target_data){auto d=item.cast<py::dict>();if(!d.contains("position")||d["position"].is_none()||(d.contains("needs_inspection")&&!d["needs_inspection"].cast<bool>()))continue;InspectionTarget t;t.id=d["target_id"].cast<std::string>();t.position=d["position"].cast<V3>();t.covariance=d["covariance"].cast<M3>();t.stamp=d.contains("last_position_stamp")?d["last_position_stamp"].cast<double>():-1e9;t.confidence=d["confidence"].cast<double>();t.count=d.contains("inspection_count")?d["inspection_count"].cast<double>():0;if(d.contains("views"))for(auto v:d["views"].cast<py::list>()){auto view=v.cast<py::dict>();t.previous.push_back(view.contains("origin")?V3(view["origin"].cast<V3>()-t.position):view["direction"].cast<V3>());}targets.push_back(t);}
 std::vector<InspectionTerm> terms;{py::gil_scoped_release release;terms=inspect(*e.snapshot,pose,eyes,targets,now,c);}py::list result;double total=0;for(auto t:terms){py::dict d;d["target_id"]=t.id;d["weight"]=t.weight;d["visibility"]=1.;d["stereo_visibility"]=c.stereo;d["observation_modality"]=modality;d["quality"]=t.quality;d["novelty"]=t.novelty;d["uncertainty_sigma_m"]=t.sigma;d["remaining"]=t.remaining;d["gain"]=t.gain;total+=t.gain;result.append(d);}return py::make_tuple(total,result);
 })
 .def("rank",[](Engine& e,const std::vector<std::array<double,3>>& weights,const std::vector<Cell>& unknown,const std::vector<std::array<double,2>>& cells,Cell goal,double raw,double seconds,double path_m,double old_revisit,double old_score,int local,int destination,int region,py::list portal_data,py::dict cfg,bool move){
 struct Portal{Cell cell;std::vector<int> rooms;double width;int passed;bool usable;};std::vector<Portal> portals;
 for(auto item:portal_data){auto d=item.cast<py::dict>();auto flag=[&](const char* k,bool fallback){return d.contains(k)?d[k].cast<bool>():fallback;};Portal p;p.cell=d["cell"].cast<Cell>();p.rooms=d["rooms"].cast<std::vector<int>>();p.width=d.contains("width_m")&&!d["width_m"].is_none()?d["width_m"].cast<double>():0;p.passed=d.contains("passed_count")?d["passed_count"].cast<int>():0;p.usable=flag("wall_supported",false)&&flag("traversable",false)&&!flag("tentative",true);portals.push_back(p);}
 std::map<std::string,double> c{{"target_equivalent_m2",4.},{"future_weight",.7},{"future_cap_m2",4.},{"thermal_revisit_penalty",.008},{"thermal_switch_penalty",.005},{"utility_time_floor_s",3.},{"min_gain_m2",0},{"min_move_gain_m2",.45},{"thermal_move_gain_per_meter_m2",.15},{"thermal_repeated_gain_per_meter_m2",.20},{"thermal_important_inspection_gain",.15},{"thermal_min_direct_gain_per_second",.025},{"min_score",0},{"gain_scale_m2",1}};
 for(auto& [key,value]:c)if(cfg.contains(key.c_str()))value=cfg[key.c_str()].cast<double>();bool v1b=cfg.contains("thermal_centric_mode")&&cfg["thermal_centric_mode"].cast<std::string>()=="v1_b";
 std::map<std::string,double> out;bool important,productive,accepted,topology=false;
 {py::gil_scoped_release release;const auto& s=*e.snapshot;double now=0;for(auto w:weights){int x=int(w[0]),y=int(w[1]);if(s.inside({x,y})&&!e.covered[y*s.size+x])now+=w[2];}now*=s.resolution*s.resolution;
 double future=0;int count=0,r=std::max(1,int(2./s.resolution));
 if(v1b&&s.inside(goal)&&s.occupancy[goal[1]*s.size+goal[0]]==0){for(auto cell:unknown){int x=cell[0],y=cell[1];if(!s.inside(cell)||std::abs(x-goal[0])>r||std::abs(y-goal[1])>r||s.occupancy[y*s.size+x]>=0)continue;bool boundary=false;for(Cell d:std::vector<Cell>{{1,0},{-1,0},{0,1},{0,-1}}){Cell n{x+d[0],y+d[1]};boundary|=s.inside(n)&&s.occupancy[n[1]*s.size+n[0]]==0;}count+=boundary;}
 bool portal=false;for(auto p:portals)portal|=p.usable&&std::hypot(p.cell[0]-goal[0],p.cell[1]-goal[1])*s.resolution<2.;future=std::min(c["future_cap_m2"],count*s.resolution*s.resolution*2.)*(portal?.7:.35);}
 double target=c["target_equivalent_m2"]*raw/(1+raw),expected=now+target+c["future_weight"]*future,repeated=0;
 for(auto cell:cells){Cell x{int(cell[0]),int(cell[1])};if(s.inside(x))repeated+=bool(e.visits[x[1]*s.size+x[0]]);}repeated/=std::max(size_t(1),cells.size());
 double revisit=c["thermal_revisit_penalty"]*std::max(old_revisit,repeated),switch_=v1b&&local&&region!=local&&region!=destination?c["thermal_switch_penalty"]:0;
 double utility=expected/(seconds+c["utility_time_floor_s"])-revisit-switch_;
 if(v1b&&future>c["min_gain_m2"]&&local!=region)for(auto p:portals)if(p.usable&&!p.passed&&std::find(p.rooms.begin(),p.rooms.end(),local)!=p.rooms.end()&&std::find(p.rooms.begin(),p.rooms.end(),region)!=p.rooms.end())for(auto cell:cells)if(std::hypot(cell[0]-p.cell[0],cell[1]-p.cell[1])*s.resolution<=std::max(s.resolution,p.width/2))topology=true;
 double minimum=std::max(c["min_gain_m2"],move?c["min_move_gain_m2"]:c["min_gain_m2"]);if(move)minimum+=c["thermal_move_gain_per_meter_m2"]*path_m+c["thermal_repeated_gain_per_meter_m2"]*path_m*repeated;
 important=raw>=c["thermal_important_inspection_gain"]||topology;double direct=now+target;productive=direct>=minimum&&direct/(seconds+c["utility_time_floor_s"])>=c["thermal_min_direct_gain_per_second"];if(important)productive=expected>=c["min_gain_m2"];accepted=productive&&expected>=c["min_gain_m2"]&&utility>c["min_score"];
 out={{"baseline_score",old_score},{"thermal_gain_now_m2",now},{"future_thermal_value_m2_equivalent",future},{"target_gain_m2_equivalent",target},{"expected_task_gain",expected},{"expected_gain_m2",now},{"known_new_m2",now},{"unknown_expected_m2",0},{"time_seconds",seconds},{"geometry_area_reward",0},{"repeated_path_m",path_m*repeated},{"revisit_cost",revisit},{"task_switch_cost",switch_},{"score",utility},{"efficiency_m2_per_s",expected/(seconds+c["utility_time_floor_s"])},{"gain",now/(now+c["gain_scale_m2"])},{"minimum_direct_gain_m2",minimum},{"direct_gain_m2",direct}};
 }
 py::dict result=py::cast(out);result["productive_task"]=productive;result["important_task"]=important;result["new_topology_opportunity"]=topology;result["accepted"]=accepted;result["uses_efficiency_gate"]=true;result["productivity_rejection"]=productive?"":"insufficient direct gain for travel/time";result["coverage_basis"]="thermal_calibrated_known_free_quality_union";return result;
 })
 .def("next_gain",[](Engine& e,const std::vector<std::array<double,3>>& first,const std::vector<std::array<double,3>>& second,const std::vector<Cell>& current_unknown,const std::vector<Cell>& next_unknown,const std::vector<double>& terms,double equivalent,double future,double weight){py::gil_scoped_release release;return next_gain(first,second,current_unknown,next_unknown,terms,e.covered,e.snapshot->size,e.snapshot->resolution,equivalent,future,weight);})
 .def("predict_batch",&Engine::batch,py::call_guard<py::gil_scoped_release>());

 m.def("astar",[](Cell a,Cell b,py::array_t<uint8_t,py::array::c_style|py::array::forcecast> safe){if(safe.ndim()!=2||safe.shape(0)!=safe.shape(1))throw std::invalid_argument("square safety mask");std::vector<uint8_t> data(safe.data(),safe.data()+safe.size());int n=safe.shape(0);py::gil_scoped_release release;return astar(a,b,data,n);});
}
