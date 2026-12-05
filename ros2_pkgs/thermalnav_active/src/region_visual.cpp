// Low priority raster/marker construction in a separate process, never a map writer.
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <map>
#include <mutex>
#include <cstring>
#include <cmath>
using MA=visualization_msgs::msg::MarkerArray;using Marker=visualization_msgs::msg::Marker;
class RegionVisual:public rclcpp::Node{
 std::mutex mutex_;sensor_msgs::msg::Image::ConstSharedPtr labels_;nav_msgs::msg::OccupancyGrid::ConstSharedPtr map_;MA::ConstSharedPtr metadata_;int64_t last_=-1;
 rclcpp::CallbackGroup::SharedPtr input_group_,render_group_;rclcpp::Publisher<MA>::SharedPtr output_;rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;rclcpp::Subscription<MA>::SharedPtr meta_sub_;rclcpp::TimerBase::SharedPtr timer_;
 static int64_t stamp(const builtin_interfaces::msg::Time& t){return int64_t(t.sec)*1000000000+t.nanosec;}
 public:RegionVisual():Node("thermalnav_region_visual"){
  input_group_=create_callback_group(rclcpp::CallbackGroupType::Reentrant);render_group_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);rclcpp::SubscriptionOptions options;options.callback_group=input_group_;auto qos=rclcpp::QoS(1).transient_local();output_=create_publisher<MA>("/thermalnav/room_debug",qos);
  image_sub_=create_subscription<sensor_msgs::msg::Image>("/thermalnav/region_labels",qos,[this](sensor_msgs::msg::Image::ConstSharedPtr m){std::lock_guard<std::mutex> lock(mutex_);labels_=m;},options);
  map_sub_=create_subscription<nav_msgs::msg::OccupancyGrid>("/thermalnav/bev",qos,[this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m){std::lock_guard<std::mutex> lock(mutex_);map_=m;},options);
  meta_sub_=create_subscription<MA>("/thermalnav/region_metadata",qos,[this](MA::ConstSharedPtr m){std::lock_guard<std::mutex> lock(mutex_);metadata_=m;},options);
  timer_=create_wall_timer(std::chrono::milliseconds(50),[this]{render();},render_group_);
 }
 void render(){sensor_msgs::msg::Image::ConstSharedPtr image;nav_msgs::msg::OccupancyGrid::ConstSharedPtr grid;MA::ConstSharedPtr metadata;
  {std::lock_guard<std::mutex> lock(mutex_);image=labels_;grid=map_;metadata=metadata_;}
  if(!image||!grid||!metadata||metadata->markers.empty()||image->encoding!="32SC1"||image->is_bigendian||image->width!=grid->info.width||image->height!=grid->info.height||image->step!=image->width*4||image->data.size()!=size_t(image->height*image->step)||image->header.frame_id!=grid->header.frame_id)return;
  auto epoch=stamp(image->header.stamp);if(epoch==last_||epoch!=stamp(grid->header.stamp)||epoch!=stamp(metadata->markers.front().header.stamp))return;
  last_=epoch;int width=image->width,height=image->height;std::vector<int32_t> labels(width*height);std::memcpy(labels.data(),image->data.data(),image->data.size());size_t total=0;for(auto k:labels)total+=k>0;size_t step=std::max(size_t(1),(total+39999)/40000);double r=grid->info.resolution,ox=grid->info.origin.position.x,oy=grid->info.origin.position.y,z=grid->info.origin.position.z-.035+.14;
  MA out=*metadata;std::map<int,Marker> fill,boundary;std::map<int,size_t> ordinal;
  auto point=[](double x,double y,double z){geometry_msgs::msg::Point p;p.x=x;p.y=y;p.z=z;return p;};
  auto marker=[&](int id,std::string ns,int type,double alpha){Marker m;m.header=image->header;m.id=id;m.ns=ns;m.type=type;m.action=Marker::ADD;m.pose.orientation.w=1;m.lifetime.sec=3;double hue=std::fmod(id*.61803398875,1.),h=hue*6,s=.65,v=.95;int sector=int(h);double f=h-sector,p=v*(1-s),q=v*(1-s*f),t=v*(1-s*(1-f));double colors[6][3]={{v,t,p},{q,v,p},{p,v,t},{p,q,v},{t,p,v},{v,p,q}};m.color.r=colors[sector%6][0];m.color.g=colors[sector%6][1];m.color.b=colors[sector%6][2];m.color.a=alpha;return m;};
  for(int y=0;y<height;y++)for(int x=0;x<width;x++){
   int id=labels[y*width+x];if(id<=0)continue;
   if(!fill.count(id)){fill[id]=marker(id,"region_fill",Marker::CUBE_LIST,.18);fill[id].scale.x=fill[id].scale.y=r*.96;fill[id].scale.z=.012;boundary[id]=marker(id,"region_boundary",Marker::LINE_LIST,.9);boundary[id].scale.x=.025;}
   if(ordinal[id]++%step==0)fill[id].points.push_back(point(ox+(x+.5)*r,oy+(y+.5)*r,z));
   for(auto d:std::vector<std::array<int,2>>{{0,-1},{0,1},{-1,0},{1,0}}){int nx=x+d[0],ny=y+d[1];if(nx>=0&&ny>=0&&nx<width&&ny<height&&labels[ny*width+nx]==id)continue;
    if(d[1]){double py=oy+(y+(d[1]>0))*r;boundary[id].points.push_back(point(ox+x*r,py,z+.025));boundary[id].points.push_back(point(ox+(x+1)*r,py,z+.025));}
    else{double px=ox+(x+(d[0]>0))*r;boundary[id].points.push_back(point(px,oy+y*r,z+.025));boundary[id].points.push_back(point(px,oy+(y+1)*r,z+.025));}
   }
  }
  for(auto& m:out.markers)if(m.ns=="region_active"||m.ns=="region_destination")if(boundary.count(m.id))m.points=boundary[m.id].points;
  for(auto& [id,m]:fill){out.markers.push_back(std::move(m));out.markers.push_back(std::move(boundary[id]));}output_->publish(out);
 }
};
int main(int argc,char** argv){rclcpp::init(argc,argv);auto node=std::make_shared<RegionVisual>();rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(),2);executor.add_node(node);executor.spin();rclcpp::shutdown();return 0;}
