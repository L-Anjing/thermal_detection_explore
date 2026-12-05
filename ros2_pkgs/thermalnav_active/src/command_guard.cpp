// Independent, fail-closed command lease. Upstream footprint/rollout gates stay mandatory.
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>
#include <mutex>
#include <chrono>
#include <cmath>
using Steady=std::chrono::steady_clock;
class Guard:public rclcpp::Node{
 std::mutex mutex_;geometry_msgs::msg::Twist command_;Steady::time_point received_{},odom_{},scan_{};rclcpp::Time command_stamp_{0,0,RCL_ROS_TIME},odom_stamp_{0,0,RCL_ROS_TIME},scan_stamp_{0,0,RCL_ROS_TIME};bool upright_=false;
 rclcpp::CallbackGroup::SharedPtr sensors_,commands_,safety_;rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr output_;rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_;
 rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr input_;rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;rclcpp::TimerBase::SharedPtr timer_;double lease_,speed_,yaw_;size_t expired_=0;
 public:Guard():Node("thermalnav_command_guard"){
  auto raw=declare_parameter("input_topic","/thermalnav/checked_command");auto destination=declare_parameter("output_topic","/cmd_vel");auto odom=declare_parameter("odom_topic","/odom");auto lidar=declare_parameter("scan_topic","/livox/lidar");lease_=declare_parameter("lease_seconds",.3);speed_=declare_parameter("max_speed",1.2);yaw_=declare_parameter("max_yaw_rate",1.5);
  sensors_=create_callback_group(rclcpp::CallbackGroupType::Reentrant);commands_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);safety_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  output_=create_publisher<geometry_msgs::msg::Twist>(destination,1);status_=create_publisher<std_msgs::msg::String>("/thermalnav/command_guard_status",1);
  rclcpp::SubscriptionOptions cmd_options;cmd_options.callback_group=commands_;rclcpp::SubscriptionOptions sensor_options;sensor_options.callback_group=sensors_;
  input_=create_subscription<geometry_msgs::msg::TwistStamped>(raw,1,[this](geometry_msgs::msg::TwistStamped::SharedPtr msg){std::lock_guard<std::mutex> lock(mutex_);command_=msg->twist;command_stamp_=rclcpp::Time(msg->header.stamp,RCL_ROS_TIME);received_=Steady::now();},cmd_options);
  odom_sub_=create_subscription<nav_msgs::msg::Odometry>(odom,rclcpp::SensorDataQoS(),[this](nav_msgs::msg::Odometry::SharedPtr msg){std::lock_guard<std::mutex> lock(mutex_);odom_=Steady::now();odom_stamp_=rclcpp::Time(msg->header.stamp,RCL_ROS_TIME);auto q=msg->pose.pose.orientation;upright_=std::isfinite(q.x)&&std::isfinite(q.y)&&std::isfinite(q.z)&&std::isfinite(q.w)&&(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)>.9&&(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)<1.1&&1-2*(q.x*q.x+q.y*q.y)>=.8;},sensor_options);
  scan_sub_=create_subscription<sensor_msgs::msg::PointCloud2>(lidar,rclcpp::SensorDataQoS(),[this](sensor_msgs::msg::PointCloud2::SharedPtr msg){std::lock_guard<std::mutex> lock(mutex_);scan_=Steady::now();scan_stamp_=rclcpp::Time(msg->header.stamp,RCL_ROS_TIME);},sensor_options);
  timer_=create_wall_timer(std::chrono::milliseconds(25),[this]{publish_safe();},safety_);
 }
 void publish_safe(){auto wall=Steady::now();geometry_msgs::msg::Twist result;bool valid;std::string reason;double age,wall_age;
  {std::lock_guard<std::mutex> lock(mutex_);age=(now()-command_stamp_).seconds();wall_age=std::chrono::duration<double>(wall-received_).count();
   if(wall_age>lease_||age>lease_)reason="command_expired";
   else if(age<0)reason="command_clock_ahead";
   else if(std::chrono::duration<double>(wall-odom_).count()>1.||std::abs((now()-odom_stamp_).seconds())>1.)reason="odometry_stale";
   else if(std::chrono::duration<double>(wall-scan_).count()>2.||std::abs((now()-scan_stamp_).seconds())>2.)reason="lidar_stale";
   else if(!upright_)reason="unsafe_attitude";
   else if(!std::isfinite(command_.linear.x)||!std::isfinite(command_.angular.z)||std::abs(command_.linear.x)>speed_+1e-9||std::abs(command_.angular.z)>yaw_+1e-9)reason="invalid_command";
   valid=reason.empty();
   if(valid){result.linear.x=command_.linear.x;result.angular.z=command_.angular.z;}else expired_++;}
  // Multiple final command owners cause a stop, never arbitration by last writer.
  if(output_->get_subscription_count()&&count_publishers(output_->get_topic_name())>1){valid=false;reason="multiple_owners";result=geometry_msgs::msg::Twist();}
  output_->publish(result);
  if(status_->get_subscription_count()){std_msgs::msg::String s;s.data=std::string("{\"valid\":")+(valid?"true":"false")+",\"stopped_ticks\":"+std::to_string(expired_)+",\"reason\":\""+reason+"\",\"command_ros_age_s\":"+std::to_string(age)+",\"command_wall_age_s\":"+std::to_string(wall_age)+"}";status_->publish(s);}
 }
};
int main(int argc,char** argv){rclcpp::init(argc,argv);auto node=std::make_shared<Guard>();rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(),3);executor.add_node(node);executor.spin();rclcpp::shutdown();return 0;}
