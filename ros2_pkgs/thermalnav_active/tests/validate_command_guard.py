#!/usr/bin/env python3
"""Isolated ROS test topics only. Never connects to a robot/simulator cmd_vel."""
import time,json,subprocess,signal,sys,argparse,os
from pathlib import Path
import rclpy
from geometry_msgs.msg import Twist,TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser();parser.add_argument('--with-nbv-load',action='store_true');parser.add_argument('--output',type=Path,default=ROOT/'log/nbv_cpp/command_guard_test.json');args=parser.parse_args();load=None
args.output.parent.mkdir(parents=True,exist_ok=True)
if args.with_nbv_load:
 code="import sys,time;sys.path.insert(0,sys.argv[1]);from profile_nbv_core import fixture,ROOT;end=time.monotonic()+12;count=0\nwhile time.monotonic()<end:\n p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final'/('frame_%03d.npz'%(count%3)),'cpp',4);p.plan(g,pose,views,radius=g.footprint.inscribed);count+=1\nprint('actual full NBV solves',count,flush=True)"
 load=subprocess.Popen([sys.executable,'-c',code,str(Path(__file__).parent)],stdout=args.output.with_suffix('.load.log').open('w'),stderr=subprocess.STDOUT)
child=subprocess.Popen([str(ROOT/'install/thermalnav_active/lib/thermalnav_active/thermalnav_command_guard'),'--ros-args','-p','input_topic:=/nbv_guard_test/in','-p','output_topic:=/nbv_guard_test/out','-p','odom_topic:=/nbv_guard_test/odom','-p','scan_topic:=/nbv_guard_test/scan'])
rclpy.init();n=rclpy.create_node('nbv_guard_test');raw=n.create_publisher(TwistStamped,'/nbv_guard_test/in',1);odom=n.create_publisher(Odometry,'/nbv_guard_test/odom',1);scan=n.create_publisher(PointCloud2,'/nbv_guard_test/scan',1);rows=[];sub=n.create_subscription(Twist,'/nbv_guard_test/out',lambda m:rows.append((time.perf_counter(),m.linear.x)),10)
def step(command=None,source_age=0.,upright=True,command_age=0.):
 o=Odometry();o.header.stamp=n.get_clock().now().to_msg();o.header.stamp.sec-=int(source_age);o.pose.pose.orientation.w=1. if upright else 0.;o.pose.pose.orientation.x=0. if upright else 1.;odom.publish(o);cloud=PointCloud2();cloud.header.stamp=o.header.stamp;scan.publish(cloud)
 if command is not None:
  m=TwistStamped();m.header.stamp=rclpy.time.Time(nanoseconds=n.get_clock().now().nanoseconds-int(command_age*1e9)).to_msg();m.twist.linear.x=command;raw.publish(m)
 rclpy.spin_once(n,timeout_sec=.015)
try:
 deadline=time.perf_counter()+3
 while time.perf_counter()<deadline:step(.05)
 assert any(v>.01 for _,v in rows),'guard did not forward a fresh validated test command'
 stopped=time.perf_counter();rows.clear()
 while time.perf_counter()-stopped<.8:step()
 first_zero=next(t for t,v in rows if v==0.)
 delay=first_zero-stopped;assert delay<=.4,delay
 rows.clear();deadline=time.perf_counter()+.6
 while time.perf_counter()<deadline:step(99.)
 assert rows and all(v==0 for _,v in rows),'speed bound bypass'
 for condition in (dict(source_age=10.),dict(upright=False),dict(command_age=1.),dict(command_age=-1.)):
  rows.clear();deadline=time.perf_counter()+.6
  while time.perf_counter()<deadline:step(.05,**condition)
  assert rows and all(v==0 for _,v in rows),'source stamp / attitude safety bypass'
 duplicate=n.create_publisher(Twist,'/nbv_guard_test/out',1);rows.clear();deadline=time.perf_counter()+1.
 while time.perf_counter()<deadline:step(.05)
 assert rows and all(v==0 for _,v in rows),'duplicate command owner bypass'
 if load is not None:assert load.poll() is None,'NBV load finished before safety test'
 result=dict(under_actual_cpp_4T_load=load is not None,stale_source_stopped=True,unsafe_attitude_stopped=True,duplicate_owner_stopped=True,lease_stop_wall_ms=delay*1000,fresh_command=True,expired_command_stopped=True,old_stamp_with_fresh_receipt_stopped=True,future_stamp_stopped=True,invalid_speed_stopped=True,topics='isolated test topics, no robot connection')
 args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
finally:
 child.send_signal(signal.SIGINT);child.wait(timeout=10);n.destroy_node();rclpy.try_shutdown()
 if load is not None:load.wait(timeout=20)
