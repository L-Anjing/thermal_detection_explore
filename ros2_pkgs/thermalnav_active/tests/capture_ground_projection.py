#!/usr/bin/env python3
"""Capture timestamp-matched current LiDAR scans/TF for offline regression.
Run alongside validate_sim.py in the same isolated ROS_DOMAIN_ID and FastDDS
profile. This subscribes only; it never commands or corrects the robot.
"""
import sys,time,json,argparse
from pathlib import Path
import numpy as np
import rclpy
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer,TransformListener
from sensor_msgs.msg import PointCloud2,Imu
from nav_msgs.msg import Odometry,OccupancyGrid
from std_msgs.msg import String
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_node import cloud_points,rotation,stamp
parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=170.);parser.add_argument('--output',default='/tmp/thermalnav_ground_capture.npz');args=parser.parse_args()
rclpy.init();n=rclpy.create_node('ground_projection_capture');b=Buffer();listener=TransformListener(b,n)
data=[];raw={};od=None;state={};last=0.;pending=[];imu=[];maps=[]
def rs(m):
 raw[round(stamp(m),3)]=cloud_points(m)
 while len(raw)>35:raw.pop(next(iter(raw)))
def reg(m):pending.append(m)
def status(m):state.update(json.loads(m.data))
def odom(m):
 global od
 od=m
n.create_subscription(PointCloud2,'/robot0/lidar_points/points',rs,qos_profile_sensor_data)
n.create_subscription(PointCloud2,'/cloud_registered',reg,qos_profile_sensor_data)
n.create_subscription(String,'/thermalnav/active_status',status,10)
n.create_subscription(Odometry,'/robot0/odom',odom,qos_profile_sensor_data)
n.create_subscription(Imu,'/robot0/imu',lambda m:imu.append((stamp(m),m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z)),qos_profile_sensor_data)
start=time.monotonic()
try:
 while time.monotonic()-start<args.seconds:
  rclpy.spin_once(n,timeout_sec=.02)
  for m in list(pending):
   t=stamp(m)
   if t-last<.45:pending.remove(m);continue
   try:
    tf=b.lookup_transform('odom','robot0/lidar_link',Time.from_msg(m.header.stamp))
    tb=b.lookup_transform('odom','robot0/base',Time.from_msg(m.header.stamp))
    p=tf.transform.translation;R=rotation(tf.transform.rotation);o=np.array([p.x,p.y,p.z])
    bp=tb.transform.translation
    data.append(dict(t=t,points=cloud_points(m),raw=raw.get(round(t,3)),origin=o,R=R,base=np.array([bp.x,bp.y,bp.z]),base_R=rotation(tb.transform.rotation),state=state.copy()))
    last=t;pending.remove(m)
   except Exception:pass
  pending[:]=pending[-30:]
finally:
 np.savez_compressed(args.output,frames=np.array(data,dtype=object),imu=np.array(imu))
 print('CAPTURED',len(data),'raw pairs',sum(d['raw'] is not None for d in data),flush=True)
 n.destroy_node()
 if rclpy.ok():rclpy.shutdown()
