#!/usr/bin/env python3
"""Match isolated native debug marker output to Python, including epoch guard."""
import sys,time,subprocess,signal,json
from pathlib import Path
import numpy as np
from array import array
import rclpy
from sensor_msgs.msg import Image
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import MarkerArray
from builtin_interfaces.msg import Time
from rclpy.qos import QoSProfile,DurabilityPolicy
from profile_nbv_core import fixture,ROOT
from region_markers import region_markers
p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz');m=p.room_manager;m.update(g)
rclpy.init();n=rclpy.create_node('region_visual_test');qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
meta=n.create_publisher(MarkerArray,'/thermalnav/region_metadata',qos);labels=n.create_publisher(Image,'/thermalnav/region_labels',qos);maps=n.create_publisher(OccupancyGrid,'/thermalnav/bev',qos);received=[];sub=n.create_subscription(MarkerArray,'/thermalnav/room_debug',lambda x:received.append(x),qos)
child=subprocess.Popen([str(ROOT/'install/thermalnav_active/lib/thermalnav_active/thermalnav_region_visual')])
try:
 stamp=Time(sec=8);expected=region_markers(g,m,stamp);metadata=region_markers(g,m,stamp,geometry=False)
 image=Image();image.header.frame_id='odom';image.header.stamp=Time(sec=9);image.height=image.width=g.size;image.encoding='32SC1';image.step=g.size*4;image.data=array('B',np.where(g.log<=-.8,m.topology.labels,0).astype('<i4').tobytes())
 grid=OccupancyGrid();grid.header=metadata.markers[0].header;grid.info.width=grid.info.height=g.size;grid.info.resolution=g.res;grid.info.origin.position.x=grid.info.origin.position.y=g.origin;grid.info.origin.position.z=g.floor+.035
 end=time.monotonic()+2
 while time.monotonic()<end:meta.publish(metadata);labels.publish(image);maps.publish(grid);rclpy.spin_once(n,timeout_sec=.05)
 assert not received,'mixed epoch render accepted'
 image.header.stamp=stamp;end=time.monotonic()+3
 while not received and time.monotonic()<end:labels.publish(image);rclpy.spin_once(n,timeout_sec=.05)
 assert received,'no native markers'
 actual={(a.ns,a.id):a for a in received[-1].markers};reference={(a.ns,a.id):a for a in expected.markers}
 assert actual.keys()==reference.keys(),(actual.keys()-reference.keys(),reference.keys()-actual.keys())
 def point(p):return tuple(round(v,7) for v in (p.x,p.y,p.z))
 for key,a in reference.items():
  b=actual[key]
  if a.ns=='region_fill':assert set(map(point,a.points))==set(map(point,b.points))
  elif a.ns in ('region_boundary','region_active','region_destination'):
   edges=lambda x:{tuple(sorted((point(p),point(q)))) for p,q in zip(x.points[::2],x.points[1::2])}
   assert edges(a)==edges(b),key
 result=dict(markers=len(actual),geometry_agreement=True,mixed_epoch_rejected=True)
 (ROOT/'log/nbv_cpp/region_visual_test.json').write_text(json.dumps(result));print(json.dumps(result))
finally:child.send_signal(signal.SIGINT);child.wait(timeout=10);n.destroy_node();rclpy.try_shutdown()
