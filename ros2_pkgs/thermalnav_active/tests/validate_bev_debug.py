#!/usr/bin/env python3
"""ROS image topic + optional RViz validation from one frozen real Geometry BEV. No motion."""
import os,sys,json,time,copy,subprocess,argparse
from pathlib import Path
import numpy as np,yaml
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
os.environ.update(ROS_DOMAIN_ID='198',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'),FASTDDS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'))
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from sensor_msgs.msg import Image
from nav_msgs.msg import OccupancyGrid,Path as ROSPath
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import MarkerArray
from active_core import Grid
from region_markers import region_markers
from bev_debug_node import BEVDebug
from cv_bridge import CvBridge
from types import SimpleNamespace as S
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'log/rose2_initial');p.add_argument('--rviz',action='store_true');a=p.parse_args();folder=a.data/'inputs/frame_005';meta=json.loads((folder/'metadata.json').read_text());data=np.load(folder/'snapshot.npz');occ=data['occ'];labels=data['current_labels'].copy();covered=data['covered'].copy();original=[v.copy() for v in (occ,labels,covered)]
rclpy.init();fixture=Node('bev_debug_fixture');debug=BEVDebug();ex=SingleThreadedExecutor();ex.add_node(fixture);ex.add_node(debug);retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
map_pub=fixture.create_publisher(OccupancyGrid,'/thermalnav/bev',retained);coverage_pub=fixture.create_publisher(OccupancyGrid,'/thermalnav/camera_bev',retained);region_pub=fixture.create_publisher(MarkerArray,'/thermalnav/room_debug',retained);got={};subs=[]
for key,topic in [('raw','/thermalnav/lidar_bev_raw_debug'),('geometry','/thermalnav/lidar_bev_debug'),('thermal','/thermalnav/thermal_bev_debug')]:subs.append(fixture.create_subscription(Image,topic,lambda m,k=key:got.__setitem__(k,m),retained))
received_coverage=[];subs.append(fixture.create_subscription(MarkerArray,'/thermalnav/thermal_coverage_markers',lambda m:received_coverage.append(m),retained))
trajectory_pub=fixture.create_publisher(ROSPath,'/thermalnav/trajectory',retained);plan_pub=fixture.create_publisher(ROSPath,'/thermalnav/path',retained);camera_pub=fixture.create_publisher(Image,'/thermalnav/thermal/tracks_image',qos_profile_sensor_data)
bridge=CvBridge()
import cv2
camera=cv2.imread(str(ROOT/'log/scout_900/thermal_camera.png'),cv2.IMREAD_GRAYSCALE)
if camera is None:camera=np.zeros((240,320),np.uint8)
g=Grid(meta['resolution'],occ.shape[0]);g.origin=meta['origin'][0];g.log[:]=np.where(occ==0,-3.,np.where(occ==100,3.,0.))
def publish():
 m=OccupancyGrid();m.header.frame_id='odom';m.header.stamp=fixture.get_clock().now().to_msg();m.info.resolution=g.res;m.info.width=m.info.height=g.size;m.info.origin.position.x=m.info.origin.position.y=g.origin;m.info.origin.position.z=g.floor+.035;m.info.origin.orientation.w=1.;m.data=occ.ravel().tolist();map_pub.publish(m)
 c=copy.deepcopy(m);c.data=np.where(covered,0,-1).astype(np.int8).ravel().tolist();coverage_pub.publish(c)
 ids=np.unique(labels[labels>0]);topology=S(labels=labels,rooms={int(k):dict(room_id=f'T{k:04d}') for k in ids},portals=meta.get('current_portals',[]),at=lambda cell:int(labels[cell[1],cell[0]]));manager=S(topology=topology,memory={},physical_region=int(ids[0]) if len(ids) else 0)
 region_pub.publish(region_markers(g,manager,m.header.stamp))
 # Display-only fixture paths, isolated from all navigation/control domains.
 for publisher,cells in ((trajectory_pub,[(g.size//2-8,g.size//2),(g.size//2,g.size//2)]),(plan_pub,[(g.size//2,g.size//2),(g.size//2+8,g.size//2+6)])):
  route=ROSPath();route.header=m.header
  for cell in cells:
   pose=PoseStamped();pose.header=m.header;pose.pose.orientation.w=1.;pose.pose.position.x,pose.pose.position.y=g.world(cell);pose.pose.position.z=.14;route.poses.append(pose)
  publisher.publish(route)
 image=bridge.cv2_to_imgmsg(camera,'mono8');image.header=m.header;camera_pub.publish(image)
timer=fixture.create_timer(.4,publish);publish();rviz=None;stream=None

def collect(seconds=2.5):
 end=time.monotonic()+seconds
 while time.monotonic()<end:ex.spin_once(timeout_sec=.05)
 if len(got)!=3 or not received_coverage:raise AssertionError('Raw/segmented/thermal images and coverage markers must all arrive')
 return {k:bytes(v.data) for k,v in got.items()}
try:
 before=collect(3.);output=a.data;output.mkdir(parents=True,exist_ok=True)
 if a.rviz:
  cfg=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/pipeline.rviz').read_text())
  for display in cfg['Visualization Manager']['Displays']:
   if display['Class']=='rviz_default_plugins/RobotModel':display['Enabled']=False # no robot in this frozen-map fixture
  cfg['Window Geometry'].update(Width=1600,Height=1000);directory=Path('/tmp/thermalnav_rviz_validation');directory.mkdir(exist_ok=True);temp=directory/'pipeline_fixture.rviz';temp.write_text(yaml.safe_dump(cfg,sort_keys=False));stream=(directory/'rviz.log').open('w');rviz=subprocess.Popen(['rviz2','-d',str(temp)],stdout=stream,stderr=subprocess.STDOUT)
  collect(8.)
  if rviz.poll() is not None:raise AssertionError('RViz exited during display validation')
  from PyQt5.QtWidgets import QApplication
  app=QApplication([])
  import re
  windows=subprocess.check_output(['xwininfo','-root','-tree'],text=True);match=re.search(r'(0x[0-9a-f]+) "[^\n"]*pipeline_fixture\.rviz[^\n"]*"',windows)
  if not match:raise AssertionError('Unified RViz window not found')
  app.primaryScreen().grabWindow(int(match.group(1),16)).save(str(output/'rviz_layers.png'))
 labels[:]=np.where(labels>0,labels+100,0);after_regions=collect()
 covered[:]=False;after_thermal=collect()
 result=dict(raw_geometry_received=True,coverage_markers_received=bool(received_coverage),fixture_paths_only=True,geometry_topic_received=True,thermal_topic_received=True,encoding={k:m.encoding for k,m in got.items()},frame={k:m.header.frame_id for k,m in got.items()},dimensions={k:[m.width,m.height] for k,m in got.items()},geometry_changes_after_region_update=before['geometry']!=after_regions['geometry'],thermal_unchanged_after_region_update=before['thermal']==after_regions['thermal'],geometry_unchanged_after_coverage_update=after_regions['geometry']==after_thermal['geometry'],thermal_changes_after_coverage_update=after_regions['thermal']!=after_thermal['thermal'],source_occupancy_unchanged=np.array_equal(occ,original[0]),rviz_rendered=bool(a.rviz))
 for key in ('geometry_changes_after_region_update','thermal_unchanged_after_region_update','geometry_unchanged_after_coverage_update','thermal_changes_after_coverage_update','source_occupancy_unchanged'):assert result[key],key
 bridge=CvBridge();geometry=bridge.imgmsg_to_cv2(got['geometry'],'rgb8');thermal=bridge.imgmsg_to_cv2(got['thermal'],'rgb8')
 (output/'view_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
finally:
 if rviz:
  rviz.terminate()
  try:rviz.wait(timeout=6)
  except subprocess.TimeoutExpired:rviz.kill();rviz.wait()
 if stream:stream.close()
 ex.remove_node(debug);ex.remove_node(fixture);debug.destroy_node();fixture.destroy_node();rclpy.try_shutdown()
