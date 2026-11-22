#!/usr/bin/env python3
"""Actual simulation acceptance; GT is subscribed by this evaluator only."""
import os,sys,time,json,math,argparse,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
os.environ.update(ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'),FASTDDS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'))
import numpy as np,rclpy,yaml
from tf2_ros import Buffer,TransformListener
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo,PointCloud2,Image
from geometry_msgs.msg import Twist,PoseStamped
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from ros_gz_interfaces.msg import Contacts
from active_node import stamp
p=argparse.ArgumentParser();p.add_argument('mode',choices=['inspect','sensors','motion','rotation','localization','loop']);p.add_argument('--config',type=Path,default=ROOT/'config/robot_scout_mini.yaml');p.add_argument('--seconds',type=float,default=90);p.add_argument('--output',type=Path,default=ROOT/'log/scout_upgrade/validation.json');a=p.parse_args()
with a.config.open() as f:sensor_cfg=yaml.safe_load(f)
sim_model=sensor_cfg['robot'].get('sim_model_name','thermalnav_scout')
if os.environ.get('ROS_DOMAIN_ID')!='186':raise SystemExit('Evaluation motion is restricted to dedicated simulation domain 186')
# Explicitly require the dedicated Docker simulation label before any velocity command.
import subprocess
if subprocess.check_output(['docker','inspect','thermal_dete_explore_sim','--format','{{index .Config.Labels "thermalnav.simulation"}}'],text=True).strip()!='true':raise SystemExit('Not a verified simulation container')
rclpy.init();n=rclpy.create_node('scout_acceptance');tf=Buffer();listener=TransformListener(tf,n);state={};truth={};contacts=[];observations=[];statuses=[];infos=[];clouds=[]
def save(m,k):
 state[k]=m
 if k=='observations':observations.append(json.loads(m.data))
 if k=='status':statuses.append(json.loads(m.data))
 if k=='info':infos.append((stamp(m),m.width,m.height,list(m.k)))
 if k=='cloud':clouds.append(stamp(m))
def gt(m):
 for t in m.transforms:truth[t.child_frame_id]=dict(parent=t.header.frame_id,xyz=[t.transform.translation.x,t.transform.translation.y,t.transform.translation.z],q=[t.transform.rotation.x,t.transform.rotation.y,t.transform.rotation.z,t.transform.rotation.w])
def contact(m):
 if m.contacts:contacts.append(stamp(m))
subs=[n.create_subscription(k,t,lambda m,s=s:save(m,s),qos_profile_sensor_data) for k,t,s in [(Odometry,'/odom','odom'),(Image,'/thermal/image_raw','image'),(CameraInfo,'/thermal/camera_info','info'),(PointCloud2,sensor_cfg['lidar']['topic'],'cloud'),(String,'/thermalnav/thermal/target_observations','observations'),(String,'/thermalnav/active_status','status')]]
subs+=[n.create_subscription(TFMessage,t,gt,qos_profile_sensor_data) for t in ('/evaluation/pose','/evaluation/pose_static','/evaluation/world_pose')];subs+=[n.create_subscription(Contacts,'/sim/chassis_contacts',contact,qos_profile_sensor_data)]
pub=n.create_publisher(Twist,'/cmd_vel',10);goal=n.create_publisher(PoseStamped,'/thermalnav/goal_pose',10)
def spin(sec=.05):rclpy.spin_once(n,timeout_sec=sec)
def wait(predicate,timeout=40):
 end=time.monotonic()+timeout
 while not predicate() and time.monotonic()<end:spin()
 if not predicate():raise RuntimeError('Acceptance wait timed out')
def pose():
 p=state['odom'].pose.pose.position;q=state['odom'].pose.pose.orientation;return np.array([p.x,p.y]),math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def wrap(x):return (x+math.pi)%(2*math.pi)-math.pi
def command(v=0,w=0):m=Twist();m.linear.x=float(v);m.angular.z=float(w);pub.publish(m)
def hold(v,w,duration):
 start=stamp(state['odom'])
 while stamp(state['odom'])-start<duration:command(v,w);spin()
def rotate(angle):
 start=pose()[1];target=wrap(start+angle);begin=stamp(state['odom']);wall=time.monotonic();truth_before=copy.deepcopy(truth.get(sim_model))
 while time.monotonic()-wall<45:
  err=wrap(target-pose()[1]);tw=state['odom'].twist.twist
  command(0,max(-1.4,min(1.4,2*err)));spin()
  if abs(err)<.025 and abs(tw.angular.z)<.04:break
 hold(0,0,.8)
 q0=truth_before['q'] if truth_before else None;q1=truth.get(sim_model,{}).get('q')
 actual_error=None
 if q0 and q1:
  a0=Rotation.from_quat(q0).as_euler('xyz')[2];a1=Rotation.from_quat(q1).as_euler('xyz')[2];actual_error=abs(math.degrees(wrap(a1-a0-angle)))
 return dict(error_deg=abs(math.degrees(wrap(target-pose()[1]))),actual_error_deg=actual_error,seconds=stamp(state['odom'])-begin)
result={}
try:
 wait(lambda:all(k in state for k in ('odom','image','info','cloud')))
 if a.mode=='inspect':
  end=time.monotonic()+4
  while time.monotonic()<end:spin()
  print('TRUTH',json.dumps(truth));print('frames',[(k,state[k].header.frame_id) for k in ('odom','image','info','cloud')]);print('K',state['info'].k)
 elif a.mode=='sensors':
  with a.config.open() as f:cfg=yaml.safe_load(f)
  end=time.monotonic()+5
  while time.monotonic()<end:spin()
  errors={}
  for key in ('lidar','thermal_camera','imu'):
   s=cfg[key];t=tf.lookup_transform(cfg['robot']['base_frame'],s['frame_id'],Time());p=t.transform.translation;q=t.transform.rotation
   measured=truth[sim_model+'/'+s['frame_id']];expected=[s['position'][k] for k in ('x','y','z')];expected_q=Rotation.from_euler('xyz',[s['orientation'][k] for k in ('roll','pitch','yaw')]).as_quat()
   errors[key]=dict(gazebo_position_error=float(np.linalg.norm(np.array(measured['xyz'])-expected)),tf_position_error=float(np.linalg.norm(np.array([p.x,p.y,p.z])-expected)),gazebo_rotation_error=float((Rotation.from_quat(measured['q']).inv()*Rotation.from_quat(expected_q)).magnitude()),tf_rotation_error=float((Rotation.from_quat([q.x,q.y,q.z,q.w]).inv()*Rotation.from_quat(expected_q)).magnitude()))
  t=cfg['thermal_camera'];K=state['info'].k;f=t['width']/(2*math.tan(math.radians(t['horizontal_fov_deg'])/2));opt=tf.lookup_transform(t['frame_id'],t['optical_frame_id'],Time());q=opt.transform.rotation;forward=Rotation.from_quat([q.x,q.y,q.z,q.w]).apply([0,0,1])
  result=dict(mount_errors=errors,actual_width=state['image'].width,actual_height=state['image'].height,intrinsic_focal_error=abs(K[0]-f),optical_forward_in_camera_link=forward.tolist(),pointcloud_frame=state['cloud'].header.frame_id,image_frame=state['image'].header.frame_id)
 elif a.mode=='motion':
  start=pose()[0].copy();begin=stamp(state['odom']);wall=time.monotonic()
  while np.linalg.norm(pose()[0]-start)<4.98 and time.monotonic()-wall<70:
   distance=np.linalg.norm(pose()[0]-start);command(min(.8,max(.10,(5-distance)*.7)),0);spin()
  hold(0,0,1.5);end=pose()[0].copy();t=state['odom'].twist.twist
  result['forward_5m']=dict(distance_m=float(np.linalg.norm(end-start)),stop_speed_mps=float(math.hypot(t.linear.x,t.linear.y)),seconds=stamp(state['odom'])-begin,ground_truth=copy.deepcopy(truth))
  result['rotate_90']=rotate(math.pi/2);result['rotate_180']=rotate(math.pi)
  # Return heading toward wall and test physical contact/stop, no online map involved.
  rotate(wrap(-pose()[1]));before=len(contacts);hold(.5,0,10.)
  hold(0,0,1.);result['collision']=dict(detected=len(contacts)>before,contact_messages=len(contacts)-before,ground_truth=copy.deepcopy(truth))
 elif a.mode=='rotation':
  result['rotate_90']=rotate(math.pi/2);result['rotate_180']=rotate(math.pi)
 elif a.mode=='localization':
  def gather(label,duration=4.):
   before=len(observations);end=time.monotonic()+duration
   while time.monotonic()<end:spin()
   return label,observations[before:]
  scenarios=[gather('initial_oblique')]
  rotate(wrap(math.atan2(2-pose()[0][1],4-pose()[0][0])-pose()[1]));scenarios.append(gather('frontal'))
  hold(.4,0,3.);hold(0,0,1.);scenarios.append(gather('closer'))
  rotate(.25);scenarios.append(gather('changed_angle'))
  # Create an occluder only through the simulator; its pose never enters the estimator.
  sdf='<sdf version="1.7"><model name="evaluation_occluder"><static>true</static><pose>3.3 1.82 .65 0 0 0</pose><link name="body"><collision name="c"><geometry><box><size>.12 .22 1.3</size></box></geometry></collision><visual name="v"><geometry><box><size>.12 .22 1.3</size></box></geometry></visual></link></model></sdf>'
  req='sdf: '+json.dumps(sdf)
  subprocess.run(['docker','exec','-e','IGN_PARTITION=thermalnav_scout_186','thermal_dete_explore_sim','ign','service','-s','/world/default/create','--reqtype','ignition.msgs.EntityFactory','--reptype','ignition.msgs.Boolean','--timeout','3000','--req',req],check=True,stdout=subprocess.DEVNULL)
  scenarios.append(gather('partial_occlusion'))
  result={}
  for label,records in scenarios:
   errors=[];detections=0;bearing=0
   for r in records:
    for o in r['observations']:
     detections+=1
     if o['position'] is not None:
      est=np.array(r['camera_origin'])+np.array(r['camera_rotation'])@o['position'];errors.append(float(np.linalg.norm(est-[4.,2.,.65])))
     else:bearing+=1
   result[label]=dict(frames=len(records),detections=detections,localized=len(errors),bearing_only=bearing,median_error_m=float(np.median(errors)) if errors else None,p95_error_m=float(np.percentile(errors,95)) if errors else None,max_time_delta=max([r['time_delta'] for r in records],default=None))

 else:
  wait(lambda:'status' in state,90);start=stamp(state['odom']);wall=time.monotonic()
  while stamp(state['odom'])-start<a.seconds and time.monotonic()-wall<300:spin()
  result=dict(sim_seconds=stamp(state['odom'])-start,status_samples=len(statuses),healthy=statuses[-1].get('healthy') if statuses else False,last_status=statuses[-1] if statuses else {},phases=sorted({s.get('navigation_phase') for s in statuses}),max_geometry_frames=max([s.get('scan_frames',0) for s in statuses],default=0),max_coverage_m2=max([s.get('visual_coverage_m2',0) for s in statuses],default=0),targets_localized=max([sum(t['position'] is not None for t in r['targets']) for r in observations],default=0),contacts=len(contacts))
 if a.mode!='inspect':
  data=json.loads(a.output.read_text()) if a.output.exists() else {};data[a.mode]=result;a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(data,indent=2));print(json.dumps(result,indent=2))
finally:
 command();n.destroy_node();rclpy.try_shutdown()
