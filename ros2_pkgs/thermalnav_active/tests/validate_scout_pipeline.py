#!/usr/bin/env python3
"""One bounded real SCOUT/ROSE2/Target/Event-VLM simulation; no fabricated events."""
import os,sys,json,time,signal,subprocess,shlex,re,argparse,collections,math,hashlib
from pathlib import Path
import numpy as np,yaml,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser();p.add_argument('--mock-vlm',action='store_true');p.add_argument('--gui',action='store_true');p.add_argument('--spawn',help='explicit replay x,y,yaw in simulation');p.add_argument('--seconds',type=float,default=900);p.add_argument('--output',type=Path);p.add_argument('--provider-settings','--private-launcher',dest='private_launcher',type=Path,default=ROOT/'config/vlm_local.sh');p.add_argument('--scene',choices=('small_house','teaching_building'),default='small_house');a=p.parse_args();out=(a.output or ROOT/'log'/(a.scene+'_'+format(a.seconds,'g')+'s')).resolve();out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy()
# Read only literal/default export values as data. Never source or execute this
# local provider settings; never print or persist its credential or a provider body.
if not a.mock_vlm and a.private_launcher.exists():
 for line in a.private_launcher.read_text().splitlines():
  if not line.lstrip().startswith('export '):continue
  try:parts=shlex.split(line.strip()[7:])
  except ValueError:continue
  for item in parts:
   if '=' not in item:continue
   k,v=item.split('=',1)
   if k not in ('DASHSCOPE_API_KEY','VLM_MODEL','VLM_BASE_URL','VLM_API_STYLE'):continue
   match=re.fullmatch(r'\$\{'+re.escape(k)+r':-([^{}]*)\}',v)
   value=env.get(k) or (match.group(1) if match else v if '$' not in v and '`' not in v else '')
   if value:env[k]=value
if not a.mock_vlm and env.get('VLM_MODEL') in (None,'qwen3.8-omni-plus'):env['VLM_MODEL']='qwen3.8-omni-flash'
if not a.mock_vlm and not env.get('DASHSCOPE_API_KEY'):raise SystemExit('Real VLM key unavailable in environment/config/vlm_local.sh; no mock substitution')
world_path=(ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world') if a.scene=='teaching_building' else Path(subprocess.check_output([sys.executable,str(ROOT/'scripts/prepare_small_house.py')],text=True).strip())
env.setdefault('SIM_REAL_TIME_FACTOR','0.6')
truth_people={m.get('name'):list(map(float,m.findtext('pose','0 0 0 0 0 0').split()))[:2] for m in ET.parse(world_path).getroot().findall('./world/model') if m.get('name','').startswith('person_')}
profile=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml')
env.update(ROS_DOMAIN_ID='187',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=profile,FASTDDS_DEFAULT_PROFILES_FILE=profile,THERMALNAV_LOCK_FILE='/tmp/thermalnav_scout_pipeline.lock',THERMALNAV_RUN_DIR=str(out),ROBOT_TYPE='scout_mini',ROBOT_CONFIG_FILE=str(ROOT/'config/robot_scout_mini.yaml'),REGION_SEGMENTATION_BACKEND='rose2',ROSE2_DATA=str(ROOT/'.runtime/rose2_online'),VLM_MAX_REQUESTS='-1',EVENT_VLM_BACKEND=('mock' if a.mock_vlm else 'http'),SMOOTH_NAVIGATION='true',THERMALNAV_IDLE_SECONDS='0',SCOUT_DIAGNOSTICS='true')
for k in ('ACTIVE_WORLD','SCOUT_SPAWN'):env.pop(k,None)
if a.spawn:
 values=[float(v) for v in a.spawn.split(',')]
 if len(values)!=3 or not all(math.isfinite(v) for v in values):raise SystemExit('spawn requires finite x,y,yaw')
 env['SCOUT_SPAWN']=','.join(map(str,values))
for k in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION','FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE'):os.environ[k]=env[k]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
import rclpy
from nav_msgs.msg import Odometry,OccupancyGrid
from sensor_msgs.msg import Image,PointCloud2,JointState
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
from ros_gz_interfaces.msg import Contacts
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from cv_bridge import CvBridge
from bev_debug_node import region_snapshot
rclpy.init();node=rclpy.create_node('scout_pipeline_evaluation');retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL);latest={};counts=collections.Counter();peaks=collections.Counter();states=collections.Counter();progress=[];seen_ids=set();nonfree_max=0;last=None;start_sim=None;last_report=-1e9;wall_start=time.monotonic();next_snapshot=0;checkpoints={};odom_checks=dict(samples=0,max_step_m=0.,max_stamp_gap_s=0.,jumps=[]);previous_odom=None
thresholds=[min(50.,a.seconds*.3),a.seconds*.5,max(0.,a.seconds-15)]
def receive(m,key):
 global last,start_sim,previous_odom
 counts[key]+=1;latest[key]=m
 if key=='status':
  last=json.loads(m.data);states[last.get('state')]+=1
  if start_sim is None and last.get('valid_pair_stamp',-1)>0:start_sim=last['valid_pair_stamp']
  rm=last.get('nbv',{}).get('room_memory',{});seen_ids.update(rm.get('region_status',{}));b=rm.get('segmentation_backend',{})
  peaks['rose2_regions']=max(peaks['rose2_regions'],b.get('regions_from_rose2',0));peaks['rose2_responses']=max(peaks['rose2_responses'],b.get('responses',0))
 if key=='targets':
  packet=json.loads(m.data);ts=packet.get('targets',[]);peaks['targets']=max(peaks['targets'],len(ts));peaks['localized_targets']=max(peaks['localized_targets'],sum(t.get('position') is not None for t in ts));peaks['confirmed_positions']=max(peaks['confirmed_positions'],sum(t.get('localization_state')=='CONFIRMED' for t in ts))
 if key=='odom':
  position=(m.pose.pose.position.x,m.pose.pose.position.y);stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
  if previous_odom is not None:
   distance=math.dist(position,previous_odom[1]);gap=stamp-previous_odom[0]
   odom_checks['max_step_m']=max(odom_checks['max_step_m'],distance);odom_checks['max_stamp_gap_s']=max(odom_checks['max_stamp_gap_s'],gap)
   if distance>1. or gap<0.:odom_checks['jumps'].append(dict(stamp=stamp,gap_s=gap,step_m=distance,previous_xy=previous_odom[1],xy=position))
  previous_odom=(stamp,position);odom_checks['samples']+=1
 if key=='contacts' and m.contacts:counts['contact_messages']+=1
subscriptions=[]
for typ,topic,key,q in [(Odometry,'/odom','odom',100),(String,'/thermalnav/active_status','status',retained),(String,'/thermalnav/thermal/targets','targets',10),(OccupancyGrid,'/thermalnav/bev','map',retained),(OccupancyGrid,'/thermalnav/camera_bev','camera_map',retained),(OccupancyGrid,'/thermalnav/visual_coverage','planner_coverage',retained),(MarkerArray,'/thermalnav/room_debug','regions',retained),(Image,'/thermalnav/lidar_bev_debug','geo_image',retained),(Image,'/thermalnav/thermal_bev_debug','thermal_image',retained),(Image,'/thermal/gray','thermal_camera',qos_profile_sensor_data),(JointState,'/joint_states','joint_states',qos_profile_sensor_data),(PointCloud2,'/livox/lidar','cloud',qos_profile_sensor_data),(Contacts,'/sim/chassis_contacts','contacts',qos_profile_sensor_data)]:subscriptions.append(node.create_subscription(typ,topic,lambda m,k=key:receive(m,k),q))
robot_hash=hashlib.sha256((ROOT/'config/robot_scout_mini.yaml').read_bytes()).hexdigest();control_hash=hashlib.sha256((ROOT/'ros2_pkgs/thermalnav_active/scripts/path_navigation.py').read_bytes()).hexdigest()
stream=(out/'launcher.log').open('w');child=subprocess.Popen(['bash',str(ROOT/'start_target_region_vlm.sh'),('--gui' if a.gui else '--headless'),'--scene',a.scene,'--console','events'],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
stop_requested=False
def stop(*_):
 global stop_requested
 stop_requested=True
signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
def snapshot(index):
 global nonfree_max
 if 'map' not in latest or 'regions' not in latest:return
 g=latest['map'];markers=latest['regions'].markers
 if markers and abs((markers[0].header.stamp.sec+markers[0].header.stamp.nanosec*1e-9)-(g.header.stamp.sec+g.header.stamp.nanosec*1e-9))>.001:return False
 occ=np.asarray(g.data,np.int8).reshape(g.info.height,g.info.width);labels,portals,_=region_snapshot(g,markers)
 extra={}
 if last and last.get('near_field_model',{}).get('enabled'):
  extra['thermal_model_json']=json.dumps(last['near_field_model'])
 if 'planner_coverage' in latest:
  coverage=latest['planner_coverage']
  if coverage.info.width==g.info.width and coverage.info.height==g.info.height and abs(coverage.info.resolution-g.info.resolution)<1e-9 and coverage.header.frame_id==g.header.frame_id and coverage.info.origin.position.x==g.info.origin.position.x and coverage.info.origin.position.y==g.info.origin.position.y:
   extra['planner_covered']=np.asarray(coverage.data,np.int8).reshape(occ.shape)==100
   extra['planner_covered_stamp']=coverage.header.stamp.sec+coverage.header.stamp.nanosec*1e-9
 if 'camera_map' in latest:
  observation=latest['camera_map']
  if (observation.info.width,observation.info.height,observation.info.resolution,observation.info.origin.position.x,observation.info.origin.position.y,observation.header.frame_id)==(g.info.width,g.info.height,g.info.resolution,g.info.origin.position.x,g.info.origin.position.y,g.header.frame_id):
   extra['thermal_observation']=np.asarray(observation.data,np.int8).reshape(occ.shape);extra['thermal_observation_stamp']=observation.header.stamp.sec+observation.header.stamp.nanosec*1e-9
 np.savez_compressed(out/('frame_%03d.npz'%index),occ=occ,labels=labels,resolution=g.info.resolution,origin=[g.info.origin.position.x,g.info.origin.position.y],frame_id=g.header.frame_id,stamp=g.header.stamp.sec+g.header.stamp.nanosec*1e-9,**extra)
 nonfree_max=max(nonfree_max,int(np.count_nonzero(labels[occ!=0])));return True
try:
 while not stop_requested and time.monotonic()-wall_start<max(240,a.seconds*3):
  rclpy.spin_once(node,timeout_sec=.1)
  if child.poll() is not None:break
  if not last or start_sim is None:continue
  elapsed=max(0.,last.get('valid_pair_stamp',start_sim)-start_sim)
  rm=last.get('nbv',{}).get('room_memory',{});vlm=rm.get('event_vlm',{});backend=rm.get('segmentation_backend',{})
  if elapsed-last_report>=60 or last_report<0:
   row=dict(sim_s=round(elapsed,1),state=last.get('state'),travel_m=round(last.get('travel_m',0),2),completed_moves=last.get('move_completed'),coverage_m2=last.get('visual_coverage_m2'),rose2=backend.get('source'),rose2_regions=backend.get('regions_from_rose2'),vlm_requests=vlm.get('requests',0),vlm_valid=vlm.get('valid',0),vlm_error=vlm.get('provider_error'))
   progress.append(row);print(json.dumps(row),flush=True);last_report=elapsed
  if next_snapshot<len(thresholds) and elapsed>=thresholds[next_snapshot]:
   if snapshot(next_snapshot):next_snapshot+=1
  if elapsed>=120. and '120s' not in checkpoints:
   checkpoints['120s']=dict(sim_s=elapsed,travel_m=last.get('travel_m'),coverage_m2=last.get('visual_coverage_m2'),move_completed=last.get('move_completed'),look_completed=last.get('look_completed'),nav_failures=last.get('nav_failures'),execution_metrics=last.get('execution_metrics'),pending_targets=rm.get('pending_targets'),inspection_task_states=rm.get('inspection_task_states'),stable_tracking=rm.get('stable_tracking'))
  if elapsed>=a.seconds:break
finally:
 try:os.killpg(child.pid,signal.SIGINT)
 except ProcessLookupError:pass
 try:child.wait(timeout=25)
 except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=12)
 stream.close();last=last or {};rm=last.get('nbv',{}).get('room_memory',{});vlm=rm.get('event_vlm',{});backend=rm.get('segmentation_backend',{})
 elapsed=max(0.,last.get('valid_pair_stamp',start_sim or 0)-(start_sim or 0));wall=time.monotonic()-wall_start
 metrics={k:last.get(k) for k in ('healthy','last_fault','state','travel_m','MOVE','LOOK','move_completed','look_completed','nav_failures','visual_coverage_m2','transit_new_m2','region_switches','execution_metrics','observation_modality','odometry_source','smooth_navigation','callback_timing','geometry','mapping_max_range_m','near_field_model')}
 initial_scan=last.get('initial_scan',{'enabled':False})
 if (out/'actions.initial_scan.json').exists():initial_scan=json.loads((out/'actions.initial_scan.json').read_text())
 results=dict(initial_scan=initial_scan,odometry_observer=odom_checks,thermal_centric_mode=env.get('THERMAL_CENTRIC_MODE','baseline'),gazebo_random_seed_controlled=False,thermal_centric_source_sha256=hashlib.sha256((ROOT/'ros2_pkgs/thermalnav_active/scripts/thermal_centric.py').read_bytes()).hexdigest(),spawn_override=a.spawn,checkpoints=checkpoints,efficiency_fix_enabled=env.get('EFFICIENCY_FIX','true').lower()=='true',robot_config_sha256=robot_hash,control_source_sha256=control_hash,requested_sim_seconds=a.seconds,actual_sim_seconds=elapsed,wall_seconds=wall,real_time_factor=elapsed/max(1,wall),scene=a.scene,sensor_model='Generic GPU LiDAR approximation with MID360 FOV, not non-repetitive pattern',vlm_model=env.get('VLM_MODEL'),requested_real_time_factor=float(env.get('SIM_REAL_TIME_FACTOR','1.0')),request_limit=-1,vlm_backend=('mock' if a.mock_vlm else 'http'),counts=dict(counts),peaks=dict(peaks),states=dict(states),metrics=metrics,region_ids_seen=sorted(seen_ids),region_status=rm.get('region_status'),inspection_task_states=rm.get('inspection_task_states'),pending_targets=rm.get('pending_targets'),historical_target_records=rm.get('historical_target_records'),stable_tracking=rm.get('stable_tracking'),shadow_decisions=rm.get('shadow_decisions'),multimodal_context_error=rm.get('multimodal_context_error'),rose2=backend,event_vlm=vlm,progress=progress,region_nonfree_cells_in_saved_views=nonfree_max)
 bridge=CvBridge()
 for key in ('geo_image','thermal_image','thermal_camera'):
  if key in latest:
   import cv2
   im=bridge.imgmsg_to_cv2(latest[key],desired_encoding='bgr8');cv2.imwrite(str(out/(key+'.png')),im)
 target_errors=[]
 if 'targets' in latest:
  for target in json.loads(latest['targets'].data).get('targets',[]):
   if target.get('position') is None:continue
   distances={name:float(np.linalg.norm(np.asarray(target['position'][:2])-xy)) for name,xy in truth_people.items()}
   if distances:
    name=min(distances,key=distances.get);target_errors.append(dict(target_id=target.get('target_id',target.get('id')),nearest_truth=name,xy_error_m=distances[name]))
 results['evaluation_only_nearest_person_xy']=target_errors
 results['checks']=dict(duration_completed=elapsed>=a.seconds,actual_moves=last.get('move_completed',0)>=3,actual_observation=last.get('execution_metrics',{}).get('verified_observations',0)>0,localized_targets=peaks['localized_targets']>0,rose2_active=peaks['rose2_regions']>0 and peaks['rose2_responses']>1,real_vlm_called=not a.mock_vlm and vlm.get('requests',0)>0,real_vlm_valid=not a.mock_vlm and vlm.get('valid',0)>0,no_navigation_failures=last.get('nav_failures',0)==0,no_chassis_contact=counts['contact_messages']==0,thermal_history_received=counts['camera_map']>0,region_free_mask=nonfree_max==0)
 results['checks']['initial_scan_ok']=not initial_scan.get('enabled',False) or ((initial_scan.get('state')=='DONE' and initial_scan.get('starts')==1) or (initial_scan.get('state','').startswith('SKIPPED_') and initial_scan.get('starts')==0))
 (out/'summary.json').write_text(json.dumps(results,indent=2));print('PIPELINE_RESULT '+json.dumps(dict(checks=results['checks'],metrics=metrics,rose2=backend,vlm=vlm)),flush=True)
 node.destroy_node();rclpy.try_shutdown()
