#!/usr/bin/env python3
"""Bounded mainline SCOUT/ROSE2/C++ NBV simulation; no VLM or provider settings are loaded."""
import os,sys,json,time,signal,subprocess,argparse,collections,math,hashlib
from pathlib import Path
import numpy as np,yaml,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser();p.add_argument('--no-vlm',action='store_true',help=argparse.SUPPRESS);p.add_argument('--gui',action='store_true');p.add_argument('--spawn');p.add_argument('--seconds',type=float,default=900);p.add_argument('--output',type=Path);p.add_argument('--scene',choices=('small_house','teaching_building'),default='small_house');p.add_argument('--contact-probe',type=Path);p.add_argument('--world',type=Path);a=p.parse_args();out=(a.output or ROOT/'log'/(a.scene+'_'+format(a.seconds,'g')+'s')).resolve();out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy()
for key,value in dict(NBV_BACKEND='cpp',NBV_CPP_THREADS='4',REGION_ROUTE_MODE='racer_route_v1',THERMAL_CENTRIC_MODE='v1_b').items():env.setdefault(key,value)
world_path=(ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world') if a.scene=='teaching_building' else Path(subprocess.check_output([sys.executable,str(ROOT/'scripts/prepare_small_house.py')],text=True).strip())
if a.world:world_path=a.world.resolve()
env.setdefault('SIM_REAL_TIME_FACTOR','0.6')
truth_people={m.get('name'):list(map(float,m.findtext('pose','0 0 0 0 0 0').split()))[:2] for m in ET.parse(world_path).getroot().findall('./world/model') if m.get('name','').startswith('person_')}
profile=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml')
env.update(ROS_DOMAIN_ID='187',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=profile,FASTDDS_DEFAULT_PROFILES_FILE=profile,THERMALNAV_LOCK_FILE='/tmp/thermalnav_scout_pipeline.lock',THERMALNAV_RUN_DIR=str(out),ROBOT_TYPE='scout_mini',ROBOT_CONFIG_FILE=str(ROOT/'config/robot_scout_mini.yaml'),REGION_SEGMENTATION_BACKEND='rose2',ROSE2_DATA=str(ROOT/'.runtime/rose2_online'),SMOOTH_NAVIGATION='true',THERMALNAV_IDLE_SECONDS='0',SCOUT_DIAGNOSTICS='true')
for k in ('ACTIVE_WORLD','SCOUT_SPAWN'):env.pop(k,None)
if a.world:env['ACTIVE_WORLD']=str(world_path)
if a.spawn:
 values=[float(v) for v in a.spawn.split(',')]
 if len(values)!=3 or not all(math.isfinite(v) for v in values):raise SystemExit('spawn requires finite x,y,yaw')
 env['SCOUT_SPAWN']=','.join(map(str,values))
for k in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION','FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE'):os.environ[k]=env[k]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
import rclpy
from nav_msgs.msg import Odometry,OccupancyGrid
from geometry_msgs.msg import Twist,TwistStamped
from sensor_msgs.msg import Image,PointCloud2,JointState
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
from ros_gz_interfaces.msg import Contacts
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from cv_bridge import CvBridge
from bev_debug_node import region_snapshot
from test_navigation_minimal import body_clearance
from footprint_collision import FootprintGrid,RectFootprint
probe_grid=None;probe_stamp=-1.
rclpy.init();node=rclpy.create_node('scout_pipeline_evaluation');retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL);latest={};counts=collections.Counter();peaks=collections.Counter();states=collections.Counter();progress=[];seen_ids=set();nonfree_max=0;last=None;start_sim=None;last_report=-1e9;wall_start=time.monotonic();next_snapshot=0;checkpoints={};odom_checks=dict(samples=0,max_step_m=0.,max_stamp_gap_s=0.,jumps=[]);previous_odom=None
planning_samples=[];planning_keys=set();pipeline_samples=[];prefetch_events={}
motion_samples=collections.defaultdict(list);last_checked=None
thresholds=[min(50.,a.seconds*.3),a.seconds*.5,max(0.,a.seconds-15)]
def receive(m,key):
 global last,start_sim,previous_odom,last_checked,probe_grid,probe_stamp
 counts[key]+=1;latest[key]=m
 if key=='map':
  if probe_grid is None:
   probe_grid=FootprintGrid(m.info.resolution,m.info.width);probe_grid.footprint=RectFootprint(yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())['robot'])
  probe_grid.origin=m.info.origin.position.x;occ=np.asarray(m.data,np.int8).reshape(m.info.height,m.info.width);probe_grid.log[:]=np.where(occ==0,-3.,np.where(occ==100,3.,0.));probe_stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
 if key in ('checked_command','final_command'):
  twist=m.twist if key=='checked_command' else m
  row=dict(wall=time.monotonic(),v=twist.linear.x,w=twist.angular.z)
  if key=='checked_command':last_checked=row
  motion_samples[key].append(row)
 if key=='guard_status':
  packet=json.loads(m.data);wall=time.monotonic();motion_samples[key].append(dict(wall=wall,valid=packet['valid'],reason=packet.get('reason'),command_ros_age_s=packet.get('command_ros_age_s'),command_wall_age_s=packet.get('command_wall_age_s'),positive_last_command=bool(last_checked and (abs(last_checked['v'])>.02 or abs(last_checked['w'])>.02)),command_wall_age=wall-last_checked['wall'] if last_checked else None))
 if key=='status':
  last=json.loads(m.data);states[last.get('state')]+=1
  if last.get('state')=='MOVE':counts['contact_bridge_present' if node.count_publishers('/sim/chassis_contacts') else 'contact_bridge_missing']+=1
  prefetch=last.get('nbv_prefetch') or {}
  for event in prefetch.get('events',[]):
   if len(prefetch_events)<1024:prefetch_events[event['seq']]=event
  prefetch={k:v for k,v in prefetch.items() if k!='events'} or None
  async_data=last.get('async_nbv') or {};record=async_data.get('last') or {};execution=last.get('execution_metrics') or {}
  key=(record.get('stamp'),record.get('response_wall_ms')) if record else (execution.get('planner_ms'),last.get('MOVE'),last.get('LOOK'))
  if key not in planning_keys and (record or execution.get('planner_ms')):
   planning_keys.add(key);planning_samples.append(dict(stamp=last.get('valid_pair_stamp'),async_result=record,execution=execution))
  pipeline_samples.append(dict(wall=time.monotonic(),stamp=last.get('valid_pair_stamp'),state=last.get('state'),navigation_phase=last.get('navigation_phase'),diagnostic=last.get('diagnostic'),travel_m=last.get('travel_m'),in_flight=async_data.get('in_flight',0),async_kind=async_data.get('kind'),request_wall=async_data.get('request_wall'),geometry_frames=last.get('scan_frames'),geometry=last.get('geometry'),nbv_prefetch=prefetch,python_gc=last.get('python_gc'),motion_input_freshness=last.get('motion_input_freshness'),async_stats=async_data.get('stats',{})))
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
  rows=motion_samples['navigation_odom']
  if not rows or stamp-rows[-1]['stamp']>=.1:
   q=m.pose.pose.orientation;tw=m.twist.twist
   rows.append(dict(stamp=stamp,pose=[*position,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))],v=math.hypot(tw.linear.x,tw.linear.y),w=tw.angular.z,phase=(last or {}).get('navigation_phase'),action_id=(last or {}).get('action_id')))
   if probe_grid is not None and abs(stamp-probe_stamp)<.5:
    rows[-1]['map_body_clearance_m']=body_clearance(probe_grid,rows[-1]['pose'])
    rows[-1]['inflated_footprint_free']=probe_grid.footprint.pose_free(probe_grid,rows[-1]['pose'])


 if key=='contacts' and m.contacts:counts['contact_messages']+=1
subscriptions=[]
for typ,topic,key,q in [(OccupancyGrid,'/thermalnav/executed_evidence','executed_evidence',retained),(OccupancyGrid,'/thermalnav/search_evidence','search_evidence',retained),(OccupancyGrid,'/thermalnav/target_belief','target_belief',retained),(TwistStamped,'/thermalnav/checked_command','checked_command',100),(Twist,'/cmd_vel','final_command',100),(String,'/thermalnav/command_guard_status','guard_status',100),(Odometry,'/odom','odom',100),(String,'/thermalnav/active_status','status',retained),(String,'/thermalnav/thermal/targets','targets',10),(OccupancyGrid,'/thermalnav/bev','map',retained),(OccupancyGrid,'/thermalnav/camera_bev','camera_map',retained),(OccupancyGrid,'/thermalnav/visual_coverage','planner_coverage',retained),(MarkerArray,'/thermalnav/room_debug','regions',retained),(Image,'/thermalnav/region_labels','stable_labels',retained),(Image,'/thermalnav/lidar_bev_debug','geo_image',retained),(Image,'/thermalnav/thermal_bev_debug','thermal_image',retained),(Image,'/thermal/gray','thermal_camera',qos_profile_sensor_data),(JointState,'/joint_states','joint_states',qos_profile_sensor_data),(PointCloud2,'/livox/lidar','cloud',qos_profile_sensor_data),(Contacts,'/sim/chassis_contacts','contacts',qos_profile_sensor_data)]:subscriptions.append(node.create_subscription(typ,topic,lambda m,k=key:receive(m,k),q))
robot_hash=hashlib.sha256((ROOT/'config/robot_scout_mini.yaml').read_bytes()).hexdigest();control_hash=hashlib.sha256((ROOT/'ros2_pkgs/thermalnav_active/scripts/path_navigation.py').read_bytes()).hexdigest()
stream=(out/'launcher.log').open('w');child=subprocess.Popen(['bash',str(ROOT/'start_gazebo.sh'),('--gui' if a.gui else '--headless'),'--scene',a.scene,'--console','events'],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
stop_requested=False
def stop(*_):
 global stop_requested
 stop_requested=True
signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
def snapshot(index):
 global nonfree_max
 if 'map' not in latest or 'regions' not in latest:return
 g=latest['map'];markers=latest['regions'].markers
 image=latest.get('stable_labels')
 if image is None and markers and abs((markers[0].header.stamp.sec+markers[0].header.stamp.nanosec*1e-9)-(g.header.stamp.sec+g.header.stamp.nanosec*1e-9))>.001:return False
 occ=np.asarray(g.data,np.int8).reshape(g.info.height,g.info.width)
 if image is not None:
  image_stamp=image.header.stamp.sec+image.header.stamp.nanosec*1e-9;map_stamp=g.header.stamp.sec+g.header.stamp.nanosec*1e-9
  if image.encoding!='32SC1' or (image.width,image.height)!=(g.info.width,g.info.height) or image.header.frame_id!=g.header.frame_id or abs(image_stamp-map_stamp)>.001:return False
  labels=np.ndarray((image.height,image.width),dtype=('>' if image.is_bigendian else '<')+'i4',buffer=image.data,strides=(image.step,4)).copy()
 else:labels,_,_=region_snapshot(g,markers)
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
  rm=last.get('nbv',{}).get('room_memory',{});backend=rm.get('segmentation_backend',{})
  if elapsed-last_report>=60 or last_report<0:
   row=dict(sim_s=round(elapsed,1),state=last.get('state'),travel_m=round(last.get('travel_m',0),2),completed_moves=last.get('move_completed'),coverage_m2=last.get('visual_coverage_m2'),rose2=backend.get('source'),rose2_regions=backend.get('regions_from_rose2'))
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
 stream.close();last=last or {};rm=last.get('nbv',{}).get('room_memory',{});backend=rm.get('segmentation_backend',{})
 elapsed=max(0.,last.get('valid_pair_stamp',start_sim or 0)-(start_sim or 0));wall=time.monotonic()-wall_start
 metrics={k:last.get(k) for k in ('healthy','last_fault','state','travel_m','MOVE','LOOK','move_completed','look_completed','nav_failures','visual_coverage_m2','transit_new_m2','region_switches','execution_metrics','observation_modality','odometry_source','smooth_navigation','callback_timing','geometry','mapping_max_range_m','near_field_model','latency_percentiles_ms','async_nbv','nbv_prefetch','motion_input_freshness','python_gc','search_belief','hybrid_world')}
 initial_scan=last.get('initial_scan',{'enabled':False})
 if (out/'actions.initial_scan.json').exists():initial_scan=json.loads((out/'actions.initial_scan.json').read_text())
 results=dict(nbv_backend=env.get('NBV_BACKEND','cpp'),nbv_cpp_threads=int(env.get('NBV_CPP_THREADS','4')),region_route_mode=env.get('REGION_ROUTE_MODE'),planning_samples=planning_samples,pipeline_samples=pipeline_samples,initial_scan=initial_scan,odometry_observer=odom_checks,thermal_centric_mode=env.get('THERMAL_CENTRIC_MODE','v1_b'),gazebo_random_seed_controlled=False,thermal_centric_source_sha256=hashlib.sha256((ROOT/'ros2_pkgs/thermalnav_active/scripts/thermal_centric.py').read_bytes()).hexdigest(),spawn_override=a.spawn,checkpoints=checkpoints,efficiency_fix_enabled=env.get('EFFICIENCY_FIX','true').lower()=='true',robot_config_sha256=robot_hash,control_source_sha256=control_hash,requested_sim_seconds=a.seconds,actual_sim_seconds=elapsed,wall_seconds=wall,real_time_factor=elapsed/max(1,wall),scene=a.scene,sensor_model='Generic GPU LiDAR approximation with MID360 FOV, not non-repetitive pattern',requested_real_time_factor=float(env.get('SIM_REAL_TIME_FACTOR','1.0')),counts=dict(counts),peaks=dict(peaks),states=dict(states),metrics=metrics,region_ids_seen=sorted(seen_ids),region_status=rm.get('region_status'),inspection_task_states=rm.get('inspection_task_states'),pending_targets=rm.get('pending_targets'),historical_target_records=rm.get('historical_target_records'),stable_tracking=rm.get('stable_tracking'),rose2=backend,progress=progress,region_nonfree_cells_in_saved_views=nonfree_max)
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
 results['prefetch_events']=list(prefetch_events.values())
 contact_probe=json.loads(a.contact_probe.read_text()) if a.contact_probe else {}
 results['contact_telemetry']=dict(positive_control=contact_probe,bridge_present_moving_status_samples=counts['contact_bridge_present'],bridge_missing_moving_status_samples=counts['contact_bridge_missing'],observed_chassis_contacts=counts['contact_messages'])
 if last.get('search_belief',{}).get('enabled',False):
  search=last.get('search_belief',{});evidence=latest.get('search_evidence');belief=latest.get('target_belief');executed=latest.get('executed_evidence')
  search_checks=dict(enabled=search.get('enabled') is True,shadow=search.get('shadow_mode') is True,
                     updated=search.get('accepted',0)>0,no_error=search.get('error')=='',
                     maps_received=evidence is not None and belief is not None and executed is not None,
                     no_unrequested_negative=(search.get('negative_updates')==0 if not env.get('MOCK_SEARCH_SENSOR_CONFIG') else search.get('mock_enabled') is True))
  if evidence is not None and belief is not None:
   evidence_values=np.asarray(evidence.data);belief_values=np.asarray(belief.data)
   search_checks['evidence_nonzero']=bool(np.any((evidence_values>1)&(evidence_values<=98)))
   search_checks['belief_prior_preserved']=bool(np.all(belief_values[(belief_values>=1)&(belief_values<=98)]==round(1+97*search['cell_prior']))) if search.get('negative_updates',0)==0 else None
   # Display layers have intentionally distinct z offsets.
   search_checks['world_aligned']=(evidence.header.frame_id==belief.header.frame_id=='odom' and
      evidence.info.width==belief.info.width and evidence.info.resolution==belief.info.resolution and
      evidence.info.origin.position.x==belief.info.origin.position.x and evidence.info.origin.position.y==belief.info.origin.position.y)
  if executed is not None and evidence is not None:
   execution_values=np.asarray(executed.data)
   search_checks['executed_evidence_consistent']=bool(np.any((execution_values>1)&(execution_values<=98))) if search.get('executed_views',0)>0 else bool(np.all(execution_values[(execution_values>=1)&(execution_values<=98)]==1))
   search_checks['executed_world_aligned']=(executed.header.frame_id==evidence.header.frame_id and executed.info.width==evidence.info.width and executed.info.resolution==evidence.info.resolution and executed.info.origin.position.x==evidence.info.origin.position.x and executed.info.origin.position.y==evidence.info.origin.position.y)
  results['search_belief_checks']=search_checks
  results['search_belief']=search
 results['nbv_prefetch_variant']=env.get('NBV_PREFETCH_VARIANT','v2') if env.get('NBV_PREFETCH_ENABLED','false')=='true' else 'off'
 (out/'motion_samples.json').write_text(json.dumps(dict(motion_samples),separators=(',',':')))
 results['checks']=dict(duration_completed=elapsed>=a.seconds,actual_moves=last.get('move_completed',0)>=3,actual_observation=last.get('execution_metrics',{}).get('verified_observations',0)>0,localized_targets=peaks['localized_targets']>0,rose2_active=peaks['rose2_regions']>0 and peaks['rose2_responses']>1,no_navigation_failures=last.get('nav_failures',0)==0,no_chassis_contact=(counts['contact_messages']==0 if counts['contacts']>0 else None),thermal_history_received=counts['camera_map']>0,region_free_mask=nonfree_max==0)
 if contact_probe.get('verified') and counts['contact_bridge_present'] and not counts['contact_bridge_missing']:results['checks']['no_chassis_contact']=counts['contact_messages']==0
 results['checks']['vlm_removed']=not node.count_subscribers('/thermalnav/semantic/keyframe') and not node.count_publishers('/thermalnav/semantic/candidates')
 results['checks']['initial_scan_ok']=not initial_scan.get('enabled',False) or ((initial_scan.get('state')=='DONE' and initial_scan.get('starts')==1) or (initial_scan.get('state','').startswith('SKIPPED_') and initial_scan.get('starts')==0))
 (out/'summary.json').write_text(json.dumps(results,indent=2));print('PIPELINE_RESULT '+json.dumps(dict(checks=results['checks'],metrics=metrics,rose2=backend)),flush=True)
 node.destroy_node();rclpy.try_shutdown()
