#!/usr/bin/env python3
"""Reproducible isolated DiffDrive simulator acceptance phases."""
import os,sys,time,json,signal,subprocess,argparse
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'log/scout_upgrade';OUT.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('phases',nargs='*',default=['motion','localization','sensors','loop']);a=p.parse_args()
env=os.environ.copy();env.update(ROS_DOMAIN_ID='186',THERMALNAV_LOCK_FILE='/tmp/thermalnav_scout_validation.lock',SCOUT_SPAWN='0,0,0',SCOUT_DIAGNOSTICS='true',ACTIVE_WORLD=str(ROOT/'ros2_pkgs/thermalnav_gazebo/worlds/scout_validation.world'),FASTRTPS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'),FASTDDS_DEFAULT_PROFILES_FILE=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml'),ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
os.environ.update(env)
validator=ROOT/'ros2_pkgs/thermalnav_active/tests/validate_scout_platform.py';procs=[];files=[]
def spawn(name,args,environment=env):
 f=(OUT/(name+'.log')).open('w');files.append(f);p=subprocess.Popen(args,env=environment,stdout=f,stderr=subprocess.STDOUT);procs.append(p);return p

def stop_all():
 for p in reversed(procs):
  if p.poll() is None:p.send_signal(signal.SIGINT)
 for p in reversed(procs):
  try:p.wait(timeout=18)
  except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=8)
 procs.clear()
 for f in files:f.close()
 files.clear()

def boot(name,stage='sensors',config=None,world=None):
 env['THERMALNAV_RUN_DIR']=str(OUT/name);env['ROBOT_CONFIG_FILE']=str(config or ROOT/'config/robot_scout_mini.yaml')
 if world:env['ACTIVE_WORLD']=str(world)
 else:env['ACTIVE_WORLD']=str(ROOT/'ros2_pkgs/thermalnav_gazebo/worlds/scout_validation.world')
 p=spawn(name+'_launcher',['bash',str(ROOT/'start.sh'),'--robot','scout_mini','--headless','--stage',stage]);end=time.monotonic()+120
 while time.monotonic()<end:
  if p.poll() is not None:raise RuntimeError('Simulator exited: '+name)
  if 'READY:' in (OUT/(name+'_launcher.log')).read_text():return
  time.sleep(.2)
 raise RuntimeError('Simulator readiness timeout')

def evaluate(mode,**kwargs):
 args=[sys.executable,str(validator),mode]
 for k,v in kwargs.items():args+=['--'+k,str(v)]
 subprocess.run(args,env=env,check=True,stdout=open(OUT/(mode+'_test.log'),'w'),stderr=subprocess.STDOUT)

def localizer(config=None):
 spawn('localizer',[sys.executable,str(ROOT/'install/thermalnav_active/lib/thermalnav_active/thermal_lidar_node.py'),'--ros-args','-p','use_sim_time:=true','-p','robot_config:='+str(config or ROOT/'config/robot_scout_mini.yaml')])
try:
 for phase in a.phases:
  print('RUNNING',phase,flush=True)
  if phase=='motion':boot('motion');evaluate('motion')
  elif phase=='localization':boot('localization');localizer();evaluate('localization')
  elif phase=='sensors':
   cfg=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text());cfg['lidar']['position']['z']=.52;cfg['lidar'].update(horizontal_samples=96,vertical_samples=4);cfg['thermal_camera']['position']['z']=.48;cfg['thermal_camera']['orientation'].update(pitch=.12,yaw=.2);cfg['thermal_camera'].update(width=400,height=300,horizontal_fov_deg=65.)
   path=OUT/'modified_sensors.yaml';path.write_text(yaml.safe_dump(cfg));boot('sensors',config=path);localizer(path);evaluate('sensors',config=path)
   # Sparse measurements must not manufacture a map position.
   import rclpy
   from std_msgs.msg import String
   from rclpy.qos import qos_profile_sensor_data
   rclpy.init();node=rclpy.create_node('sparse_lidar_acceptance');rows=[];sub=node.create_subscription(String,'/thermalnav/thermal/target_observations',lambda m:rows.append(json.loads(m.data)),qos_profile_sensor_data);end=time.monotonic()+10
   while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
   node.destroy_node();rclpy.shutdown();data=json.loads((OUT/'validation.json').read_text());obs=[o for r in rows for o in r['observations']];data['sparse']=dict(frames=len(rows),detections=len(obs),bearing_only=sum(o['position'] is None for o in obs),localized=sum(o['position'] is not None for o in obs));(OUT/'validation.json').write_text(json.dumps(data,indent=2))
  elif phase=='loop':
   cfg=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml').read_text());cfg.update(region_by_region_enabled=True,event_vlm_enabled=True,event_vlm_backend='mock',smooth_navigation_enabled=False);path=OUT/'target_region.yaml';path.write_text(yaml.safe_dump(cfg));env.update(NBV_MODE='target_aware',TARGET_CONFIG_FILE=str(path));env['SCOUT_SPAWN']='0,-1.5,0'
   boot('loop',stage='exploration',world=ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world');evaluate('loop',seconds=150)
  else:raise ValueError(phase)
  stop_all();print('FINISHED',phase,flush=True)
finally:stop_all()
