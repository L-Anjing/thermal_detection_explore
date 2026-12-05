#!/usr/bin/env python3
"""Sequential equal-budget A/B using the existing ROS/safety evidence collector."""
import os,sys,json,subprocess,argparse,hashlib,atexit,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
a=argparse.ArgumentParser();a.add_argument('--seconds',type=float,default=360);a.add_argument('--mode',choices=['baseline','racer_route_v1','both'],default='both');a.add_argument('--spawn',default='0,-1.5,0');a.add_argument('--output',type=Path,default=ROOT/'log/racer_route_v1');args=a.parse_args()
OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
watch_env=os.environ.copy();profile=str(ROOT/'ros2_pkgs/thermalnav_active/config/fastdds_udp.xml')
watch_env.update(ROS_DOMAIN_ID='187',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=profile,FASTDDS_DEFAULT_PROFILES_FILE=profile)
watch=subprocess.Popen([sys.executable,str(Path(__file__).with_name('capture_route_status.py')),'--output-root',str(OUT)],env=watch_env)
def stop_watch():
    if watch.poll() is None:
        watch.send_signal(signal.SIGINT);watch.wait(timeout=10)
atexit.register(stop_watch)
for mode in (['baseline','racer_route_v1'] if args.mode=='both' else [args.mode]):
    folder=OUT/mode
    if folder.exists():raise SystemExit('Refusing to overwrite evidence: '+str(folder))
    folder.mkdir()
    env=os.environ.copy();env.update(REGION_ROUTE_MODE=mode,THERMAL_CENTRIC_MODE='v1_b',
        SIM_REAL_TIME_FACTOR='1.0',INITIAL_SCAN='false',SCOUT_RVIZ='false')
    installed=ROOT/'install/thermalnav_active/lib/thermalnav_active'
    manifest=dict(mode=mode,sim_budget_s=args.seconds,spawn=args.spawn,scene='teaching_building',thermal_mode='v1_b',
        initial_scan=False,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in installed.glob('*.py')})
    print('START',mode,'simulation budget',args.seconds,flush=True)
    with (folder/'evaluation.log').open('w') as stream:
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('validate_scout_pipeline.py')),
            '--no-vlm','--scene','teaching_building','--spawn',args.spawn,'--seconds',str(args.seconds),'--output',str(folder)],env=env,stdout=stream,stderr=subprocess.STDOUT)
    manifest['collector_exit']=result.returncode
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('FINISH',mode,'collector exit',result.returncode,flush=True)
    if result.returncode:break
