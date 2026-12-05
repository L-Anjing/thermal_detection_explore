#!/usr/bin/env python3
"""Sequential Gazebo A/B with fixed strategy/settings and owned process cleanup."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser();p.add_argument('--phase',choices=('short','long','native_final'),required=True);args=p.parse_args()
seconds=60 if args.phase=='short' else 180
folder=ROOT/'log/nbv_cpp/closed_loop'/args.phase;folder.mkdir(parents=True,exist_ok=True)
files=[*sorted((ROOT/'ros2_pkgs/thermalnav_active/scripts').glob('*.py')),*sorted((ROOT/'ros2_pkgs/thermalnav_active/src').glob('*.cpp')),ROOT/'config/robot_scout_mini.yaml',ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml',ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml']
manifest=dict(phase=args.phase,sim_seconds=seconds,scene='teaching_building',spawn='0,-1.5,0',real_time_factor=.6,cpu_logical=psutil.cpu_count(),cpu_physical=psutil.cpu_count(logical=False),hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
for backend,threads in ([('cpp',1),('cpp',4)] if args.phase=='native_final' else [('python',1),('cpp',1),('cpp',4)]):
 name=backend+'_'+str(threads)+'T';out=folder/name;out.mkdir(exist_ok=True)
 env=os.environ.copy();env.update(NBV_BACKEND=backend,NBV_CPP_THREADS=str(threads),NBV_ASYNC='false' if backend=='python' else 'true',REGION_ROUTE_MODE='racer_route_v1',SIM_REAL_TIME_FACTOR='.6',ROS_LOG_DIR=str(out/'ros_logs'))
 print('START',args.phase,name,flush=True);rows=[]
 with (out/'evaluation.log').open('w') as log:
  child=subprocess.Popen([sys.executable,str(ROOT/'ros2_pkgs/thermalnav_active/tests/validate_scout_pipeline.py'),'--no-vlm','--scene','teaching_building','--spawn','0,-1.5,0','--seconds',str(seconds),'--output',str(out)],env=env,stdout=log,stderr=subprocess.STDOUT)
  observed=psutil.Process(child.pid);previous={};psutil.cpu_percent(percpu=True)
  while child.poll() is None:
   now=time.monotonic();processes=[]
   try:descendants=[observed,*observed.children(recursive=True)]
   except psutil.NoSuchProcess:descendants=[]
   for proc in descendants:
    try:
     stat=proc.cpu_times();cpu=stat.user+stat.system;old=previous.get(proc.pid);percent=(cpu-old[1])/(now-old[0])*100 if old else None;previous[proc.pid]=(now,cpu)
     processes.append(dict(pid=proc.pid,name=proc.name(),cpu_percent=percent,rss_bytes=proc.memory_info().rss,threads=proc.num_threads()))
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
   rows.append(dict(wall=time.time(),system_cpu_per_core_percent=psutil.cpu_percent(percpu=True),processes=processes));time.sleep(2)
  code=child.wait()
 (out/'resource_samples.json').write_text(json.dumps(rows,separators=(',',':')))
 summary=out/'summary.json'
 if code or not summary.exists():raise SystemExit(f'{name} failed code={code}, see {out}/evaluation.log')
 data=json.loads(summary.read_text());print('DONE',args.phase,name,'sim_s',round(data['actual_sim_seconds'],1),'moves',data['metrics']['move_completed'],'nav_failures',data['metrics']['nav_failures'],'async',data['metrics'].get('async_nbv'),flush=True)
 if not data['checks']['duration_completed']:raise SystemExit(f'{name} incomplete duration; see summary')
