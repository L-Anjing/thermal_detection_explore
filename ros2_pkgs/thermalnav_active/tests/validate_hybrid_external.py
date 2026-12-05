#!/usr/bin/env python3
"""One group per externally reset simulator run; never starts/modifies Isaac.

A–F share start.sh and its unchanged navigation. Simulator layout/seed/reset and
independent contact/truth evaluator belong to the server operator, not planner.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
PROFILES=dict(A=None,B='occupancy',C='visibility',D='thermal',E='belief',F='utility')


def percentile(values):
    return {f'p{q}':float(np.percentile(values,q)) for q in (50,95,99)} if values else 'NOT RUN'


def process_usage(root_pid):
    table={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            raw=path.read_text();fields=raw[raw.rfind(')')+2:].split();table[int(path.parent.name)]=(int(fields[1]),int(fields[11])+int(fields[12]),int(fields[21])*os.sysconf('SC_PAGE_SIZE'))
        except (OSError,ValueError,IndexError):continue
    owned={root_pid}
    for _ in range(12):
        added={pid for pid,(parent,_,_) in table.items() if parent in owned}
        if added<=owned:break
        owned|=added
    return sum(table[p][1] for p in owned if p in table)/os.sysconf('SC_CLK_TCK'),sum(table[p][2] for p in owned if p in table)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=PROFILES,required=True);p.add_argument('--seconds',type=float,default=300);p.add_argument('--output',type=Path,required=True);p.add_argument('--robot-config',type=Path,default=ROOT/'config/robot_scout_mini.yaml');p.add_argument('--layout',required=True,help='operator label: empty/single/multiple plus occlusion and seed');p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    env=os.environ.copy();profile=PROFILES[a.group];env.update(HYBRID_WORLD_ENABLED='true' if profile else 'false',SEARCH_BELIEF_ENABLED='true',DETECTION_SHADOW_ENABLED='false',NBV_PREFETCH_ENABLED='false',HEADLESS='true',THERMALNAV_RUN_DIR=str(a.output.resolve()))
    env.pop('MOCK_SEARCH_SENSOR_CONFIG',None)
    if profile:env['HYBRID_PROFILE']=profile
    else:env.pop('HYBRID_PROFILE',None)
    command=['bash',str(ROOT/'start.sh'),'--simulator','external','--headless','--robot-config',str(a.robot_config.resolve())]
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result=dict(group=a.group,profile=profile or '2d_baseline',git_commit=revision,dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),layout=a.layout,requested_seconds=a.seconds,server_validation='NOT RUN',command=command)
    if a.plan_only:print(json.dumps(result,indent=2));return
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from rosgraph_msgs.msg import Clock
    rclpy.init();node=rclpy.create_node('hybrid_external_evaluation');values=collections.defaultdict(list);counts=collections.Counter();latest={};clock=[None];clock_start=[None];nbv_seen=set();map_seen=set();contact_seen=[False];guard_previous=[None]
    def status(m):
        try:s=json.loads(m.data)
        except ValueError:return
        latest.clear();latest.update(s);h=s.get('hybrid_world',{});version=h.get('snapshot_index',h.get('version'))
        if version is not None and version not in map_seen:
            map_seen.add(version)
            for key in ('occupancy_ms','support_ms','thermal_and_visibility_ms','thermal_ms','visibility_ms','belief_ms','allocated_bytes','observed_voxels','blocks'): 
                if isinstance(h.get(key),(int,float)):values[key].append(h[key])
            observation=h.get('last_observation',{})
            if isinstance(observation.get('visibility_ms'),(int,float)):values['visibility_ms'].append(observation['visibility_ms'])
            counts.update('belief_'+v for v in h.get('outcomes',[]))
        record=s.get('async_nbv',{}).get('last',{});key=(record.get('stamp'),record.get('solver_wall_ms'))
        if key not in nbv_seen and record:
            nbv_seen.add(key)
            if isinstance(record.get('solver_wall_ms'),(int,float)):values['nbv_ms'].append(record['solver_wall_ms'])
        shadow=s.get('nbv',{}).get('hybrid_shadow',{})
        if shadow:result['last_shadow']=shadow
    def guard(m):
        try:
            s=json.loads(m.data)
            if not s.get('valid'):counts['guard_stopped_status_samples_'+str(s.get('reason'))]+=1
            if s.get('reason')=='command_expired' and guard_previous[0]!='command_expired':counts['lease_expiry_episodes']+=1
            guard_previous[0]=s.get('reason');result['guard_stopped_ticks']=s.get('stopped_ticks')
        except ValueError:pass
    def detection(m):
        try:counts['detection_'+str(json.loads(m.data).get('status'))]+=1
        except ValueError:counts['invalid_detection_packet']+=1
    def contact(m):
        # Independent evaluator publishes contact events only; no target truth
        # is subscribed or passed to the algorithm by this harness.
        contact_seen[0]=True
        try:counts['contacts']+=int(json.loads(m.data).get('contacts',0))
        except (ValueError,TypeError):counts['invalid_contact_telemetry']+=1
    def tick(m):
        clock[0]=m.clock.sec+m.clock.nanosec*1e-9
        if clock_start[0] is None and latest:clock_start[0]=clock[0]
    subs=[node.create_subscription(String,'/thermalnav/active_status',status,10),node.create_subscription(String,'/thermalnav/command_guard_status',guard,10),node.create_subscription(String,'/thermalnav/search/observations',detection,10),node.create_subscription(String,'/thermalnav/evaluation/contact_telemetry',contact,10),node.create_subscription(Clock,'/clock',tick,qos_profile_sensor_data)]
    a.output.mkdir(parents=True,exist_ok=True);stream=(a.output/'launcher.log').open('w');proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);start=time.monotonic();last_usage=None;next_sample=0;run_wall=None;error=None
    try:
        while time.monotonic()-start<max(180.,a.seconds*10+180):
            rclpy.spin_once(node,timeout_sec=.1)
            if proc.poll() is not None:raise RuntimeError('launcher exited: '+str(proc.returncode))
            elapsed=0 if clock_start[0] is None else clock[0]-clock_start[0]
            if clock_start[0] is not None and run_wall is None:run_wall=time.monotonic()
            if elapsed>=a.seconds:break
            if time.monotonic()>=next_sample:
                now=time.monotonic();cpu,ram=process_usage(proc.pid);values['algorithm_tree_ram_bytes'].append(ram)
                if last_usage:values['algorithm_cpu_cores'].append(max(0.,cpu-last_usage[0])/(now-last_usage[1]))
                last_usage=(cpu,now);next_sample=now+5
                try:
                    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=3)
                    result['gpu_device_samples']=result.get('gpu_device_samples',[])+[gpu.strip()]
                except (OSError,subprocess.SubprocessError):result['gpu_device_status']='NOT RUN / nvidia-smi unavailable'
        else:raise RuntimeError('wall timeout or stalled /clock')
        result['server_validation']='COMPLETED / inspect module metrics and independent evaluator before acceptance'
    except (Exception,KeyboardInterrupt) as e:error=str(e);result['server_validation']='INCOMPLETE'
    finally:
        try:os.killpg(proc.pid,signal.SIGINT);proc.wait(timeout=40)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        except ProcessLookupError:pass
        stream.close();node.destroy_node();rclpy.shutdown()
    result.update(error=error,metrics={k:percentile(v) for k,v in values.items()},counts=dict(counts),actual_sim_seconds=0 if clock_start[0] is None else clock[0]-clock_start[0],rtf=None if run_wall is None else (clock[0]-clock_start[0])/max(.001,time.monotonic()-run_wall),navigation_failures=latest.get('nav_failures','NOT RUN'),control_periods=latest.get('latency_percentiles_ms',{}).get('periods_wall','NOT RUN'),contacts=dict(status='OBSERVED' if contact_seen[0] else 'NOT RUN / no independent contact publisher',events=counts['contacts']),last_hybrid=latest.get('hybrid_world','NOT RUN'),visibility_truth='NOT RUN / independent evaluator only',single_target_model_on_multi_layout='approximation; no target count supplied to planner')
    (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    if error:raise SystemExit(1)

if __name__=='__main__':main()
