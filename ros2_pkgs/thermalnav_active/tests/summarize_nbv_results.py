#!/usr/bin/env python3
"""Summarize measured artifacts only; missing measurements stay explicit."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'log/nbv_cpp'
def percentiles(values):
 return dict(zip(('p50','p95','p99'),map(float,np.percentile(values,[50,95,99])))) if values else None

def frozen():
 data=json.loads((OUT/'benchmark.json').read_text());result={};references={};selected_errors=[]
 for row in data:
  reference=references.setdefault(row['file'],row['samples'][0]['selected'])
  for sample in row['samples']:
   actual=sample['selected'];assert actual['cell']==reference['cell'] and actual['path']==reference['path'];assert abs(actual['yaw']-reference['yaw'])<1e-10
   error=abs(actual['utility']-reference['utility']);assert error<1e-10;selected_errors.append(error)
 for b,t in [('python',1),('cpp',1),('cpp',2),('cpp',4),('cpp',8)]:
  rows=[r for r in data if r['backend']==b and r['threads']==t];samples=[s for r in rows for s in r['samples']]
  result[b+'_'+str(t)+'T']=dict(samples=len(samples),wall_ms=percentiles([s['wall_s']*1000 for s in samples]),cpu_ms=percentiles([s['cpu_s']*1000 for s in samples]),peak_rss_mib=max(r['peak_rss_kib'] for r in rows)/1024,phases_ms={k:percentiles([s['phases_ms'].get(k,0.) for s in samples]) for k in samples[0]['phases_ms']},candidate_counts=sorted(set(s['candidates'] for s in samples)),all_candidate_agreement=all(r['agreement'] for r in rows),cores=[s['core'] for s in samples if s['core']])
 result['selected_max_utility_error']=max(selected_errors)
 return result

def loop(folder):
 result={}
 for file in sorted(folder.glob('*/summary.json')):
  x=json.loads(file.read_text());m=x['metrics'];samples=x['planning_samples'];async_records={}
  for s in samples:
   r=s['async_result']
   if r:async_records[r['stamp']]=r
  records=list(async_records.values());wall=[r['solver_wall_ms'] for r in records] if records else [s['execution']['planner_ms'] for s in samples if s['execution'].get('planner_ms')]
  cpu=[r['solver_cpu_ms'] for r in records] if records else [s['execution']['planner_cpu_ms'] for s in samples if s['execution'].get('planner_cpu_ms')]
  pipeline=x['pipeline_samples'];waiting=[s for s in pipeline if 'stale' in (s['diagnostic'] or '').lower()];motion_sim_s=0.
  for a,b in zip(pipeline,pipeline[1:]):
   if a['in_flight'] and b['travel_m']-a['travel_m']>.01:motion_sim_s+=max(0.,b['stamp']-a['stamp'])
  decisions_file=file.parent/'actions.decisions.jsonl';decisions=[json.loads(line) for line in decisions_file.read_text().splitlines()] if decisions_file.exists() else []
  rooms=[d['planner'].get('room_memory',{}) for d in decisions];routes=[r.get('global_coverage_route',{}) for r in rooms];route=routes[-1] if routes else {}
  elapsed=x['actual_sim_seconds'];lat=m['latency_percentiles_ms'];contacts=x['counts'].get('contacts',0)
  resources=json.loads((file.parent/'resource_samples.json').read_text());cpucores=[c for r in resources for c in r['system_cpu_per_core_percent']];hostcpu=[float(np.mean(r['system_cpu_per_core_percent'])) for r in resources]
  result[file.parent.name]=dict(sim_seconds=elapsed,wall_seconds=x['wall_seconds'],nbv_wall_ms=percentiles(wall),nbv_cpu_ms=percentiles(cpu),planning_samples=len(wall),rejection_reasons=dict(Counter(r['rejection'] for r in records if r.get('rejection'))),max_in_flight=max((s['in_flight'] for s in pipeline),default=0),geometry_commit_hz_ros=((pipeline[-1]['geometry_frames']-pipeline[0]['geometry_frames'])/elapsed if len(pipeline)>1 else None),end_to_end_ms=percentiles([r['response_wall_ms'] for r in records if 'response_wall_ms' in r]),capture_ms=percentiles([r['capture_ms'] for r in records]),move_look=[m['move_completed'],m['look_completed']],navigation_failures=m['nav_failures'],travel_m=m['travel_m'],coverage_m2=m['visual_coverage_m2'],coverage_m2_per_sim_min=m['visual_coverage_m2']/(elapsed/60),latency=lat,async_nbv=m.get('async_nbv'),stale_status_samples=len(waiting),total_status_samples=len(pipeline),observed_motion_while_planning_sim_s=motion_sim_s,route_stats=route.get('stats'),route_task_states=route.get('task_states'),physical_regions=sorted(set(r.get('physical_region',0) for r in rooms)),physical_transitions=[t for r in rooms for t in r.get('transitions',[])],route_switches=m['region_switches'],regions_seen=x['region_ids_seen'],stable_tracking=x['stable_tracking'],target_peak=x['peaks'],pending_targets=x['pending_targets'],inspection_task_states=x['inspection_task_states'],checks=x['checks'],contact_packets=contacts,contact_events=x['counts'].get('contact_messages',0),host_cpu_percent=percentiles(hostcpu),individual_core_cpu_percent=percentiles(cpucores),initial_scan=x['initial_scan'])
 return result
if __name__=='__main__':
 long=loop(OUT/'closed_loop/long');long.update(loop(OUT/'closed_loop/native_final'))
 result=dict(frozen=frozen(),short=loop(OUT/'closed_loop/short'),long=long,final_native_manifest=str(OUT/'closed_loop/native_final/manifest.json'),python_baseline_manifest=str(OUT/'closed_loop/long/manifest.json'))
 response=json.loads((OUT/'response_frozen.json').read_text()) if (OUT/'response_frozen.json').exists() else None
 if response:
  result['response_frozen']=dict(scope=response['scope'],groups={b+'_'+str(t)+'T':percentiles([s['response_ms'] for s in response['samples'] if s['backend']==b and s['threads']==t]) for b,t in [('python',1),('cpp',1),('cpp',4)]})
 (OUT/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2) if '--verbose' in sys.argv else 'Measured summary: '+str(OUT/'results.json'))
