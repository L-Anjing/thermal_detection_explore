#!/usr/bin/env python3
"""Isolated-process, full frozen solver A/B; no altered candidates or gains."""
import sys,time,json,resource,statistics,argparse,pickle,gc,subprocess,copy
from pathlib import Path
import numpy as np
import cv2
from profile_nbv_core import fixture,ROOT

KEYS=('thermal_gain_now_m2','inspection_gain','target_gain_m2_equivalent','future_thermal_value_m2_equivalent','time_seconds','revisit_cost','task_switch_cost','expected_task_gain','motion_time','productive_task','important_task','new_topology_opportunity','exit_lookahead')
def equivalent(a,b):
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for key in a:equivalent(a[key],b[key])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for aa,bb in zip(a,b):equivalent(aa,bb)
 elif isinstance(a,(float,np.floating)):
  assert abs(a-b)<1e-10,(a,b)
 else:assert a==b,(a,b)

def instrument_phases():
 import functools
 import nbv_planner,cpp_nbv,thermal_centric,target_aware
 totals={};depth={};calls={}
 def wrap(owner,name,family):
  original=getattr(owner,name)
  @functools.wraps(original)
  def timed(*args,**kwargs):
   outer=depth.get(family,0)==0;depth[family]=depth.get(family,0)+1;start=time.perf_counter()
   try:return original(*args,**kwargs)
   finally:
    depth[family]-=1
    if outer:totals[family]=totals.get(family,0.)+(time.perf_counter()-start)*1000;calls[family]=calls.get(family,0)+1
  setattr(owner,name,timed)
 wrap(nbv_planner.NBVPlanner,'plan_path','path_pipeline_ms')
 wrap(nbv_planner,'predict_visibility','visibility_pipeline_ms')
 wrap(cpp_nbv.CppSnapshot,'prefetch','visibility_pipeline_ms')
 for name in ('rank','motion_time','future_value'):wrap(thermal_centric,name,'utility_pipeline_ms')
 wrap(target_aware.TargetAwareNBV,'inspect','utility_pipeline_ms')
 return totals,calls

def case(file,backend,threads,repeats,reference):
 totals,calls=instrument_phases();cv2.setNumThreads(1);rows=[];expected=pickle.loads(reference.read_bytes()) if backend!='python' else None
 for _ in range(repeats):
  p,g,pose,views=fixture(file,backend,threads);totals.clear();calls.clear();before=(g.log.copy(),g.covered.copy());start=time.perf_counter();cpu=time.process_time();v=p.plan(g,pose,views,radius=g.footprint.inscribed);wall=time.perf_counter()-start;cpu=time.process_time()-cpu
  sig=[dict(cell=tuple(x.cell),yaw=x.yaw,utility=x.utility,path=x.path,known=set(x._visibility[0]),unknown=set(x._visibility[1]),terms={k:x.components.get(k) for k in KEYS}) for x in p.candidates]
  if expected is None:expected=copy.deepcopy(sig);reference.write_bytes(pickle.dumps(expected))
  equivalent(sig,expected)
  np.testing.assert_array_equal(before[0],g.log);np.testing.assert_array_equal(before[1],g.covered)
  selected=dict(cell=v.cell,yaw=v.yaw,utility=v.utility,path=copy.deepcopy(v.path)) if v else None
  rows.append(dict(wall_s=wall,cpu_s=cpu,phases_ms=dict(totals),phase_calls=dict(calls),core=p.details.get('cpp_core'),candidates=len(p.candidates),evaluated=p.details.get('evaluated'),selected=selected))
  del p,g,v,views,before,sig;gc.collect()
 return dict(file=str(file),backend=backend,threads=threads,samples=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,agreement=True,opencv_threads=cv2.getNumThreads(),reference=str(reference))

def run(output,repeats):
 rows=[];folder=output.parent/'cases';folder.mkdir(parents=True,exist_ok=True)
 for file in sorted((ROOT/'log/thermal_centric_v1/nbv_v1_b_final').glob('frame_*.npz')):
  reference=folder/(file.stem+'_reference.pkl');expected_selected=None
  for backend,threads in [('python',1),('cpp',1),('cpp',2),('cpp',4),('cpp',8)]:
   path=folder/(file.stem+'_'+backend+'_'+str(threads)+'.json')
   subprocess.run([sys.executable,__file__,'--case',str(file),'--backend',backend,'--threads',str(threads),'--reference',str(reference),'--repeats',str(repeats),'--output',str(path)],check=True)
   row=json.loads(path.read_text())
   if expected_selected is None:expected_selected=row['samples'][0]['selected']
   for sample in row['samples']:equivalent(sample['selected'],expected_selected)
   row['top1_agreement']=True;rows.append(row);print(file.name,backend,threads,round(statistics.median(s['wall_s'] for s in row['samples']),3),'s; full agreement PASS',flush=True)
 output.write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'log/nbv_cpp/benchmark.json');p.add_argument('--repeats',type=int,default=3);p.add_argument('--case',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--backend',default='python');p.add_argument('--threads',type=int,default=1);a=p.parse_args()
 if a.case:a.output.write_text(json.dumps(case(a.case,a.backend,a.threads,a.repeats,a.reference),indent=2))
 else:run(a.output,a.repeats)
