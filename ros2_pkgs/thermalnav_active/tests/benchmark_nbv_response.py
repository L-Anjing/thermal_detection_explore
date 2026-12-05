#!/usr/bin/env python3
"""Controlled frozen request -> safe committed candidate, including IPC/copy.

This is an interface benchmark; ROS callback scheduling and live-map waits are
reported separately in the Gazebo artifacts. Legacy is synchronous, unchanged.
"""
import json,time,sys
from pathlib import Path
import numpy as np
import cv2
from profile_nbv_core import fixture,ROOT
from async_nbv import AsyncNBV

def run():
 cv2.setNumThreads(1);rows=[];expected={}
 for backend,threads in [('python',1),('cpp',1),('cpp',4)]:
  scheduler=AsyncNBV() if backend=='cpp' else None
  try:
   for file in sorted((ROOT/'log/thermal_centric_v1/nbv_v1_b_final').glob('frame_*.npz')):
    for repeat in range(3):
     p,g,pose,views=fixture(file,backend,threads);now=p.clock();start=time.perf_counter()
     if scheduler is None:
      v=p.plan(g,pose,views,radius=g.footprint.inscribed)
      assert v is not None and g.footprint.route_free(g,v.path,pose,v.yaw)
      record={}
     else:
      assert scheduler.request(p,g,pose,views,'exploration',g.footprint.inscribed,now)
      while not scheduler.future.done():time.sleep(.002)
      ready,v=scheduler.poll(p,g,pose,views,now,g.footprint.inscribed)
      assert ready and v is not None,scheduler.last
      record=dict(scheduler.last)
     wall=(time.perf_counter()-start)*1000;signature=(tuple(v.cell),v.yaw,v.path)
     old=expected.setdefault(str(file),signature);assert signature[0]==old[0] and abs(signature[1]-old[1])<1e-10 and signature[2]==old[2]
     rows.append(dict(backend=backend,threads=threads,file=str(file),repeat=repeat,response_ms=wall,record=record))
   values=[r['response_ms'] for r in rows if r['backend']==backend and r['threads']==threads]
   print(backend,threads,'request -> verified P50/P95 ms',np.percentile(values,[50,95]).tolist(),flush=True)
  finally:
   if scheduler is not None:scheduler.close()
 (ROOT/'log/nbv_cpp/response_frozen.json').write_text(json.dumps(dict(scope='frozen interface request -> current footprint/productivity verified; includes IPC/copy; excludes ROS callback scheduling and live-map waiting',samples=rows),indent=2))
if __name__=='__main__':run()
