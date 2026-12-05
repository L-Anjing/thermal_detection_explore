import sys,time,pickle
from pathlib import Path
import numpy as np
from profile_nbv_core import fixture,ROOT
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
from async_nbv import capture,solve,AsyncNBV

def test_capture_owns_nested_state_before_process_pool_serialization():
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',1)
 p.cfg['snapshot_ownership_fixture']={'values':[1,2]}
 g.obstacle_voxels[(2,3,4)]=1.2
 e=capture(p,g,pose,views,'exploration',g.footprint.inscribed,39.)
 g.log[:]=3.;g.covered[:]=False;g.obstacle_voxels[(2,3,4)]=3.
 p.cfg['snapshot_ownership_fixture']['values'].append(3)
 views[0][2][0,0]+=100.
 assert np.any(e['grid'].log<=-.8)
 assert e['grid'].obstacle_voxels[(2,3,4)]==1.2
 assert e['cfg']['snapshot_ownership_fixture']['values']==[1,2]
 assert e['views'][0][2][0,0]!=views[0][2][0,0]

def test_owned_snapshot_roundtrip_and_result_safety():
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',2)
 e=capture(p,g,pose,views,'exploration',g.footprint.inscribed,39.)
 e=pickle.loads(pickle.dumps(e));g.log[:]=3.
 assert np.any(e['grid'].log<=-.8)
 result=solve(e);assert result['candidate'] is not None
 from concurrent.futures import Future
 a=AsyncNBV();a.future=Future();a.future.set_result(result);a.submitted=time.perf_counter()
 try:
  ready,v=a.poll(p,g,pose,views,39.5,g.footprint.inscribed)
  assert ready and v is None and a.stats['rejected']==1
  assert a.last['rejection']=='current footprint path unsafe'
 finally:a.close()

def test_worker_one_inflight_no_unbounded_queue_and_no_live_writes():
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',2);a=AsyncNBV();before=g.covered.copy()
 try:
  assert a.request(p,g,pose,views,'exploration',g.footprint.inscribed,39.)
  assert not a.request(p,g,pose,views,'exploration',g.footprint.inscribed,39.)
  end=time.monotonic()+15
  while not a.future.done() and time.monotonic()<end:time.sleep(.02)
  assert a.future.done()
  ready,v=a.poll(p,g,pose,views,39.5,g.footprint.inscribed)
  assert ready and v is not None,a.last
  assert a.diagnostic()['queued']==0
  assert v.components['coverage_task_id'] in p.room_manager.coverage_route.tasks
  assert v.components['region_intent']==p.room_manager.selection
  assert p.regions.history
  key=v.components['coverage_task_id']
  p.room_manager.coverage_route.feedback(key,dict(success=True,actual_gain_m2=1.,timing=dict(valid_new_frame=True)))
  assert p.room_manager.coverage_route.tasks[key]['state']=='DONE'
  np.testing.assert_array_equal(before,g.covered)
 finally:a.close()


def test_cooperative_cancel_rejects_before_committing_any_task():
 import async_nbv
 import multiprocessing
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',2)
 envelope=capture(p,g,pose,views,'exploration',g.footprint.inscribed,39.)
 event=multiprocessing.get_context('spawn').Event();event.set();old=async_nbv._cancel_event;async_nbv._cancel_event=event
 try:
  result=solve(envelope);assert result.get('cancelled') is True
  assert not p.candidates
 finally:async_nbv._cancel_event=old


def test_active_move_never_replaced_by_a_completed_background_result():
 from concurrent.futures import Future
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',1)
 result=solve(capture(p,g,pose,views,'exploration',g.footprint.inscribed,39.));a=AsyncNBV();a.future=Future();a.future.set_result(result)
 original_path=[(1.,2.),(3.,4.)];p.active={'v':object(),'path':original_path}
 try:
  ready,v=a.poll(p,g,pose,views,39.5,g.footprint.inscribed)
  assert not ready and v is None and p.active['path'] is original_path
  assert a.future is not None and a.future.done()
 finally:a.close()


def test_material_calibration_route_and_snapshot_age_rejected():
 import copy
 from concurrent.futures import Future
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',1)
 result=solve(capture(p,g,pose,views,'exploration',g.footprint.inscribed,39.))
 for kind in ('calibration','route','age','topology'):
  live_views=copy.deepcopy(views);now=39.5
  if kind=='calibration':live_views[0][2][0,0]+=10.
  if kind=='route':p.room_manager.coverage_route.serial+=1
  if kind=='age':now=43.
  if kind=='topology':p.room_manager.topology.revision+=1
  a=AsyncNBV();a.future=Future();a.future.set_result(copy.deepcopy(result));a.submitted=time.perf_counter()
  try:
   ready,v=a.poll(p,g,pose,live_views,now,g.footprint.inscribed)
   assert ready and v is None
   assert a.last['rejection']==dict(calibration='camera calibration or TF changed',route='global route changed',age='expired snapshot',topology='material region topology changed')[kind]
  finally:
   a.close()
   if kind=='route':p.room_manager.coverage_route.serial-=1
   if kind=='topology':p.room_manager.topology.revision-=1
