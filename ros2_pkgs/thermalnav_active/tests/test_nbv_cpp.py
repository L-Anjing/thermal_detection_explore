"""Native/Python equivalence on actual captured grids plus boundary fixtures."""
import sys,copy,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'build/thermalnav_active'),str(ROOT/'ros2_pkgs/thermalnav_active/scripts')]
import _thermalnav_nbv as native
from profile_nbv_core import fixture
from nbv_planner import predict_visibility
from active_core import astar

def engine(g,views,threads=1):
 return native.Engine(g.occupancy(),g.res,g.origin,g.ground.normal,g.ground.offset,g.near_field_cfg,views,threads)

def test_actual_frozen_visibility_exact():
 for file in sorted((ROOT/'log/thermal_centric_v1/nbv_v1_b_final').glob('frame_*.npz')):
  p,g,pose,views=fixture(file);e=engine(g,views)
  for yaw in (pose[2],0.,math.pi/2,-math.pi):
   q=[*pose];q[2]=yaw;expected=predict_visibility(g,q,views,7.);v=e.predict_batch([[q]],7.)[0][0]
   known=set(map(tuple,v.known));unknown=set(map(tuple,v.unknown))
   assert known==expected[0],(file.name,yaw,'known',len(known^expected[0]),list(known^expected[0])[:8])
   assert unknown==expected[1],(file.name,yaw,'unknown',len(unknown^expected[1]))

def test_astar_exact_tie_break_and_corner_rules():
 rng=np.random.default_rng(12)
 for _ in range(40):
  safe=rng.random((30,30))>.15;safe[2,2]=safe[27,27]=True
  assert list(map(tuple,native.astar((2,2),(27,27),safe)))==astar((2,2),(27,27),safe)

def test_control_replan_uses_native_astar_without_planning_snapshot():
 from unittest.mock import patch
 from active_core import Grid
 from nbv_planner import NBVPlanner
 from test_target_aware import config
 cfg=config();cfg.update(nbv_backend='cpp',smooth_navigation_enabled=False)
 p=NBVPlanner(cfg);g=Grid(.2,30)
 safe=np.ones((30,30),bool);safe[15,:]=False;safe[15,7]=True
 expected=astar((2,2),(27,27),safe)
 with patch('nbv_planner.astar',side_effect=AssertionError('Python A* on control thread')):
  assert p.plan_path(g,(2,2),(27,27),safe)==expected
  safe[15,7]=False
  assert not p.plan_path(g,(2,2),(27,27),safe)

def test_parallel_deterministic_and_snapshot_owns_input():
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz')
 groups=[[[*pose[:2],a,pose[3]] for a in (0.,.3,1.)] for _ in range(4)]
 expected=None
 for count in (1,2,4,8):
  e=engine(g,views,count);result=e.predict_batch(groups,7.);out=[[(v.known,v.unknown) for v in group] for group in result]
  if expected is None:expected=out
  assert out==expected
 before=engine(g,views);g.log[:]=3.;v=before.predict_batch(groups,7.)
 assert [[(x.known,x.unknown) for x in group] for group in v]==expected

def test_inspection_gain_and_native_v1b_utility_with_real_target():
 from test_target_aware import fixture as target_fixture,config
 from target_aware import TargetAwareNBV,inspection_gain
 from cpp_nbv import CppSnapshot
 from nbv_planner import NBVViewpoint
 import copy
 g,pose,camera,target=target_fixture();g.near_field_cfg={'enabled':False};cfg=config();cfg.update(thermal_centric_mode='v1_b',region_by_region_enabled=True)
 p=TargetAwareNBV(cfg,clock=lambda:10.);views=[(np.array(camera['offset']),np.array(camera['rotation']),np.array(camera['K']),camera['width'],camera['height'])]
 for modality in ('stereo','mono'):
  c=copy.deepcopy(camera)
  if modality=='mono':c.update(modality='thermal_monocular_lidar',localization_method='lidar_projection')
  for yaw in (0.,.05,math.pi):
   q=(*pose[:2],yaw,pose[3]);reference=inspection_gain(g,q,c,[target],10.,cfg)
   g._nbv_native=CppSnapshot(g,views,1,p.room_manager)
   try:actual=inspection_gain(g,q,c,[target],10.,cfg)
   finally:del g._nbv_native
   assert abs(reference[0]-actual[0])<1e-12,(reference,actual)
   assert len(reference[1])==len(actual[1])
   for a,b in zip(reference[1],actual[1]):
    for key in a:
     if isinstance(a[key],float):assert abs(a[key]-b[key])<1e-12,(key,a[key],b[key])
     else:assert a[key]==b[key]

def test_motion_cost_matches_including_duplicates_and_turns():
 from thermal_centric import motion_time
 rng=np.random.default_rng(40)
 for _ in range(40):
  points=rng.normal(size=(12,2)).cumsum(axis=0).tolist();points.insert(2,points[1]);yaw,goal,v,w=rng.normal(size=4)
  a=motion_time(points,yaw,goal,v,w,{});b=motion_time(points,yaw,goal,v,w,{'nbv_backend':'cpp'})
  for key in a:assert abs(a[key]-b[key])<1e-10,(key,a[key],b[key])

def test_cpp_batch_releases_gil_during_compute():
 import threading,time
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz');e=engine(g,views,1)
 groups=[[[*pose[:2],a,pose[3]] for a in np.linspace(-3.,3.,30)] for _ in range(8)]
 stamps=[];stop=threading.Event()
 def observer():
  while not stop.is_set():stamps.append(time.perf_counter());time.sleep(.005)
 t=threading.Thread(target=observer);t.start();begin=time.perf_counter()
 try:e.predict_batch(groups,7.)
 finally:end=time.perf_counter();stop.set();t.join()
 assert sum(begin+.02<s<end-.02 for s in stamps)>=3

def test_visibility_raster_boundary_slopes_and_legacy_mode():
 from active_core import Grid
 from test_target_aware import R,K
 rng=np.random.default_rng(8)
 for i in range(12):
  g=Grid(.2,40,floor=0.,ground_method='legacy_height_threshold');g.log[:]=-3.;g.log[rng.random(g.log.shape)<.04]=3.;g.log[rng.random(g.log.shape)<.04]=0.
  normal=np.array([.01,-.015,1.]);g.ground.normal=normal/np.linalg.norm(normal)
  g.near_field_cfg=dict(enabled=i%3!=0,aggregation='OR' if i%2 else 'AND',z_bands=[.4,.9,1.4],observation_range_m=4.,min_range_m=.5,rectangles=[(0,0,.3,.25)],body_extent_m=.4)
  views=[(np.array([.3,0.,.2]),R,K,320,180)];pose=[float(rng.uniform(-1,1)),float(rng.uniform(-1,1)),float(rng.uniform(-3,3)),.7]
  expected=predict_visibility(g,pose,views,4.);out=engine(g,views).predict_batch([[pose]],4.)[0][0]
  assert set(map(tuple,out.known))==expected[0],i
  assert set(map(tuple,out.unknown))==expected[1],i


def test_native_quality_union_preserves_max_unknown_exclusion_and_order():
 from cpp_nbv import library
 native=library();initial={(3,4):.4};known=[[(1,2),(3,4),(2,3)],[(3,4),(8,9)]];unknown=[[(3,4),(5,6)],[(2,3),(7,8)]];qualities=[.3,.8]
 weights=dict(initial);unseen=set()
 for seen,hidden,q in zip(known,unknown,qualities):
  for cell in seen:weights[cell]=max(weights.get(cell,0.),q)
  unseen.update(hidden)
 rows,seen,hidden=native.merge_visibility([(x,y,q) for (x,y),q in initial.items()],known,unknown,qualities)
 assert [((int(x),int(y)),q) for x,y,q in rows]==list(weights.items())
 assert set(map(tuple,seen))==set(weights)
 assert set(map(tuple,hidden))==unseen-set(weights)


def test_native_lookahead_marginal_quality_covered_and_novelty_exact():
 from thermal_centric import thermal_union
 p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz')
 cfg=dict(g.near_field_cfg,_covered=g.covered)
 e=native.Engine(g.occupancy(),g.res,g.origin,g.ground.normal,g.ground.offset,cfg,views,1)
 rng=np.random.default_rng(2026)
 for _ in range(30):
  cells=[tuple(map(int,row)) for row in rng.integers(0,g.size,(30,2))]
  first={c:float(q) for c,q in zip(cells[:20],rng.random(20))};second={c:float(q) for c,q in zip(cells[10:],rng.random(20))};a=set(cells[:15]);b=set(cells[10:]);terms=[.03,.8]
  expected_marginal=thermal_union({c:max(0.,q-first.get(c,0.)) for c,q in second.items()},g.covered,g.res)
  target=4.*sum(terms)/(1.+sum(terms));novelty=1.-len(a&b)/max(1,len(b));expected=(expected_marginal,target,novelty,expected_marginal+target+.7*1.2*novelty)
  actual=e.next_gain([(x,y,q) for (x,y),q in first.items()],[(x,y,q) for (x,y),q in second.items()],list(a),list(b),terms,4.,1.2,.7)
  np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
