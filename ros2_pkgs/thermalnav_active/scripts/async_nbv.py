"""One isolated solver, immutable owned snapshots, executor-only result commit.

No ROS objects, callbacks, sockets, controller or live map are sent to a worker.
ROSE2 remains the live topology writer. No result can publish a velocity.
"""
import pickle,hashlib,json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from types import SimpleNamespace

_cancel_event=None
def result_ready(future):
 # Transport timestamp only; no task/map/controller state is touched here.
 future._thermalnav_ready_wall=time.monotonic()

def initialize_worker(event):
 global _cancel_event
 _cancel_event=event
 import cv2,os
 cv2.setNumThreads(1)
 try:os.nice(5)
 except OSError:pass

class FrozenTopologyUpdate:
 def __call__(self,grid):return False

P_SKIP={'clock','cfg','room_manager','region_memory','target_grid','active','candidates','sequence','thermal_cache','original_views'}
M_SKIP={'clock','cfg','topology','coverage_route','grid','motion_grid','groups','world_paths','thermal_observation'}
T_SKIP={'cfg','segmenter','update'}
R_SKIP={'cfg','clock','planner','grid','pose','safe','cache','adj','nodes','by_region','portals'}

def state(obj,skip):return {k:v for k,v in vars(obj).items() if k not in skip}

def route_version(route):
 return hashlib.sha256(repr((route.route,route.legs,route.return_to,route.serial)).encode()).hexdigest() if route else None

def compatible_calibration(previous,current):
 import numpy as np
 if len(previous)!=len(current):return False
 # heading_view includes current body tilt. Small tilt changes are reprojected
 # during the current-view rescore, while material TF/calibration changes reject.
 return all(a[3:]==b[3:] and np.allclose(a[2],b[2],rtol=0,atol=1e-6) and np.allclose(a[0],b[0],rtol=0,atol=.005) and np.allclose(a[1],b[1],rtol=0,atol=.01) for a,b in zip(previous,current))

def capture(planner,grid,pose,views,policy,radius,now,prefetch=None,packed=False):
 start=time.perf_counter();m=planner.room_manager
 topology=state(m.topology,T_SKIP|{'tracker'})
 # Frozen solves do not associate/resegment regions. Keep their exact labels,
 # aliases, lineage and proposal flag; the live tracker retains all mask history.
 tracker=m.topology.tracker
 topology['tracker']=SimpleNamespace(lineage=tracker.lineage,stats=tracker.stats,pending=True if tracker.pending is not None else None) if tracker is not None else None
 envelope=dict(prefetch=prefetch,now=now,pose=tuple(pose),views=views,policy=policy,radius=radius,cfg=planner.cfg,
  parameters=dict(speed=planner.speed,yaw_rate=planner.yaw_rate,rotation_radius=planner.rotation_radius),
  grid=grid,planner=state(planner,P_SKIP),manager=state(m,M_SKIP),topology=topology,
  metric_memory=state(planner.region_memory,{'cfg','clock','regions','groups'}),
  route=state(m.coverage_route,R_SKIP) if m.coverage_route else None,
  versions=dict(geometry=(grid.frames,grid.last_scan),thermal=(grid.visual_new,float(grid.last_seen.max())),region=m.topology.revision,physical_region=m.physical_region,
   targets=hashlib.sha256(json.dumps(planner.target_packet,sort_keys=True).encode()).hexdigest(),route=route_version(m.coverage_route),
   calibration=hashlib.sha256(repr([(a.tolist(),b.tolist(),c.tolist(),d,e) for a,b,c,d,e in views]).encode()).hexdigest()))
 # The worker payload is already pickleable. Its C-backed owned roundtrip
 # preserves aliasing inside the snapshot without recursively walking every
 # evidence tuple in Python. Only this executor owns live state during capture.
 payload=pickle.dumps(envelope,protocol=pickle.HIGHEST_PROTOCOL)
 if packed:
  # Immutable bytes own the snapshot before the feeder sees it. Deserialize
  # in the existing solver process, outside the wheel-control callback.
  return dict(packed_snapshot=payload,capture_ms=(time.perf_counter()-start)*1000)
 envelope=pickle.loads(payload);envelope['capture_ms']=(time.perf_counter()-start)*1000
 return envelope

def solve(envelope):
 unpack_start=time.perf_counter();unpack_ms=0.
 if 'packed_snapshot' in envelope:
  capture_ms=envelope['capture_ms'];envelope=pickle.loads(envelope['packed_snapshot']);envelope['capture_ms']=capture_ms
  unpack_ms=(time.perf_counter()-unpack_start)*1000
 from target_aware import TargetAwareNBV
 from coverage_route import CoverageRoute
 start=time.perf_counter();solver_started_wall=time.monotonic();cpu_start=time.process_time();clock=lambda:envelope['now'];p=TargetAwareNBV(envelope['cfg'],clock=clock,**envelope['parameters']);p.__dict__.update(envelope['planner'])
 p.region_memory.__dict__.update(envelope['metric_memory']);p.region_memory.regions=p.regions
 m=p.room_manager;m.__dict__.update(envelope['manager']);m.topology.__dict__.update(envelope['topology']);m.topology.update=FrozenTopologyUpdate()
 if envelope['route'] is not None:
  m.coverage_route=CoverageRoute(p.cfg,clock);m.coverage_route.__dict__.update(envelope['route'])
 p.cancelled=_cancel_event.is_set if _cancel_event is not None else None
 g=envelope['grid']
 prediction=envelope.get('prefetch');predicted_cells=set()
 if prediction:
  p.motion_state=(prediction['terminal']['expected_v'],prediction['terminal']['expected_w'])
  parent=prediction['parent'];original=p.is_cooled
  p.is_cooled=lambda v,grid:p.key(v)==p.key(parent) or original(v,grid)
  context=None
  if p.cfg.get('nbv_backend')=='cpp':
   from cpp_nbv import CppSnapshot
   context=CppSnapshot(g,envelope['views'],int(p.cfg.get('nbv_cpp_threads',4)),m);g._nbv_native=context
  try:
   visible,_=p.execution_visibility(g,prediction['actual_pose'],parent,envelope['views'])
   predicted_cells={c for c in visible[0] if not g.covered[c[1],c[0]]}
  finally:
   if context is not None:del g._nbv_native
  g.covered=g.covered.copy()
  for x,y in predicted_cells:g.covered[y,x]=True
 import numpy as np
 for value in vars(g).values():
  if isinstance(value,np.ndarray):value.flags.writeable=False
 try:
  v=p.plan(g,envelope['pose'],envelope['views'],envelope['policy'],envelope['radius'])
 except Exception as error:
  from cpp_nbv import PlanningCancelled
  if isinstance(error,PlanningCancelled):return dict(cancelled=True)
  raise
 if prediction:
  from nbv_prefetch import route_context
  ranked=[]
  if v is not None:
   region=m.topology.at(v.cell)
   for candidate in [v,*p.candidates]:
    if m.topology.at(candidate.cell)!=region or any(p.key(q)==p.key(candidate) for q in ranked):continue
    ranked.append(candidate)
    if len(ranked)==3:break
  route=m.coverage_route
  candidate_legs=[route.shortest('robot',m.physical_region,m.topology.at(c.cell))[1] if route and getattr(route,'adj',None) else [] for c in ranked]
  return dict(prefetch={k:value for k,value in prediction.items() if k not in ('parent','actual_pose')},candidate_legs=candidate_legs,
   candidates=ranked,detection_shadow=p.details.get('detection_shadow'),hybrid_shadow=p.details.get('hybrid_shadow'),selection=dict(m.selection),planned_context=route_context(p),predicted_cells=predicted_cells,views=envelope['views'],versions=envelope['versions'],
   stamp=envelope['now'],pose=envelope['pose'],capture_ms=envelope['capture_ms'],solver_done_wall=time.monotonic(),
   solver_started_wall=solver_started_wall,stage_times=dict(p.details.get('cpp_core',{}),candidate_generation_ms=p.details.get('candidate_generation_ms')),
   solver_wall_ms=(time.perf_counter()-start)*1000.+unpack_ms,solver_cpu_ms=(time.process_time()-cpu_start)*1000.)
 return dict(regions=p.regions,metric_memory=state(p.region_memory,{'cfg','clock','regions'}),candidate=v,candidates=p.candidates,details=p.details,state=p.state,reason=p.reason,metrics=p.metrics,
  frontier_search_cursor=p.frontier_search_cursor,stalled_until=p.stalled_until,
  connection_failures=(getattr(p,'_failed_connection_context',None),getattr(p,'_failed_connections',set())),
  empty_since=m.empty_since,deferred_at=m.deferred_at,selection=m.selection,destination=getattr(m,'destination',0),last_switch=m.last_switch,
  route=state(m.coverage_route,R_SKIP) if m.coverage_route else None,
  views=envelope['views'],versions=envelope['versions'],pose=envelope['pose'],stamp=envelope['now'],capture_ms=envelope['capture_ms'],
  solver_wall_ms=(time.perf_counter()-start)*1000.,solver_cpu_ms=(time.process_time()-cpu_start)*1000.,
  solver_started_wall=solver_started_wall,solver_done_wall=time.monotonic(),stage_times=dict(p.details.get('cpp_core',{}),candidate_generation_ms=p.details.get('candidate_generation_ms')))

def revalidate_candidate(planner,grid,pose,views,v,radius,now,snapshot_stamp):
 import math
 reason=None
 model=getattr(grid,'footprint',None)
 if model is not None and not model.route_free(grid,v.path,pose,v.yaw):reason='current footprint path unsafe'
 elif model is None:
  from path_navigation import route_safe
  if not route_safe(v.path,grid.safe(radius)):reason='current path unsafe'
 if reason is None:
  # Refresh this one view's productivity on current coverage/target evidence;
  # never approve an old map certificate or rerun the entire candidate search.
  import cv2,numpy as np
  context=None
  if planner.cfg.get('nbv_backend')=='cpp':
   from cpp_nbv import CppSnapshot
   context=CppSnapshot(grid,views,1,planner.room_manager);grid._nbv_native=context
  try:
   planner.target_grid=grid;planner.target_pose=pose;planner.original_views=views;planner.thermal_cache={}
   original_components=dict(v.components)
   v._visibility,endpoint=planner.execution_visibility(grid,pose,v,views,grid.occupancy())
   clearance=cv2.distanceTransform((grid.occupancy()==0).astype(np.uint8),cv2.DIST_L2,5)*grid.res
   eligible=planner.score(v,grid,pose,clearance,radius)
   # Numeric scores are refreshed, while stable task/route references survive.
   refreshed=v.components;v.components={**original_components,**refreshed}
   v.components['snapshot_score']=original_components.get('score')
   v.components['validation_stamp']=now
   if 'exit_lookahead' in v.components:v.components['exit_lookahead']=dict(v.components['exit_lookahead'],snapshot_stamp=snapshot_stamp)
   v.components['endpoint_gain_m2']=sum(not grid.covered[y,x] for x,y in endpoint[0])*grid.res**2
   v.components['transit_gain_m2']=max(0.,v.components['expected_gain_m2']-v.components['endpoint_gain_m2'])
   if not eligible:reason='current task exhausted or invalid'
  finally:
   if context is not None:del grid._nbv_native
 return reason


class AsyncNBV:
 def __init__(self):
  context=multiprocessing.get_context('spawn');self.cancel_event=context.Event();self.capture_ms=0.
  self.pool=ProcessPoolExecutor(max_workers=1,mp_context=context,initializer=initialize_worker,initargs=(self.cancel_event,));self.future=None;self.kind='normal';self.stats=Counter();self.last={};self.submitted=0.;self.request_wall=None
 def cancel(self):
  if self.future is not None:self.cancel_event.set();self.stats['cancel_requested']+=1
 def close(self):
  self.cancel();self.pool.shutdown(wait=True,cancel_futures=True)
 def poll(self,planner,grid,pose,views,now,radius):
  if self.kind=='prefetch':return False,None
  if self.future is None:return False,None
  if planner.active is not None:return False,None
  if not self.future.done():return False,None
  future=self.future;self.future=None
  try:result=future.result()
  except Exception as error:
   self.stats['worker_errors']+=1;self.last=dict(error=f'{type(error).__name__}: {error}');return True,None
  if result.get('cancelled',False):
   self.stats['cancelled']+=1;return True,None
  self.stats['finished']+=1;self.last={k:result[k] for k in ('capture_ms','solver_wall_ms','solver_cpu_ms','versions','stamp')};m=planner.room_manager;v=result['candidate']
  self.last.update(stage_times=result.get('stage_times',{}),submitted_wall=self.request_wall,worker_ready_wall=getattr(future,'_thermalnav_ready_wall',None),solver_started_wall=result.get('solver_started_wall'),solver_done_wall=result.get('solver_done_wall'))
  self.last['result_ready_wall_ms']=(time.perf_counter()-self.submitted)*1000
  import math
  reason=None
  if now-result['stamp']>planner.cfg.get('nbv_result_max_age_s',3.):reason='expired snapshot'
  elif math.dist(pose[:2],result['pose'][:2])>.15 or abs(math.atan2(math.sin(pose[2]-result['pose'][2]),math.cos(pose[2]-result['pose'][2])))>.15:reason='robot moved'
  elif m.topology.revision!=result['versions']['region']:reason='material region topology changed'
  elif m.topology.canonical(m.topology.at(grid.cell(pose)))!=m.topology.canonical(result['versions'].get('physical_region',m.physical_region)):reason='actual region changed'
  elif route_version(m.coverage_route)!=result['versions']['route']:reason='global route changed'
  elif not compatible_calibration(result['views'],views):reason='camera calibration or TF changed'
  elif v is not None:
   reason=revalidate_candidate(planner,grid,pose,views,v,radius,now,result['stamp'])
  if reason:
   self.stats['rejected']+=1;self.last['rejection']=reason;self.last['response_wall_ms']=(time.perf_counter()-self.submitted)*1000;return True,None
  planner.regions=result['regions'];planner.region_memory.__dict__.update(result['metric_memory']);planner.region_memory.regions=planner.regions
  planner.candidates=result['candidates'];planner.sequence=[v] if v else [];planner.details=result['details'];planner.details['async_nbv']=dict(self.last)
  planner.state=result['state'];planner.reason=result['reason'];planner.metrics=result['metrics'];planner.frontier_search_cursor=result['frontier_search_cursor'];planner.stalled_until=result['stalled_until']
  planner._failed_connection_context,planner._failed_connections=result['connection_failures']
  m.empty_since=result['empty_since'];m.deferred_at.update(result['deferred_at'])
  m.selection=result['selection'];m.reason=result['reason'];m.destination=result['destination'];m.last_switch=result['last_switch']
  if m.coverage_route is not None and result['route'] is not None:
   m.coverage_route.__dict__.update(result['route']);m.coverage_route.pose=tuple(pose);m.coverage_route.planner=planner;m.coverage_route.grid=grid
  m.groups=defaultdict(list)
  for candidate in planner.candidates:
   key=m.topology.at(candidate.cell)
   if key:m.groups[key].append(candidate)
  for key,record in m.memory.items():
   candidates=m.groups.get(key,[]);record['candidate_count']=len(candidates)
   record['best_expected_gain_m2']=max((c.components.get('expected_gain_m2',0.) for c in candidates),default=0.)
  if v is not None and hasattr(m,'activate_inspection_candidates'):m.activate_inspection_candidates([v])
  if v is not None:
   planner.details['snapshot_selected']=planner.details.get('selected')
   planner.details['selected']=dict(cell=v.cell,yaw=v.yaw,action=v.action,**v.components)
  self.last['response_wall_ms']=(time.perf_counter()-self.submitted)*1000;self.stats['accepted']+=1;return True,v
 def request(self,planner,grid,pose,views,policy,radius,now,prefetch=None):
  if self.future is not None:return False
  requested=time.perf_counter();self.request_wall=time.monotonic()
  planner.room_manager.update(grid);planner.room_manager.grid=grid;planner.room_manager.presence(grid,pose)
  self.cancel_event.clear()
  planning_pose=prefetch['terminal']['pose'] if prefetch else pose
  envelope=capture(planner,grid,planning_pose,views,policy,radius,now,prefetch,packed=bool((prefetch and prefetch.get('variant')=='v2') or planner.cfg.get('detection_shadow',{}).get('enabled',False)))
  self.capture_ms=envelope['capture_ms'];self.submitted=requested;self.kind='prefetch' if prefetch else 'normal'
  try:
   self.future=self.pool.submit(solve,envelope)
   self.future.add_done_callback(result_ready)
  except Exception as error:
   self.stats['worker_errors']+=1;self.last=dict(error=f'{type(error).__name__}: {error}');return False
  self.stats['submitted']+=1;return True
 def take_prefetch(self):
  if self.kind!='prefetch' or self.future is None or not self.future.done():return None
  future=self.future;self.future=None;self.kind='normal'
  try:result=future.result()
  except Exception as error:
   self.stats['worker_errors']+=1;return dict(error=f'{type(error).__name__}: {error}')
  self.stats['finished']+=1
  result['ready_wall']=getattr(future,'_thermalnav_ready_wall',time.monotonic())
  if not result.get('cancelled',False):
   self.last={k:result[k] for k in ('capture_ms','solver_wall_ms','solver_cpu_ms','versions','stamp')}
   self.last.update(stage_times=result.get('stage_times',{}),submitted_wall=self.request_wall,worker_ready_wall=result['ready_wall'],solver_started_wall=result.get('solver_started_wall'),solver_done_wall=result.get('solver_done_wall'))
   self.last.update(response_wall_ms=(time.perf_counter()-self.submitted)*1000,kind='prefetch')
  return result
 def diagnostic(self):return dict(stats=dict(self.stats),in_flight=int(self.future is not None),queued=0,last=self.last,kind=self.kind,request_wall=getattr(self,'request_wall',None))
