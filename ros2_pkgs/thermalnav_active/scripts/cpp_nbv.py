"""Owned native planning snapshot. No native handle escapes a planning solve."""
import importlib,hashlib,time
from pathlib import Path
import numpy as np

def library():
 try:return importlib.import_module('_thermalnav_nbv')
 except ImportError:
  # Source-tree offline tests; installed nodes import the sibling extension.
  import sys
  path=Path(__file__).resolve().parents[3]/'build/thermalnav_active'
  if path.exists():sys.path.insert(0,str(path))
  return importlib.import_module('_thermalnav_nbv')

class PlanningCancelled(RuntimeError):pass

class CppSnapshot:
 def __init__(self,grid,views,threads,manager=None):
  self.cancelled=None
  self.lib=library();self.manager=manager;cfg=dict(getattr(grid,'near_field_cfg',{}),_covered=grid.covered,_visited=getattr(manager,'traversed_cells',None));self.engine=self.lib.Engine(grid.occupancy(),grid.res,grid.origin,grid.ground.normal,grid.ground.offset,cfg,views,threads)
  self.views={};self.paths={};self.masks={};self.mask_sources={};self.stats=dict(visibility_hit=0,visibility_miss=0,path_hit=0,path_miss=0,visibility_ms=0.,astar_ms=0.,utility_ms=0.,inspection_ms=0.,position_groups=0)
 def key(self,pose,range_):return (*map(float,pose),float(range_))
 def check_cancelled(self):
  if self.cancelled is not None and self.cancelled():raise PlanningCancelled('obsolete planning snapshot')
 def prefetch(self,groups,range_):
  self.check_cancelled()
  keys=[];pending=[];seen=set(self.views)
  for group in groups:
   poses=[];index=[]
   for pose in group:
    key=self.key(pose,range_)
    if key not in seen:poses.append(tuple(map(float,pose)));index.append(key);seen.add(key)
   if poses:pending.append(poses);keys.append(index)
  if not pending:return
  start=time.perf_counter();result=self.engine.predict_batch(pending,range_);self.check_cancelled();self.stats['visibility_ms']+=(time.perf_counter()-start)*1000
  self.stats['visibility_miss']+=sum(map(len,pending));self.stats['position_groups']+=len(pending)
  for index,group in zip(keys,result):
   for key,v in zip(index,group):self.views[key]=(set(map(tuple,v.known)),set(map(tuple,v.unknown)))
 def predict(self,pose,range_):
  key=self.key(pose,range_)
  if key in self.views:self.stats['visibility_hit']+=1
  else:self.prefetch([[pose]],range_)
  a,b=self.views[key];return set(a),set(b)
 def path(self,start,goal,safe):
  token=id(safe)
  if token not in self.masks:
   if len(self.masks)>=64:self.masks.clear();self.mask_sources.clear();self.paths.clear()
   self.mask_sources[token]=safe
   self.masks[token]=np.ascontiguousarray(safe,np.uint8)
  key=(tuple(start),tuple(goal),token)
  if key in self.paths:self.stats['path_hit']+=1
  else:
   if len(self.paths)>=512:self.paths.clear()
   begin=time.perf_counter();self.paths[key]=tuple(map(tuple,self.lib.astar(start,goal,self.masks[token])));self.stats['astar_ms']+=(time.perf_counter()-begin)*1000;self.stats['path_miss']+=1
  return list(self.paths[key])

 def rank(self,v,grid,raw,old,model,cfg):
  from path_navigation import route_cells
  manager=self.manager;weights=getattr(v,'_thermal_weights',{c:1. for c in v._visibility[0]})
  start=time.perf_counter();result=self.engine.rank([(x,y,q) for (x,y),q in weights.items()],list(v._visibility[1]),route_cells(v.path),v.cell,raw,model['seconds'],old['path_m'],old['revisit'],old['score'],getattr(manager,'physical_region',0),getattr(manager,'destination',0),manager.topology.at(v.cell),manager.topology.portals,cfg,v.action=='MOVE')
  self.stats['utility_ms']+=(time.perf_counter()-start)*1000;return result

 def inspect(self,body_pose,camera,targets,now,cfg):
  start=time.perf_counter();result=self.engine.inspect(tuple(body_pose),camera,targets,now,cfg);self.stats['inspection_ms']+=(time.perf_counter()-start)*1000;return result

 def future(self,v,manager,cfg):
  return self.engine.rank([],list(v._visibility[1]),[],v.cell,0.,2.,0.,0.,0.,0,0,0,manager.topology.portals,cfg,False)['future_thermal_value_m2_equivalent']

 def merge_visibility(self,initial,known,unknown,qualities):
  rows,seen,unseen=self.lib.merge_visibility([(x,y,q) for (x,y),q in initial.items()],[list(group) for group in known],[list(group) for group in unknown],qualities)
  return {(int(x),int(y)):q for x,y,q in rows},set(map(tuple,seen)),set(map(tuple,unseen))
 def next_gain(self,first,second,current_unknown,next_unknown,terms,equivalent,future,weight):
  return self.engine.next_gain([(x,y,q) for (x,y),q in first.items()],[(x,y,q) for (x,y),q in second.items()],list(current_unknown),list(next_unknown),terms,equivalent,future,weight)
