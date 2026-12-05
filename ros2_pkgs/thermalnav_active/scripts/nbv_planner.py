"""Incremental NBV policy over the existing Grid/A*/camera model; no ROS/GT.

Predictions may include the first unknown surface along a ray, but never see
through it. Only the existing image callback can write measured coverage.
"""
import math
import time
from dataclasses import dataclass,field
import cv2
import numpy as np
from active_core import Planner,Viewpoint,astar,line_safe,ray,wrap
from nbv_feedback import ExecutionTiming,LookTimeModel,continuous_gain
from exploration_memory import RegionMemory
from runtime_evidence import MotionProgress


@dataclass
class NBVViewpoint(Viewpoint):
    components: dict=field(default_factory=dict)


def ray_visibility(occ,start,endpoints):
    """Exact batched Bresenham: occupied/first unknown stops each ray.

    Equivalent to active_core.ray per endpoint, including its tie decisions.
    This only accelerates prediction; no occupancy/coverage write path exists.
    """
    points=np.asarray(endpoints,dtype=int).reshape(-1,2);n=len(points)
    known=np.zeros(n,bool);unknown=np.zeros(n,bool)
    if not n:return known,unknown
    x=np.full(n,start[0],int);y=np.full(n,start[1],int)
    dx=np.abs(points[:,0]-x);dy=np.abs(points[:,1]-y)
    sx=np.where(x<points[:,0],1,-1);sy=np.where(y<points[:,1],1,-1);err=dx-dy
    active=np.ones(n,bool)
    while active.any():
        value=occ[y,x];at_end=(x==points[:,0])&(y==points[:,1])
        known|=active&at_end&(value==0)
        unknown|=active&at_end&(value<0)
        active&=(value==0)&~at_end
        twice=2*err;advance_x=active&(twice>-dy);advance_y=active&(twice<dx)
        x+=advance_x*sx;y+=advance_y*sy
        err-=advance_x*dy;err+=advance_y*dx
    return known,unknown


def predict_visibility(grid,pose,camera_views,max_range=7.,occ=None,cells_override=None):
    """Same calibrated three-height projection as Grid.visible, vectorized.

    Known walls stop rays. Only the first unknown cell can contribute predicted
    gain. The output sets have no write path into Grid.covered/log/support.
    """
    native=getattr(grid,'_nbv_native',None)
    if native is not None and cells_override is None:return native.predict(pose,max_range)
    if occ is None:occ=grid.occupancy()
    unknown_border=(occ<0)&(cv2.dilate((occ==0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0)
    x,y,yaw,z=pose;C=np.array([[math.cos(yaw),-math.sin(yaw),0.],[math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
    known=set();unknown=set()
    for offset,R,K,width,height in camera_views:
        origin=np.array([x,y,z])+C@offset;rotation=C@R;start=grid.cell(origin)
        if not grid.inside(start):continue
        from near_field import coverage_components
        shared=getattr(grid,'near_field_cfg',{}).get('enabled',False)
        model=coverage_components(grid,origin,rotation,K,width,height,pose[:3],occ,max_range)
        known.update(model['near']|model['footprint']|model['far'])
        r=math.ceil(max_range/grid.res)
        if shared and cells_override is None:
            lo=np.maximum(0,np.array(start)-r);hi=np.minimum(grid.size,np.array(start)+r+1)
            uy,ux=np.where(unknown_border[lo[1]:hi[1],lo[0]:hi[0]])
            cells=np.c_[ux+lo[0],uy+lo[1]]
        elif cells_override is None:
            xx,yy=np.meshgrid(np.arange(max(0,start[0]-r),min(grid.size,start[0]+r+1),2),np.arange(max(0,start[1]-r),min(grid.size,start[1]+r+1),2))
            cells=np.c_[xx.ravel(),yy.ravel()]
            # Dense first-unknown boundary avoids losing a one-cell frontier to
            # the existing measured-coverage sampler's 2-cell parity. Known cells
            # retain exactly Grid.visible's sampling and measured area semantics.
            lo=np.maximum(0,np.array(start)-r);hi=np.minimum(grid.size,np.array(start)+r+1)
            uy,ux=np.where(unknown_border[lo[1]:hi[1],lo[0]:hi[0]])
            cells=np.unique(np.concatenate((cells,np.c_[ux+lo[0],uy+lo[1]])),axis=0)
        else:cells=np.asarray(list(cells_override),dtype=int).reshape(-1,2)
        world=grid.origin+(cells+.5)*grid.res
        distances=np.linalg.norm(world-origin[:2],axis=1)
        good=(distances>.5)&(distances<=max_range)&(occ[cells[:,1],cells[:,0]]!=100)
        cells=cells[good];world=world[good]
        if not len(cells):continue
        floor=grid.ground.ground_z(world[:,0],world[:,1])
        bands=np.array(grid.near_field_cfg.get('z_bands',[.4,.9,1.4]) if shared else [.4,.9,1.4])
        samples=np.empty((len(cells),len(bands),3));samples[:,:,:2]=world[:,None,:];samples[:,:,2]=floor[:,None]+bands
        optical=(samples-origin)@rotation;uv=optical@K.T
        uv=uv[:,:,:2]/np.maximum(optical[:,:,2,None],1e-9)
        inside=(optical[:,:,2]>.1)&(uv[:,:,0]>=0)&(uv[:,:,0]<width)&(uv[:,:,1]>=0)&(uv[:,:,1]<height)
        projected=np.any(inside,axis=1) if shared and grid.near_field_cfg.get('aggregation','AND')=='OR' else np.all(inside,axis=1)
        targets=cells[projected];visible,uncertain=ray_visibility(occ,start,targets)
        if not shared:known.update(map(tuple,targets[visible].tolist()))
        unknown.update(map(tuple,targets[uncertain].tolist()))
    return known,unknown


def frontier_clusters(occ,min_cells=3):
    border=(occ==0)&(cv2.dilate((occ<0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0)
    count,labels,stats,_=cv2.connectedComponentsWithStats(border.astype(np.uint8),8)
    return [np.argwhere(labels==i)[:,::-1] for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=min_cells]


class NBVPlanner(Planner):
    def __init__(self,config,clock=time.monotonic,speed=.35,yaw_rate=.4,rotation_radius=.4):
        super().__init__();self.cfg=dict(config);self.clock=clock;self.speed=speed;self.yaw_rate=yaw_rate;self.rotation_radius=rotation_radius
        self.version='continuous_gain_feedback'
        self.look_time=LookTimeModel(self.cfg,yaw_rate)
        self.hierarchical=bool(self.cfg.get('hierarchical_enabled',False))
        if not 0<=int(self.cfg.get('transit_prediction_samples',3))<=6:raise ValueError('transit prediction samples must be 0..6')
        self.region_memory=RegionMemory(self.regions,self.cfg,self.clock)
        if min(speed,yaw_rate,self.cfg['gain_scale_m2'],self.cfg['time_scale_seconds'])<=0:raise ValueError('positive NBV scales and speed limits required')
        if not 0<=self.cfg['unknown_weight']<=1:raise ValueError('unknown_weight must be in [0,1]')
        self.history={};self.active=None;self.state='WAITING_MAP';self.details={};self.last_result={}
        self.no_gain_streak=0;self.stalled_until=0.
        self.frontier_search_cursor=0
        self.entry_failures=[]
        self.metrics=dict(completed=0,effective_observations=0,verified_observations=0,effective_looks=0,verified_looks=0,zero_gain_actions=0,low_yield_actions=0,move_timeouts=0,look_timeouts=0,sensor_timeouts=0,failures=0,invalidations=0,cooldown_rejections=0,stagnations=0,motion_stalls=0,move_stalls=0,look_stalls=0)

    def plan_path(self,grid,start,goal,safe):
        from path_navigation import smooth_path,route_safe
        native=getattr(grid,'_nbv_native',None)
        pose=getattr(grid,'navigation_pose',None);model=getattr(grid,'footprint',None)
        live=model is not None and pose is not None and start==grid.cell(pose)
        limit=float(self.cfg.get('navigation_connector_max_m',2.))
        if not math.isfinite(limit) or limit<=0:raise ValueError('navigation_connector_max_m must be positive')
        self.path_diagnostic=dict(reason='grid_search_unreachable')
        if live:
            if not model.pose_free(grid,pose):
                self.path_diagnostic=dict(reason='current_footprint_unsafe');return None
            if not safe[start[1],start[0]]:
                safe=safe.copy();safe[start[1],start[0]]=True
            # Memoize only failed connectors under effectively identical inputs.
            # Free/non-Free changes matter; log-odds/frame churn alone does not.
            free=grid.log<=-.8
            previous=getattr(self,'_failed_connection_context',None)
            if (previous is None or math.dist(previous[0][:2],pose[:2])>=.002
                    or abs(wrap(previous[0][2]-pose[2]))>=.005
                    or previous[1]!=limit or not np.array_equal(previous[2],free)
                    or not np.array_equal(previous[3],safe)):
                self._failed_connection_context=(tuple(pose),limit,free.copy(),safe.copy());self._failed_connections=set()
            if tuple(goal) in self._failed_connections:
                self.path_diagnostic=dict(reason='connection_unexecutable',cached=True);return None
        def search(a,b):
            if native is not None:return native.path(a,b,safe)
            if self.cfg.get('nbv_backend','python')=='cpp':
                from cpp_nbv import library
                return list(map(tuple,library().astar(a,b,np.asarray(safe,dtype=np.uint8))))
            return astar(a,b,safe)
        def checked_search(a,b):
            path=search(a,b)
            if not path or not self.cfg.get('smooth_navigation_enabled',False):return path
            path=smooth_path(grid,path,safe,self.cfg)
            return path if route_safe(path,safe) else None
        path=checked_search(start,goal)
        if path and live:
            anchor=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
            path=list(path);path[0]=anchor
            def certified(candidate):
                a,b=grid.world(candidate[-2]),grid.world(candidate[-1]);heading=math.atan2(b[1]-a[1],b[0]-a[0])
                return model.route_free(grid,candidate,pose,heading)
            if len(path)>1 and not certified(path):
                def cost(candidate):
                    points=np.array([grid.world(c) for c in candidate]);delta=np.diff(points,axis=0)
                    headings=np.arctan2(delta[:,1],delta[:,0]);turns=np.abs((np.diff(headings)+math.pi)%(2*math.pi)-math.pi).sum()
                    first=float(headings[0]);gap=0.
                    samples=[(*((points[0]+points[1])/2),first),(*points[1],first)]
                    for extra in (.02,.05,.1):
                        if all(model.pose_free(grid,q,extra=extra) for q in samples):gap=extra
                        else:break
                    return float(np.linalg.norm(delta,axis=1).sum())+.35*abs(wrap(first-pose[2]))+.15*turns+.05/(.05+gap)
                distances=list(np.arange(.4,limit+1e-8,.4))
                if not distances or distances[-1]<limit-1e-8:distances.append(limit)
                for expanded in (False,True):
                    choices=[];seen=set()
                    for distance in distances:
                        if (distance>1.2+1e-8)!=expanded:continue
                        for lateral in (0.,grid.res,-grid.res):
                            c=grid.cell((pose[0]+distance*math.cos(pose[2])-lateral*math.sin(pose[2]),pose[1]+distance*math.sin(pose[2])+lateral*math.cos(pose[2])))
                            if c in seen or not grid.inside(c) or not safe[c[1],c[0]]:continue
                            seen.add(c);tail=checked_search(c,goal)
                            if not tail:continue
                            candidate=[anchor,*tail]
                            if certified(candidate):choices.append(candidate)
                    if choices:
                        selected=min(choices,key=cost)
                        self.path_diagnostic=dict(reason='expanded_connection' if expanded else 'local_connection',connector_m=math.dist(grid.world(selected[0]),grid.world(selected[1])))
                        return selected
                if len(self._failed_connections)>=128:self._failed_connections.clear()
                self._failed_connections.add(tuple(goal))
                self.path_diagnostic=dict(reason='connection_unexecutable',max_connector_m=limit,cached=False)
                return None
        if path:self.path_diagnostic=dict(reason='reference_path_valid')
        return path

    def key(self, v):
        return (*v.cell, round((v.yaw + math.pi) % (2 * math.pi) - math.pi, 4))

    def thermal_target_gain(self,q):
        """Future ThermalTargetGain(q) hook. No detections, semantic or GT input."""
        return 0.

    def begin(self,v,grid,pose):
        now=self.clock();old=self.history.get(self.key(v))
        self.active=dict(v=v,new=grid.visual_new,start=now,pose=tuple(pose),timing=ExecutionTiming(now,v.action),map_changed=bool(old and self.map_recovery(old,grid)==0.))
        self.active['entry_heading']=self.entry_heading(grid,pose,v.path)
        self.active.update(geometry_targets=getattr(v,'_geometry_targets',set()),start_scan_frames=grid.frames)
        self.state='EXECUTING_'+v.action
        self.region_memory.begin(v,grid,pose)
        if self.hierarchical:self.active['progress']=MotionProgress(now,pose,self.cfg.get('motion_stall_seconds',12.))

    def observe_execution(self,phase,settled,valid_new_frame,position_error,yaw_error,pose):
        if self.active:self.active['timing'].observe(self.clock(),phase,settled,valid_new_frame,position_error,yaw_error,pose)
        if self.active and pose is not None:self.region_memory.motion(pose)
        if self.active and 'progress' in self.active:self.active['progress'].observe(self.clock(),pose,phase)

    def motion_stalled(self):return bool(self.active and 'progress' in self.active and self.active['progress'].stalled())

    @staticmethod
    def entry_heading(grid,pose,path):
        for c in path[1:]:
            x,y=grid.world(c)
            if math.hypot(x-pose[0],y-pose[1])>=.22:return math.atan2(y-pose[1],x-pose[0])
        return None

    def entry_blocked(self,grid,pose,path):
        now=self.clock();heading=self.entry_heading(grid,pose,path)
        self.entry_failures=[e for e in self.entry_failures if e['until']>now and math.dist(e['pose'][:2],pose[:2])<.6 and abs(wrap(e['pose'][2]-pose[2]))<.35]
        return heading is not None and any(abs(wrap(heading-e['heading']))<.3 for e in self.entry_failures)

    def refine_arrival(self,grid,pose,views,phase,body_speed):
        """Replan an information-equivalent settled observation pose, not the FSM.

        Adjustment stays inside the pre-existing .12rad observation tolerance.
        The caller restarts LOOK entry and still requires a new matched frame.
        """
        if not self.hierarchical or not self.active or phase!='FINAL_ALIGN':return False
        if self.cfg.get('smooth_navigation_enabled',False) and self.refine_arrival_position(grid,pose,views,body_speed):return True
        a=self.active;v=a['v'];error=abs(wrap(v.yaw-pose[2]));now=self.clock()
        if not 0.<=now-grid.last_scan<=1.:return False
        if a.get('orientation_refinement') or not .08<error<=.12 or body_speed>.07 or math.dist(pose[:2],grid.world(v.cell))>.25:
            a.pop('arrival_stable',None);return False
        previous=a.get('arrival_stable')
        if previous is None or math.dist(pose[:2],previous[1][:2])>.02 or abs(wrap(pose[2]-previous[1][2]))>.02:
            a['arrival_stable']=(now,tuple(pose));return False
        if now-previous[0]<1.:return False
        if now-a.get('arrival_checked_at',-1e9)<1.:return False
        a['arrival_checked_at']=now
        reference_known,reference_unknown=predict_visibility(grid,self.observation_pose(grid,pose,v.cell,v.yaw),views,self.cfg['observation_range'])
        known,unknown=predict_visibility(grid,self.observation_pose(grid,pose,v.cell,pose[2]),views,self.cfg['observation_range'])
        reference=reference_known|reference_unknown
        overlap=len((known|unknown)&reference)/max(1,len(reference))
        reference_gain=(sum(not grid.covered[y,x] for x,y in reference_known)+self.cfg['unknown_weight']*sum(not grid.covered[y,x] for x,y in reference_unknown))*grid.res**2
        remaining=(sum(not grid.covered[y,x] for x,y in known)+self.cfg['unknown_weight']*sum(not grid.covered[y,x] for x,y in unknown))*grid.res**2
        measured=(grid.visual_new-a['new'])*grid.res**2
        if overlap<.85 or (measured<self.cfg['min_actual_gain_m2'] and (remaining<self.cfg['min_gain_m2'] or remaining<.85*reference_gain)):return False
        a['orientation_refinement']=dict(requested_yaw=v.yaw,executed_yaw=pose[2],adjustment_rad=wrap(pose[2]-v.yaw),predicted_overlap=overlap,predicted_remaining_gain_m2=remaining,reference_current_gain_m2=reference_gain,map_scan_stamp=grid.last_scan,map_frames=grid.frames,update_stamp=now)
        v.yaw=pose[2];self.details['executed_viewpoint_yaw']=v.yaw
        return True

    def refine_arrival_position(self,grid,pose,views,body_speed):
        """One safe observation-equivalent correction inside the ORIGINAL .35m.

        This does not extend the arrival radius or accept a new camera view by
        prediction. The FSM restarts its unchanged fresh-frame observation gate.
        """
        a=self.active;v=a['v'];old=v.cell;distance=math.dist(pose[:2],grid.world(old))
        if a.get('position_refinement') or body_speed>.07 or not .18<distance<=.35 or abs(wrap(v.yaw-pose[2]))>.12:return False
        if not 0<=self.clock()-grid.last_scan<=1.:return False
        safe=grid.safe(self.cfg.get('room_footprint_radius_m',.38))
        goals=grid.safe(max(self.rotation_radius,self.cfg.get('room_footprint_radius_m',.38))+self.cfg.get('goal_margin_m',.18))
        center=grid.cell(pose);manager=getattr(self,'room_manager',None)
        reference=set().union(*predict_visibility(grid,self.observation_pose(grid,pose,old,v.yaw),views,self.cfg['observation_range']))
        if not reference:return False
        from path_navigation import segment_safe,path_signature
        choices=[]
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                c=(center[0]+dx,center[1]+dy)
                if c==old or not grid.inside(c) or not goals[c[1],c[0]]:continue
                if math.dist(grid.world(c),grid.world(old))>.35:continue
                error=math.dist(pose[:2],grid.world(c))
                if error>=min(.22,distance-.05):continue
                if manager and manager.topology.at(c)!=manager.topology.at(old):continue
                cell=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
                if not segment_safe(cell,c,safe) or (len(v.path)>1 and not segment_safe(v.path[-2],c,safe)):continue
                predicted=set().union(*predict_visibility(grid,self.observation_pose(grid,pose,c,v.yaw),views,self.cfg['observation_range'],cells_override=reference))
                overlap=len(reference&predicted)/len(reference)
                inspect=getattr(self,'inspect',None)
                if inspect is not None:
                    _,before=inspect(grid,pose,old,v.yaw);_,after=inspect(grid,pose,c,v.yaw)
                    available={t['target_id']:t['gain'] for t in after}
                    if any(t['gain']>=self.cfg.get('min_inspection_gain',.04) and available.get(t['target_id'],0.)<.85*t['gain'] for t in before):continue
                if overlap>=.85:choices.append((error,c,overlap))
        if not choices:return False
        _,cell,overlap=min(choices)
        v.cell=cell
        if v.path:v.path[-1]=cell
        a['position_refinement']=dict(original_cell=list(old),executed_cell=list(cell),
            adjustment_m=math.dist(grid.world(old),grid.world(cell)),predicted_overlap=overlap,stamp=self.clock())
        a.pop('remaining_gain_probe',None)
        v.components['executed_route_signature']=path_signature(v.path)
        return True

    def execution_snapshot(self,success=False,reason='',censored=False):
        return self.active['timing'].snapshot(self.clock(),success,reason,censored) if self.active else {}

    def map_snapshot(self,v,grid):
        cells=list(v.cells)
        if not cells:
            r=math.ceil(self.cfg.get('history_map_radius_m',2.)/grid.res)
            cells=[(x,y) for y in range(max(0,v.cell[1]-r),min(grid.size,v.cell[1]+r+1)) for x in range(max(0,v.cell[0]-r),min(grid.size,v.cell[0]+r+1))]
        cells=np.asarray(cells,dtype=np.int32);x,y=cells[:,0],cells[:,1]
        return dict(_watch=cells,_occupancy=grid.occupancy()[y,x].copy(),_covered=grid.covered[y,x].copy())

    def map_recovery(self,record,grid):
        cells=record.get('_watch')
        if cells is None or not len(cells):return 1.
        x,y=cells[:,0],cells[:,1]
        # Read the evidence at watched cells directly; do not rasterize the
        # entire grid for every candidate/history comparison.
        log=grid.log[y,x];occ=np.full(len(cells),-1,np.int8);occ[log<=-.8]=0;occ[log>=.8]=100
        changed=int(np.count_nonzero((occ!=record['_occupancy'])|(grid.covered[y,x]!=record['_covered'])))
        if changed<self.cfg.get('history_map_change_min_cells',8):return 1.
        return max(0.,1.-changed/max(1.,len(cells)*self.cfg.get('history_map_change_fraction',.2)))

    def nearby(self,v,record,grid):
        distance=math.dist(v.cell,record['cell'])*grid.res;angle=abs(wrap(v.yaw-record['yaw']))
        spatial=max(0.,1.-distance/self.cfg.get('history_position_radius_m',1.2))
        angular=max(0.,1.-angle/self.cfg.get('history_yaw_radius_rad',math.pi/4))
        return spatial*angular

    def is_cooled(self, v, grid):
        now = self.clock()
        return any((record.get('until', 0) > now and self.nearby(v, record, grid) >= 0.5 and (self.map_recovery(record, grid) > 0.25) for record in self.history.values()))

    def feedback(self, v, grid, success, reason='verified observation'):
        now = self.clock()
        key = self.key(v)
        if self.hierarchical and self.active and reason.startswith('NBV no progress: ALIGN') and (self.active.get('entry_heading') is not None):
            self.entry_failures.append(dict(pose=self.active['pose'], heading=self.active['entry_heading'], until=now + self.cfg.get('entry_failure_cooldown_seconds', 45.0)))
            self.entry_failures = self.entry_failures[-32:]
        gain = max(0, grid.visual_new - self.active['new']) * grid.res ** 2 if self.active else 0.0
        geometry_gain = 0.0
        geometry_cells = 0
        if self.active and grid.frames > self.active.get('start_scan_frames', grid.frames):
            geometry_cells = int(sum((grid.log[y, x] <= -0.8 or grid.log[y, x] >= 0.8 for (x, y) in self.active.get('geometry_targets', ()))))
            geometry_gain = geometry_cells * grid.res ** 2
        prediction = dict(getattr(v, 'components', {}))
        predicted = prediction.get('expected_gain_m2', len(v.cells) * grid.res ** 2)
        timing = self.execution_snapshot(success, reason)
        ratio = gain / max(predicted, grid.res ** 2)
        low_yield = bool(success and timing.get('valid_new_frame') and (predicted >= self.cfg['min_gain_m2']) and (ratio < self.cfg.get('low_yield_ratio', 0.25)))
        effective = gain >= self.cfg['min_actual_gain_m2']
        record = self.history.get(key, dict(failures=0, zero=0, visits=0))
        if self.active and self.active['map_changed']:
            record.update(failures=0, zero=0, low_yield=0, events=[], map_resets=record.get('map_resets', 0) + 1)
        record.update(time=now, cell=v.cell, yaw=v.yaw, gain=gain, reason=reason)
        record['visits'] += 1
        productive=self.cfg.get('efficiency_fix_enabled',False) and reason.startswith('productive_preemption:') and effective
        kind = 'success' if success else 'sensor_timeout' if reason.startswith('sensor timeout') else 'move_timeout' if 'timeout' in reason and v.action != 'LOOK' else 'look_timeout' if 'timeout' in reason else 'invalidated' if 'invalidated' in reason else 'unreachable' if any((s in reason for s in ('blocked', 'unreachable', 'footprint'))) else 'execution_failure'
        if productive:kind='productive_preemption'
        if success:
            self.metrics['completed'] += 1
            record['failures'] = 0
            self.metrics['verified_observations'] += 1
            self.metrics['verified_looks'] += int(v.action == 'LOOK')
            if effective:
                self.metrics['effective_observations'] += 1
                self.metrics['effective_looks'] += int(v.action == 'LOOK')
        elif productive:
            self.metrics['productive_preemptions']=self.metrics.get('productive_preemptions',0)+1
        else:
            self.metrics['failures'] += 1
            record['failures'] += 1
            if kind == 'move_timeout':
                self.metrics['move_timeouts'] += 1
            if kind == 'look_timeout':
                self.metrics['look_timeouts'] += 1
            if kind == 'sensor_timeout':
                self.metrics['sensor_timeouts'] += 1
            if kind == 'invalidated':
                self.metrics['invalidations'] += 1
        if not effective:
            self.metrics['zero_gain_actions'] += 1
        progress = effective or geometry_gain >= self.cfg['min_cluster_cells'] * grid.res ** 2
        if not progress:
            record['zero'] += 1
            self.no_gain_streak += 1
        else:
            self.no_gain_streak = 0
            record['zero'] = 0
        if low_yield:
            self.metrics['low_yield_actions'] += 1
        if reason.startswith('NBV no progress'):
            self.metrics['motion_stalls'] += 1
            self.metrics['look_stalls' if v.action == 'LOOK' else 'move_stalls'] += 1
        record['low_yield'] = record.get('low_yield', 0) + 1 if low_yield else 0
        events = [e for e in record.get('events', []) if now - e['time'] < self.cfg['history_seconds']]
        events.append(dict(time=now, success=bool(success), timed_out=timing.get('timed_out', False), valid_new_frame=timing.get('valid_new_frame', False), low_yield=low_yield, actual_gain_m2=gain, predicted_gain_m2=predicted, total_s=timing.get('total_s', 0.0), cause=timing.get('cause'), kind=kind))
        record['events'] = events[-self.cfg.get('history_events_per_pose', 8):]
        record['recent_visits'] = len(record['events'])
        record['recent_failures'] = sum((not e['success'] and e.get('kind')!='productive_preemption' for e in record['events']))
        record.update(self.map_snapshot(v, grid))
        multiplier = 2 ** min(3, max(record['failures'], record['zero'], record.get('low_yield', 0)) - 1)
        record['until'] = now + (min(self.cfg['max_cooldown_seconds'], self.cfg['cooldown_seconds'] * multiplier) if not success or not effective or (low_yield) else 4.0)
        record.update(predicted_gain_m2=predicted, actual_gain_m2=gain, gain_ratio=ratio, elapsed_s=timing.get('total_s', 0.0), success=bool(success), timed_out=timing.get('timed_out', False), valid_new_frame=timing.get('valid_new_frame', False), timing=timing)
        self.history[key] = record
        while len(self.history) > self.cfg['max_history']:
            self.history.pop(min(self.history, key=lambda k: self.history[k]['time']))
        if v.action == 'LOOK' and self.active:
            angle = abs(wrap(v.yaw - self.active['pose'][2]))
            self.look_time.update(angle, timing, success, reason)
        self.last_result = dict(action=v.action, kind=kind, success=success, effective=effective, predicted_gain_m2=predicted, normalized_gain=prediction.get('gain'), selection_score=prediction.get('score'), predicted_time_s=prediction.get('time_seconds'), predicted_look_time=prediction.get('look_time_model', {}), actual_gain_m2=gain, gain_ratio=ratio, low_yield=low_yield, elapsed=now - self.active['start'] if self.active else 0.0, reason=reason, timing=timing, scoring_version=self.version, planned_cell=v.cell, planned_yaw=v.yaw, recent_visits=record.get('recent_visits', record['visits']), recent_failures=record.get('recent_failures', record['failures']))
        self.last_result['move_time_factor'] = prediction.get('move_time_factor', 1.0)
        self.last_result['candidate_source'] = prediction.get('candidate_source', 'regional')
        self.last_result.update(predicted_endpoint_gain_m2=prediction.get('endpoint_gain_m2', predicted), predicted_transit_gain_m2=prediction.get('transit_gain_m2', 0.0), predicted_gain_scope=prediction.get('gain_scope', 'endpoint'))
        self.last_result.update(decision_domain=prediction.get('decision_domain', 'visual_nbv'), predicted_geometry_boundary_cells=prediction.get('expected_geometry_boundary_cells', 0), actual_geometry_boundary_cells=geometry_cells, actual_geometry_gain_m2=float(geometry_gain))
        self.last_result['planning_map_epoch'] = self.active.get('planning_map_epoch') if self.active else None
        self.last_result['orientation_refinement'] = self.active.get('orientation_refinement') if self.active else None
        self.last_result['position_refinement'] = self.active.get('position_refinement') if self.active else None
        self.last_result['remaining_gain_probe'] = self.active.get('remaining_gain_probe') if self.active else None
        self.region_memory.feedback(self.last_result)
        self.active = None
        self.state = 'UPDATE_AFTER_OBSERVATION'
        if self.no_gain_streak >= self.cfg['max_no_gain_actions']:
            self.stalled_until = now + self.cfg['stagnation_cooldown_seconds']
            self.metrics['stagnations'] += 1
            self.no_gain_streak = 0

    def revisit(self, v, grid):
        now = self.clock()
        penalty = 0.0
        for record in self.history.values():
            age = now - record['time']
            if age > self.cfg['history_seconds']:
                continue
            similarity = self.nearby(v, record, grid)
            if not similarity:
                continue
            severity = 0.0
            for event in record.get('events', []):
                recency = max(0.0, 1.0 - (now - event['time']) / self.cfg['history_seconds'])
                failure = not event['success'] and event['kind'] not in ('sensor_timeout', 'invalidated')
                amount = self.cfg.get('history_visit_penalty', 0.03) + self.cfg.get('history_failure_penalty', 0.45) * failure + self.cfg.get('history_low_yield_penalty', 0.3) * event['low_yield']
                severity += recency * amount
            penalty += similarity * self.map_recovery(record, grid) * severity
            continue
        return min(1.0, penalty)

    def score(self, v, grid, pose, clearance, radius):
        (known, unknown) = v._visibility
        unseen = {c for c in known if not grid.covered[c[1], c[0]]}
        unknown = {c for c in unknown if not grid.covered[c[1], c[0]]}
        area = (len(unseen) + self.cfg['unknown_weight'] * len(unknown)) * grid.res ** 2
        distance = sum((math.dist(a, b) * grid.res for (a, b) in zip(v.path, v.path[1:])))
        if len(v.path) > 1:
            (a, b) = v.path[:2]
            initial = math.atan2(b[1] - a[1], b[0] - a[0])
            (a, b) = v.path[-2:]
            final = math.atan2(b[1] - a[1], b[0] - a[0])
            turn = abs(wrap(initial - pose[2])) + abs(wrap(v.yaw - final))
        else:
            turn = abs(wrap(v.yaw - pose[2]))
        look_angle = abs(wrap(v.yaw - final)) if len(v.path) > 1 else turn
        time_model = self.look_time.predict(look_angle)
        seconds = distance / self.speed + (abs(wrap(initial - pose[2])) / self.yaw_rate if len(v.path) > 1 else 0.0) + time_model['expected_seconds']
        move_factor = self.region_memory.move_factor() if self.hierarchical and v.action == 'MOVE' else 1.0
        seconds *= move_factor
        if self.cfg.get('smooth_navigation_enabled',False):
            from path_navigation import route_cells
            path_cells=route_cells(v.path)
        else:path_cells = [c for (a, b) in zip(v.path, v.path[1:]) for c in ray(a, b)] or [v.cell]
        margin = min((float(clearance[y, x]) for (x, y) in path_cells)) - radius
        risk = float(np.clip(1.0 - margin / max(0.05, self.cfg['comfort_clearance'] - radius), 0.0, 1.0))
        gain = continuous_gain(area, self.cfg['gain_scale_m2'])
        cost = 2.0 * continuous_gain(seconds, self.cfg['time_scale_seconds']) if self.hierarchical else min(1.0, seconds / self.cfg['time_scale_seconds'])
        revisit = self.revisit(v, grid)
        thermal = float(np.clip(self.thermal_target_gain(v), 0.0, 1.0))
        utility = self.cfg['gain_weight'] * gain - self.cfg['cost_weight'] * cost - self.cfg['risk_weight'] * risk - self.cfg['revisit_weight'] * revisit + self.cfg['thermal_weight'] * thermal
        v.cells = unseen | unknown
        v.utility = utility
        v.components = dict(expected_gain_m2=area, known_new_m2=len(unseen) * grid.res ** 2, unknown_expected_m2=len(unknown) * grid.res ** 2, path_m=distance, turn_rad=turn, time_seconds=seconds, gain=gain, weighted_gain=self.cfg['gain_weight'] * gain, cost=cost, risk=risk, revisit=revisit, thermal=thermal, score=utility, look_time_model=time_model, move_time_factor=move_factor, transit_gain_m2=0.0, coverage_basis='stereo_height_bands')
        if self.cfg.get('smooth_navigation_enabled',False):
            from path_navigation import path_signature
            v.components.update(route_signature=path_signature(v.path),smooth_navigation=True,path_samples=len(v.path))
        return area >= self.cfg['min_gain_m2'] and (v.action == 'LOOK' or area >= self.cfg['min_move_gain_m2']) and (area / seconds >= self.cfg['min_gain_per_second']) and (utility > self.cfg['min_score'])

    def _yaws(self,grid,c,pose,cluster,views,occ):
        native=getattr(grid,'_nbv_native',None)
        if native is not None:return native.engine.generate_yaws(c,tuple(pose),cluster.tolist() if cluster is not None else [],self.cfg['max_look_yaws'],self.cfg['move_yaws_per_position'])
        wx,wy=grid.world(c)
        widths=[2*math.atan(v[3]/(2*v[2][0,0])) for v in views]
        fov=max(.1,min(widths));n=min(self.cfg['max_look_yaws'],max(4,math.ceil(2*math.pi/(.8*fov))))
        if c==grid.cell(pose):return [wrap(pose[2]+a) for a in np.arange(n)*2*math.pi/n if abs(wrap(a))>=.35]
        if cluster is not None:
            edge=cluster[np.argmin(np.linalg.norm(cluster-np.array(c),axis=1))]
            neighbours=[(int(edge[0])+dx,int(edge[1])+dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))]
            neighbours=[p for p in neighbours if grid.inside(p) and occ[p[1],p[0]]<0]
            # A ring-shaped frontier's centroid lies in already known space.
            # Aim at its local unknown side, not at the cluster centroid.
            target=np.mean(neighbours,axis=0) if neighbours else edge
            center=grid.origin+(target+.5)*grid.res;base=math.atan2(center[1]-wy,center[0]-wx)
        else:base=math.atan2(wy-pose[1],wx-pose[0])
        return [wrap(base+a) for a in np.linspace(-.5*fov,.5*fov,self.cfg['move_yaws_per_position'])]

    def observation_pose(self,grid,pose,cell,yaw):
        wx,wy=grid.world(cell)
        return self.observation_pose_xy(grid,pose,wx,wy,yaw)

    def observation_pose_xy(self,grid,pose,wx,wy,yaw):
        # Preserve calibrated body height above the measured support plane.
        # A constant odom Z at distant XY is wrong when odom Z is tilted.
        z=pose[3]
        if self.hierarchical:
            z+=float(grid.ground.ground_z(wx,wy)-grid.ground.ground_z(*pose[:2]))
        return wx,wy,yaw,z

    def execution_visibility(self,grid,pose,v,views,occ=None,transit=None):
        """Union of real-camera predictions at endpoint and remaining path.

        Path samples use forward segment tangents (move_yaw); endpoint uses
        observe_yaw. Projection/occlusion stays identical at every sample.
        Only prediction sets are returned, never written to measured coverage.
        """
        if occ is None:occ=grid.occupancy()
        endpoint=predict_visibility(grid,self.observation_pose(grid,pose,v.cell,v.yaw),views,self.cfg['observation_range'],occ)
        known,unknown=map(set,endpoint)
        if transit is None:transit=self.transit_visibility(grid,pose,v.path,views,occ)
        known|=transit[0];unknown|=transit[1]
        return (known,unknown-known),endpoint

    def transit_visibility(self,grid,pose,path,views,occ):
        known=set();unknown=set()
        count=int(self.cfg.get('transit_prediction_samples',3)) if self.hierarchical and self.cfg.get('transit_observations',True) else 0
        if count and len(path)>1:
            points=np.array([grid.world(c) for c in path]);delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1)
            valid=length>1e-9
            start=points[:-1][valid];delta=delta[valid];length=length[valid]
            if len(length):
                cumulative=np.r_[0.,np.cumsum(length)]
                fraction=np.clip(np.sum((np.array(pose[:2])-start)*delta,axis=1)/(length*length),0.,1.)
                projected=start+fraction[:,None]*delta
                nearest=int(np.argmin(np.linalg.norm(projected-np.array(pose[:2]),axis=1)))
                progress=cumulative[nearest]+fraction[nearest]*length[nearest]
                distances=np.linspace(progress,cumulative[-1],count+2)[1:-1] if cumulative[-1]-progress>1e-6 else []
                for distance in distances:
                    i=min(len(length)-1,int(np.searchsorted(cumulative,distance,side='right')-1))
                    xy=start[i]+(distance-cumulative[i])/length[i]*delta[i]
                    yaw=math.atan2(delta[i,1],delta[i,0])
                    a,b=predict_visibility(grid,self.observation_pose_xy(grid,pose,*xy,yaw),views,self.cfg['observation_range'],occ)
                    known|=a;unknown|=b
        return known,unknown-known

    def frontier_probes(self,grid,pose,reachable,goal_safe,clusters,occ):
        """Additional real safe observation poses, never invented Free/gain.

        The fast regional sampler favors nearby cells. Once exhausted, search
        multiple standoffs at every reachable frontier, including far regions
        beyond the normal nearest-cluster budget. Exact visibility and the
        unchanged score still decide whether each pose is useful.
        """
        ys,xs=np.where(reachable&goal_safe);start=grid.cell(pose)
        cells=np.c_[xs,ys]
        if not len(cells):return []
        cells=cells[(cells[:,0]%2==0)&(cells[:,1]%2==0)&(np.linalg.norm(cells-start,axis=1)*grid.res>=.8)]
        groups=[]
        for cluster in clusters:
            mask=np.ones(occ.shape,np.uint8);mask[cluster[:,1],cluster[:,0]]=0
            distances=cv2.distanceTransform(mask,cv2.DIST_L2,5)*grid.res
            if not np.any(reachable&(distances<=self.cfg['approach_distance'])):continue
            selected=[]
            # Mid/far views fit the calibrated vertical FOV; near approaches
            # alone can have zero three-height gain at a real doorway.
            for lo,hi in ((2.4,4.4),(4.4,self.cfg['observation_range']-.2),(.8,2.4)):
                choices=cells[(distances[cells[:,1],cells[:,0]]>=lo)&(distances[cells[:,1],cells[:,0]]<hi)]
                order=np.argsort(np.linalg.norm(choices-start,axis=1))
                taken=0
                for index in order:
                    c=tuple(map(int,choices[index]))
                    if any(math.dist(c,old)*grid.res<self.cfg['position_separation'] for old in selected):continue
                    edge=tuple(map(int,cluster[np.argmin(np.sum((cluster-np.array(c))**2,axis=1))]))
                    if not all(occ[y,x]==0 for x,y in ray(c,edge)):continue
                    selected.append(c);taken+=1
                    if taken==2:break
            groups.append([(c,cluster) for c in selected])
        # Interleave frontiers, so a long cluster cannot consume every batch.
        return [group[i] for i in range(6) for group in groups if i<len(group)]

    def residual_yaws(self,grid,c,occ):
        """Aim at actual unobserved known cells as well as geometry frontiers."""
        r=math.ceil(self.cfg['observation_range']/grid.res)
        x0,y0=max(0,c[0]-r),max(0,c[1]-r);x1,y1=min(grid.size,c[0]+r+1),min(grid.size,c[1]+r+1)
        ys,xs=np.where((occ[y0:y1,x0:x1]==0)&~grid.covered[y0:y1,x0:x1])
        dx=xs+x0-c[0];dy=ys+y0-c[1];valid=(dx*dx+dy*dy<=r*r)&(dx*dx+dy*dy>0)
        if not valid.any():return []
        angles=np.arctan2(dy[valid],dx[valid]);bins=np.floor((angles+math.pi)/(2*math.pi)*16).astype(int)%16
        counts=np.bincount(bins,minlength=16)
        return [wrap(-math.pi+(int(i)+.5)*2*math.pi/16) for i in np.argsort(counts)[-2:][::-1] if counts[i]>0]

    def frontier_transfer(self,grid,pose,views,probes,safe,goal_safe,clearance,occ,radius):
        """Global transfer to a newly visible first-unknown LiDAR boundary.

        This is not an accepted low-scoring visual NBV. Its explicit objective
        is measured geometry expansion; visual gain/score are kept unchanged.
        Never navigate into Unknown or predict the space behind its first hit.
        """
        ys,xs=np.where((occ<0)&(cv2.dilate((occ==0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0))
        targets=np.c_[xs,ys];start=grid.cell(pose)
        if not len(targets):return None
        # Same 10m clearing-ray range as the existing online Grid.integrate.
        def visible(c):
            _,mask=ray_visibility(occ,c,targets)
            return {tuple(t) for t in targets[mask&(np.linalg.norm(targets-c,axis=1)*grid.res<=10.)]}
        current=visible(start);ranked=[]
        for c,_ in probes:
            if not grid.inside(c) or not goal_safe[c[1],c[0]]:continue
            novel=visible(c)-current
            if len(novel)<self.cfg['min_cluster_cells']:continue
            angles=np.array([math.atan2(y-c[1],x-c[0]) for x,y in novel]);bins=np.floor((angles+math.pi)*12/(2*math.pi)).astype(int)%12
            counts=np.bincount(bins,minlength=12);best=int(np.argmax(counts))
            focused={q for q,b in zip(novel,bins) if b==best}
            if len(focused)<self.cfg['min_cluster_cells']:continue
            yaw=wrap(-math.pi+(best+.5)*2*math.pi/12)
            ranked.append((len(focused)/(1.+math.dist(start,c)*grid.res/self.speed),c,yaw,focused))
        for _,c,yaw,novel in sorted(ranked,key=lambda x:x[0],reverse=True):
            if not goal_safe[c[1],c[0]]:continue
            path=self.plan_path(grid,start,c,safe)
            if not path or self.entry_blocked(grid,pose,path):continue
            v=NBVViewpoint(c,yaw,set(),path,'MOVE')
            if self.is_cooled(v,grid):continue
            v._visibility,endpoint=self.execution_visibility(grid,pose,v,views,occ)
            visual_accepted=self.score(v,grid,pose,clearance,radius)
            endpoint_gain=(sum(not grid.covered[y,x] for x,y in endpoint[0])+self.cfg['unknown_weight']*sum(not grid.covered[y,x] for x,y in endpoint[1]))*grid.res**2
            v.components.update(candidate_source='frontier_transfer',decision_domain='visual_nbv' if visual_accepted else 'geometry_frontier_transfer',expected_geometry_boundary_cells=len(novel),endpoint_gain_m2=endpoint_gain,transit_gain_m2=max(0.,v.components['expected_gain_m2']-endpoint_gain),gain_scope='remaining_path_union')
            if not v.components.get('rectangular_footprint_safe',True):continue
            if self.cfg.get('thermal_centric_mode','baseline')!='baseline' and not visual_accepted:continue
            if not visual_accepted:v._geometry_targets=novel
            return v
        return None

    def plan(self,grid,pose,camera_views,policy='exploration',radius=.38):
        self.candidates=[];self.sequence=[];now=self.clock();occ=grid.occupancy();start=grid.cell(pose)
        self.regions.update(grid,pose)
        def stop(state,reason):self.state=state;self.reason=reason;return None
        self.details=dict(policy='exploration',predictions_only=True)
        if not camera_views or not grid.ground.ready:return stop('MAP_INSUFFICIENT','waiting for calibrated cameras and reliable ground')
        safe=grid.safe(radius);turn_safe=grid.safe(self.rotation_radius)
        goal_safe=(safe if getattr(grid,'footprint',None) is not None else grid.safe(max(radius,self.rotation_radius)+self.cfg.get('goal_margin_m',.18))) if self.hierarchical else turn_safe
        if not grid.inside(start) or not safe[start[1],start[0]]:return stop('MAP_INSUFFICIENT','no measured footprint clearance at current pose')
        if now<self.stalled_until:return stop('STALLED','bounded pause after repeated actions with no actual new coverage')
        count,labels=cv2.connectedComponents(safe.astype(np.uint8),8);reachable=labels==labels[start[1],start[0]]
        clearance=cv2.distanceTransform((occ==0).astype(np.uint8),cv2.DIST_L2,5)*grid.res
        native=getattr(grid,'_nbv_native',None)
        candidate_generation_started=time.perf_counter()
        clusters=[np.asarray(c,dtype=int) for c in native.engine.frontier_clusters(self.cfg['min_cluster_cells'])] if native is not None else frontier_clusters(occ,self.cfg['min_cluster_cells'])
        clusters.sort(key=lambda a:float(np.linalg.norm(a-np.array(start),axis=1).min()))
        room_manager=getattr(self,'room_manager',None)
        if room_manager:room_manager.update(grid,reachable,clusters)
        native=getattr(grid,'_nbv_native',None)
        if native is not None:
            proposals,reachable_frontiers=native.engine.generate_positions(start,reachable,goal_safe,[c.tolist() for c in clusters],self.cfg,self.hierarchical,bool(turn_safe[start[1],start[0]]),self.region_memory.active or (999999,999999))
            positions=[(tuple(c),clusters[i] if i>=0 else None) for c,i in proposals]
        else:
            positions=[];reachable_frontiers=0
            for i,cluster in enumerate(clusters):
                mask=np.zeros(occ.shape,np.uint8);mask[cluster[:,1],cluster[:,0]]=1
                r=math.ceil(self.cfg['approach_distance']/grid.res)
                approach=reachable&(cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0)
                if not approach.any():continue
                reachable_frontiers+=1
                if i>=self.cfg['max_clusters'] or len(positions)>=self.cfg['max_positions']:continue
                choices=[(int(x),int(y)) for y,x in np.argwhere(approach) if math.dist((x,y),start)*grid.res>=.8]
                center=np.mean(cluster,axis=0)
                choices.sort(key=lambda c:math.dist(c,start)+.3*math.dist(c,center))
                taken=[]
                for c in choices:
                    if any(math.dist(c,other)*grid.res<self.cfg['position_separation'] for other,_ in positions):continue
                    positions.append((c,cluster));taken.append(c)
                    if len(taken)>=self.cfg['positions_per_cluster']:break
            # Already mapped but unobserved space also deserves viewpoints, even
            # when it has no geometry frontier. Sampling never invents Free.
            remaining=np.argwhere(reachable&~grid.covered)
            remaining=remaining[np.argsort(np.linalg.norm(remaining-np.array(start[::-1]),axis=1))]
            for y,x in remaining:
                c=(int(x),int(y))
                if len(positions)>=self.cfg['max_positions']:break
                if x%5 or y%5 or math.dist(c,start)*grid.res<.8:continue
                if any(math.dist(c,other)*grid.res<self.cfg['position_separation'] for other,_ in positions):continue
                positions.append((c,None))
            positions=([(start,None)] if turn_safe[start[1],start[0]] else [])+positions[:self.cfg['max_positions']]
            if self.hierarchical:
                # Retain a representative in each reachable metric patch instead
                # of exhausting the budget on the nearest few cells of one ring.
                by_region={}
                ys,xs=np.where(reachable&goal_safe)
                for x,y in zip(xs,ys):
                    c=(int(x),int(y))
                    if x%4 or y%4 or math.dist(c,start)*grid.res<.8:continue
                    by_region.setdefault(self.region_memory.region_id(grid.world(c)),[]).append((c,None))
                for c,cluster in reversed(positions):
                    if c!=start and goal_safe[c[1],c[0]]:by_region.setdefault(self.region_memory.region_id(grid.world(c)),[]).insert(0,(c,cluster))
                for key,choices in by_region.items():
                    unique={c:cluster for c,cluster in choices}
                    by_region[key]=sorted(unique.items(),key=lambda q:math.dist(q[0],start))
                keys=sorted(by_region,key=lambda key:(key!=self.region_memory.active,math.dist(by_region[key][0][0],start)))
                chosen=[]
                for index in range(2):
                    for key in keys:
                        choices=[q for q in by_region[key] if all(math.dist(q[0],old[0])*grid.res>=self.cfg['position_separation'] for old in chosen)]
                        if not choices:continue
                        c,cluster=choices[0]
                        if cluster is None and clusters:cluster=min(clusters,key=lambda a:float(np.linalg.norm(a-np.array(c),axis=1).min()))
                        chosen.append((c,cluster))
                        if len(chosen)>=self.cfg['max_positions']:break
                    if len(chosen)>=self.cfg['max_positions']:break
                positions=([(start,None)] if goal_safe[start[1],start[0]] else [])+chosen
        if room_manager:positions=room_manager.extra_positions(grid,pose,reachable,goal_safe,positions)
        self.details['candidate_generation_ms']=(time.perf_counter()-candidate_generation_started)*1000.
        # Same A* implementation, using additional upper-level execution room
        # where the start permits it; the original footprint safety stays intact.
        route_safe=goal_safe if self.hierarchical and goal_safe[start[1],start[0]] else safe
        cooled=0;rejected=0;potential=0;all_known=set();filters={};best_rejected=[]
        native=getattr(grid,'_nbv_native',None);prepared={}
        if native is not None:
            from thermal_centric import adaptive_samples
            groups=[]
            for c,cluster in positions:
                path=self.plan_path(grid,start,c,route_safe)
                if not path and route_safe is not safe:path=self.plan_path(grid,start,c,safe)
                yaws=self._yaws(grid,c,pose,cluster,camera_views,occ)
                prepared[c]=(path,yaws,dict(self.path_diagnostic))
                if not path or not goal_safe[c[1],c[0]]:continue
                samples=[self.observation_pose(grid,pose,c,yaw) for yaw in yaws]
                if self.cfg.get('transit_observations',True):
                    samples += [self.observation_pose_xy(grid,pose,*xy,yaw) for xy,yaw,_ in adaptive_samples(grid,path,self.cfg)]
                groups.append(samples)
            native.prefetch(groups,self.cfg['observation_range'])
        def evaluate(c,cluster,source):
            nonlocal cooled,rejected,potential,all_known
            if native is not None:native.check_cancelled()
            if source=='regional' and c in prepared:
                path=prepared[c][0];self.path_diagnostic=dict(prepared[c][2])
            else:path=self.plan_path(grid,start,c,route_safe)
            if not path and route_safe is not safe:path=self.plan_path(grid,start,c,safe)
            if not path:
                rejected+=1;filters['path_unreachable']=filters.get('path_unreachable',0)+1
                reason=getattr(self,'path_diagnostic',{}).get('reason','grid_search_unreachable')
                filters[reason]=filters.get(reason,0)+1
                return
            if not goal_safe[c[1],c[0]]:rejected+=1;filters['goal_clearance']=filters.get('goal_clearance',0)+1;return
            if self.hierarchical and self.entry_blocked(grid,pose,path):
                filters['entry_motion_cooldown']=filters.get('entry_motion_cooldown',0)+1;return
            transit=self.transit_visibility(grid,pose,path,camera_views,occ)
            yaws=prepared[c][1] if source=='regional' and c in prepared else self._yaws(grid,c,pose,cluster,camera_views,occ)
            if source=='frontier_search':yaws+=self.residual_yaws(grid,c,occ)
            seen=set()
            for yaw in yaws:
                key=round(wrap(yaw),4)
                if key in seen:continue
                seen.add(key)
                v=NBVViewpoint(c,float(yaw),set(),path,'LOOK' if c==start else 'MOVE')
                if self.is_cooled(v,grid):cooled+=1;continue
                predicted_pose=self.observation_pose(grid,pose,c,yaw)
                v._visibility,endpoint=self.execution_visibility(grid,pose,v,camera_views,occ,transit)
                all_known|=v._visibility[0];potential+=1
                accepted=self.score(v,grid,pose,clearance,radius)
                v.components.update(candidate_source=source,predicted_body_z=predicted_pose[3])
                endpoint_gain=(sum(not grid.covered[y,x] for x,y in endpoint[0])+self.cfg['unknown_weight']*sum(not grid.covered[y,x] for x,y in endpoint[1]))*grid.res**2
                if self.cfg.get('thermal_centric_mode','baseline')!='baseline':endpoint_gain=sum(not grid.covered[y,x] for x,y in endpoint[0])*grid.res**2
                v.components.update(endpoint_gain_m2=endpoint_gain,transit_gain_m2=max(0.,v.components['expected_gain_m2']-endpoint_gain),gain_scope='remaining_path_union' if self.hierarchical and self.cfg.get('transit_observations',True) and v.action=='MOVE' else 'endpoint')
                if accepted:self.candidates.append(v)
                else:
                    a=v.components;reasons=[]
                    for failed,name in ((a['expected_gain_m2']<self.cfg['min_gain_m2'],'gain'),(v.action=='MOVE' and a['expected_gain_m2']<self.cfg['min_move_gain_m2'],'move_gain'),(a['expected_gain_m2']/a['time_seconds']<self.cfg['min_gain_per_second'],'gain_rate'),(not a.get('uses_efficiency_gate',False) and a['score']<=self.cfg['min_score'],'score'),(a.get('uses_efficiency_gate',False) and a['efficiency_m2_per_s']<self.cfg['min_gain_per_second'],'efficiency_rate')):
                        if failed:filters[name]=filters.get(name,0)+1;reasons.append(name)
                    best_rejected.append(dict(cell=list(c),yaw=float(yaw),gain_m2=a['expected_gain_m2'],score=a['score'],time_seconds=a['time_seconds'],path_m=a['path_m'],risk=a['risk'],revisit=a['revisit'],efficiency_m2_per_s=a.get('efficiency_m2_per_s'),source=source,reasons=reasons))
        for c,cluster in positions:evaluate(c,cluster,'regional')
        search=dict(enabled=self.hierarchical,total_positions=0,batch_positions=0,start=0)
        if self.hierarchical and reachable_frontiers and (not self.candidates or (hasattr(self,'search_more_candidates') and self.search_more_candidates())):
            probes=self.frontier_probes(grid,pose,reachable,goal_safe,clusters,occ)
            batch=min(len(probes),self.cfg.get('frontier_search_batch_positions',12))
            cursor=self.frontier_search_cursor%max(1,len(probes))
            for i in range(batch):
                c,cluster=probes[(cursor+i)%len(probes)]
                evaluate(c,cluster,'frontier_search')
            self.frontier_search_cursor=cursor+batch
            search.update(total_positions=len(probes),batch_positions=batch,start=cursor)
            if self.cfg.get('frontier_transfer_enabled',True) and not self.candidates and probes and cursor+batch>=len(probes):
                transfer=self.frontier_transfer(grid,pose,camera_views,probes,safe,goal_safe,clearance,occ,radius)
                if transfer:self.candidates.append(transfer)
        elif self.candidates:self.frontier_search_cursor=0
        self.metrics['cooldown_rejections']+=cooled
        if hasattr(self,'augment_candidates'):
            self.augment_candidates(grid,pose,reachable,goal_safe,clusters,occ,safe,clearance,radius)
        self.region_memory.prepare(grid,reachable,clusters,self.candidates)
        self.details.update(accepted_candidates=len(self.candidates),frontier_clusters=len(clusters),reachable_frontier_clusters=reachable_frontiers,reachable_cells=int(reachable.sum()),positions=len(positions),evaluated=potential,cooled=cooled,rejected=rejected,candidate_filters=filters,frontier_search=search,best_rejected=sorted(best_rejected,key=lambda a:a['efficiency_m2_per_s'] if a.get('efficiency_m2_per_s') is not None else a['score'],reverse=True)[:3])
        if room_manager:room_manager.prepare(self.candidates)
        if not self.candidates:
            if cooled:return stop('COOLDOWN','eligible viewpoints are in bounded cooldown')
            # Completion needs measured coverage and reachable-map evidence,
            # never frontier count alone. Only claim this bounded local region.
            sample=reachable.copy();sample[1::2,:]=False;sample[:,1::2]=False
            fraction=float(np.sum(grid.covered&sample)/max(1,np.sum(sample)))
            band=math.ceil(radius/grid.res)+1
            at_limit=bool(np.any(reachable[:band]) or np.any(reachable[-band:]) or np.any(reachable[:,:band]) or np.any(reachable[:,-band:]))
            self.details['reachable_observed_sample_fraction']=fraction
            if at_limit and not reachable_frontiers:return stop('MAP_INSUFFICIENT','reachable geometry meets bounded map limit; cannot claim completion')
            if not reachable_frontiers and not at_limit and fraction>=self.cfg['completion_observed_fraction'] and grid.covered.any():return stop('COMPLETE_LOCAL','reachable local geometry has measured coverage and no useful NBV; not global building completion')
            if not potential:return stop('MAP_INSUFFICIENT','no calibrated reachable observation pose')
            if search['batch_positions'] and search['batch_positions']<search['total_positions']:
                return stop('SEARCHING_FRONTIER','bounded search of additional safe frontier standoffs/directions; score gates unchanged')
            return stop('STALLED','reachable map remains partial but sampled safe viewpoints have no sufficient expected gain; see candidate_filters')
        self.candidates.sort(key=lambda v:v.utility,reverse=True)
        selected=self.select_candidate(self.candidates[0],grid,pose) if hasattr(self,'select_candidate') else self.candidates[0]
        if selected is None:return stop('STALLED','all candidate regions completed or temporarily deferred; retry after evidence or lease changes')
        self.sequence=[selected];self.state='SELECTED_'+selected.action;self.reason='maximum normalized NBV utility; LOOK and MOVE evaluated together'
        if selected.components.get('decision_domain')=='geometry_frontier_transfer':self.reason='global transfer to newly visible first-unknown geometry; visual score unchanged'
        if room_manager:self.reason=room_manager.reason
        self.details['selected']=dict(cell=selected.cell,yaw=selected.yaw,action=selected.action,**selected.components)
        return selected

    def invalidated(self,v,grid,pose,views,path=None):
        safe=grid.safe(self.rotation_radius)
        if not grid.inside(v.cell) or not safe[v.cell[1],v.cell[0]]:return 'candidate invalidated: observation footprint no longer safe'
        if getattr(v,'_geometry_targets',None):
            if all(grid.log[y,x]<=-.8 or grid.log[y,x]>=.8 for x,y in v._geometry_targets):return 'candidate invalidated: geometric frontier resolved'
            return ''
        occ=grid.occupancy()
        transit=None if path is None else self.transit_visibility(grid,pose,path,views,occ)
        (known,unknown),_=self.execution_visibility(grid,pose,v,views,occ,transit)
        gain=(sum(not grid.covered[y,x] for x,y in known)+self.cfg['unknown_weight']*sum(not grid.covered[y,x] for x,y in unknown))*grid.res**2
        if self.active:self.active['remaining_gain_probe']=dict(stamp=self.clock(),scan_stamp=grid.last_scan,map_frames=grid.frames,remaining_gain_m2=gain,threshold_m2=self.cfg['min_gain_m2'],known_cells=len(known),unknown_cells=len(unknown),actual_action_gain_m2=max(0,grid.visual_new-self.active['new'])*grid.res**2)
        if self.active and self.cfg.get('smooth_navigation_enabled',False):
            from path_navigation import path_signature
            self.active['remaining_gain_probe']['route_signature']=path_signature(v.path if path is None else path)
        if gain<self.cfg['min_gain_m2']:return 'candidate invalidated: expected coverage already observed or occluded'
        return ''

    def diagnostics(self):
        return dict(state=self.state, reason=self.reason, **self.details, scoring_version=self.version, hierarchical_enabled=self.hierarchical, region_memory=self.region_memory.diagnostic(), look_time_model=self.look_time.predict(1.0), metrics=dict(self.metrics), last_result=dict(self.last_result), history_size=len(self.history), top=[dict(cell=v.cell, yaw=v.yaw, action=v.action, **v.components) for v in self.candidates[:10]])
