"""Next-NBV proposals on the existing single worker; only the executor commits.

Unlike RACER's replacement of an executing UAV trajectory, this adapter waits
for the parent's measured BRAKE/LOOK/new-frame completion. Predicted coverage
exists only in the worker-owned snapshot. Route/target policies stay upstream.
"""
import copy
import math
import time
from collections import Counter,deque
import numpy as np
from active_core import wrap
from async_nbv import compatible_calibration,revalidate_candidate
from coverage_route import physical
from thermal_centric import motion_time


def route_context(planner):
    m=planner.room_manager;t=m.topology;r=getattr(m,'coverage_route',None)
    portals=tuple(sorted((p['portal_id'],tuple(sorted(t.canonical(k) for k in p['rooms']))) for p in t.portals if physical(p)))
    route=tuple(dict.fromkeys(t.canonical(k) for k in r.route)) if r else ()
    retained=tuple((k,r.return_to.get(k)) for k in ('region','branch','portal'))+(('tasks',tuple(r.return_to['tasks'])),) if r and r.return_to else ()
    return portals,route,retained


def priority_targets(planner):
    return tuple(sorted((t['target_id'],tuple(round(float(v)/.5) for v in t['position']))
        for t in planner.target_inputs()[1] if t.get('position') is not None and t.get('needs_inspection',True)))


def terminal_state(node,now):
    """Measured progress + existing acceleration/turn/stop/LOOK motion cost."""
    p=node.planner;pose=node.pose();v=node.current;tracker=node.tracker
    path=node.visual_path
    remaining=[pose[:2],*[node.grid.world(c) for c in path[getattr(tracker,'remaining_index',1):]]]
    look=p.look_time.predict(0.)['expected_seconds']
    if tracker.phase in ('BRAKE','FINAL_ALIGN','LOOK'):
        remaining=[pose[:2]]
        if tracker.phase=='LOOK' and node.settle is not None:
            look=max(.1,.7-(node.execution_now()-node.settle[0]))+.2
    twist=node.odom.twist.twist
    cost=motion_time(remaining,pose[2],v.yaw,math.hypot(twist.linear.x,twist.linear.y),twist.angular.z,
        p.cfg,node.max_speed,node.max_yaw_rate,look)
    end=node.grid.world(v.cell)
    return dict(x=end[0],y=end[1],yaw=v.yaw,pose=(*end,v.yaw,*pose[3:]),expected_v=0.,expected_w=0.,
        active_task_id=node.action_id,active_region_id=p.room_manager.topology.at(v.cell),
        expected_finish_time=now+cost['seconds'],prediction_timestamp=now,remaining_s=cost['seconds'],
        position_tolerance_m=p.cfg.get('nbv_prefetch_max_start_error_m',.5),yaw_tolerance_rad=.2)


class NextNBVPrefetch:
    def __init__(self,cfg,worker):
        self.cfg=cfg;self.worker=worker;self.parent=None;self.key=None;self.ready=None;self.completed=None
        self.requested_key=None;self.invalidated=False;self.last_request=-math.inf
        self.plan_times=deque(maxlen=32);self.validation_times=deque(maxlen=32)
        self.stats=Counter();self.reasons=Counter();self.last={};self.clock_sample=None;self.factor=1.

    def cancel(self,reason):
        if self.parent is not None:
            self.stats['invalidated']+=1;self.reasons[reason]+=1
        self.worker.cancel();self.parent=None;self.ready=None;self.completed=None;self.invalidated=True

    def _collect(self):
        result=self.worker.take_prefetch()
        if result is None:return
        if result.get('cancelled') or result.get('error'):
            if self.parent is not None:self.reasons['worker cancelled or failed']+=1
            self.ready=None;return
        self.plan_times.append(result['solver_wall_ms']/1000.)
        if self.parent==result['prefetch']['terminal']['active_task_id'] and not self.invalidated:
            self.ready=result

    def observe(self,node,now):
        wall=time.monotonic()
        if self.clock_sample is not None:
            ros,previous=self.clock_sample
            if now<ros:
                self.cancel('simulation epoch reset');self.requested_key=None
            elif wall>previous:self.factor=.8*self.factor+.2*min(2.,max(.01,(now-ros)/(wall-previous)))
        self.clock_sample=(now,wall);self._collect()
        v=node.current
        if v is None or v.action!='MOVE' or not node.autonomous:return
        if self.worker.kind=='normal' and self.worker.future is not None:return
        from path_navigation import path_signature
        key=(node.action_id,tuple(v.cell),float(v.yaw),path_signature(node.visual_path),route_context(node.planner),priority_targets(node.planner))
        if self.parent is not None and key!=self.key:
            self.cancel('active path, route or priority target changed')
        if key==self.requested_key or self.worker.future is not None:return
        if wall-self.last_request<self.cfg.get('nbv_prefetch_cooldown_s',1.):return
        terminal=terminal_state(node,now)
        recent=self.plan_times
        if not recent and self.worker.last.get('solver_wall_ms'):recent=[self.worker.last['solver_wall_ms']/1000.]
        p95=float(np.percentile(recent,95)) if len(recent) else self.cfg.get('nbv_prefetch_initial_planning_s',2.)
        validation=float(np.percentile(self.validation_times,95)) if self.validation_times else .15
        budget=(p95+validation)*self.factor+self.cfg.get('nbv_prefetch_margin_s',.5)
        if terminal['remaining_s']>budget and math.dist(node.pose()[:2],node.grid.world(v.cell))>1.:return
        parent=copy.copy(v);parent.path=list(node.visual_path)
        if parent.path:
            pose=node.pose();anchor=((pose[0]-node.grid.origin)/node.grid.res-.5,(pose[1]-node.grid.origin)/node.grid.res-.5)
            parent.path=[anchor,*parent.path[getattr(node.tracker,'remaining_index',1):]]
        meta=dict(terminal=terminal,key=key,parent=parent,actual_pose=tuple(node.pose()),
            context=route_context(node.planner),targets=priority_targets(node.planner))
        if self.worker.request(node.planner,node.grid,node.pose(),list(node.views.values()),node.policy,node.radius,now,prefetch=meta):
            self.parent=node.action_id;self.key=key;self.requested_key=key;self.invalidated=False
            self.last_request=wall;self.completed=None;self.stats['requests']+=1
            self.last=dict(parent_task_id=self.parent,terminal=terminal,trigger_phase=node.tracker.phase,request_wall=wall,trigger_budget_s=budget,planning_p95_wall_s=p95)

    def finish(self,parent,success,now):
        if parent!=self.parent:return
        if success:self.completed=(parent,now,time.monotonic())
        else:self.cancel('parent did not complete measured observation')

    def take(self,node,now):
        """No current task is replaced; all live state changes occur after LOOK."""
        self._collect()
        if self.parent is None:
            return self.worker.kind=='prefetch' and self.worker.future is not None,None
        if self.completed is None:
            if node.current is None:self.cancel('parent removed before verified completion')
            return self.worker.kind=='prefetch' and self.worker.future is not None,None
        if self.worker.future is not None:return True,None
        result=self.ready
        if result is None:
            self.parent=None;return False,None
        start=time.perf_counter();p=node.planner;g=node.grid;m=p.room_manager;pose=node.pose()
        terminal=result['prefetch']['terminal'];reason=None
        if node.current is not None or p.active is not None:return True,None
        twist=node.odom.twist.twist
        if math.hypot(twist.linear.x,twist.linear.y)>.03 or abs(twist.angular.z)>.04:return True,None
        if self.completed[0]!=terminal['active_task_id']:reason='parent task mismatch'
        elif node.tracker.phase!='IDLE':reason='controller not ready'
        elif now-result['stamp']>self.cfg.get('nbv_prefetch_max_age_s',30.):reason='expired prediction'
        elif route_context(p)!=result['prefetch']['context']:reason='route or trusted topology changed'
        elif result['planned_context'][2]!=result['prefetch']['context'][2]:reason='return scheduling requires full route commit'
        elif priority_targets(p)!=result['prefetch']['targets']:reason='priority target evidence changed'
        elif m.topology.canonical(m.topology.at(g.cell(pose)))!=m.topology.canonical(terminal['active_region_id']):reason='unexpected terminal region'
        elif not compatible_calibration(result['views'],list(node.views.values())):reason='TF or calibration changed'
        elif math.dist(pose[:2],terminal['pose'][:2])>terminal['position_tolerance_m']:reason='terminal prediction error'
        forecast=result['predicted_cells']
        if not reason and forecast and sum(not g.covered[y,x] for x,y in forecast)/len(forecast)>.35:reason='predicted observation not realized'
        candidates=[]
        if not reason:
            g.navigation_pose=tuple(pose);m.grid=g;m.presence(g,pose)
            for v in result['candidates']:
                if p.is_cooled(v,g) or m.task_blocked(v):continue
                expected_region=m.topology.canonical(m.topology.at(v.cell))
                if m.memory.get(expected_region,{}).get('status')=='COMPLETED':continue
                old_gain=v.components.get('expected_task_gain',v.components.get('expected_gain_m2',0.))
                if math.dist(pose[:2],terminal['pose'][:2])>.05 or abs(wrap(pose[2]-terminal['yaw']))>.2:
                    v.path=p.plan_path(g,g.cell(pose),v.cell,g.safe(node.radius))
                    if not v.path:self.reasons['actual-pose reconnection unsafe']+=1;continue
                    self.stats['reconnected']+=1
                rejected=revalidate_candidate(p,g,pose,list(node.views.values()),v,node.radius,now,result['stamp'])
                if rejected:self.reasons[rejected]+=1;continue
                new_gain=v.components.get('expected_task_gain',v.components.get('expected_gain_m2',0.))
                if old_gain>0 and not .5<=new_gain/old_gain<=2.:
                    reason='material coverage/target value change';break
                v.components.pop('coverage_task_id',None);candidates.append(v)
        chosen=None
        if not reason and candidates:
            # All Top-3 belong to the region chosen by the full upstream policy.
            # Rebind tasks, but never infer region exhaustion from a shortlist or
            # import snapshot-only route/task/observation history into live state.
            route=getattr(m,'coverage_route',None)
            if route:
                route.bind(p,g,pose)
                if route.return_to and m.physical_region==route.return_to['branch']:route.return_to['entered']=True
            for candidate in sorted(candidates,key=lambda v:v.utility,reverse=True):
                if route and route.task(m,candidate)[1]:continue
                chosen=candidate;break
            if chosen is not None:
                p.candidates=candidates
                region=m.topology.at(chosen.cell)
                intent=dict(result['selection'])
                intent.update(selected_region_id=f'T{region:04d}' if region else None,active_region=f'T{m.physical_region:04d}' if m.physical_region else None)
                chosen.components['region_intent']=intent;m.selection=intent;m.reason=intent.get('reason','validated next NBV')
                destination=region if region!=m.physical_region else 0
                if destination!=getattr(m,'destination',0):m.last_switch=now
                m.destination=destination
                m.activate_inspection_candidates([chosen])
        self.validation_times.append(time.perf_counter()-start)
        self.parent=None;self.ready=None
        if reason or chosen is None:
            self.stats['invalidated']+=1;self.reasons[reason or 'no live productive candidate']+=1;return False,None
        p.sequence=[chosen];p.state='SELECTED_'+chosen.action;p.reason=m.reason
        p.details=dict(prefetch=True,selected=dict(cell=chosen.cell,yaw=chosen.yaw,action=chosen.action,**chosen.components))
        self.stats['reused']+=1;self.last.update(validation_wall_s=self.validation_times[-1],solver_wall_ms=result['solver_wall_ms'])
        chosen.components['prefetch']=dict(parent_task_id=self.completed[0],snapshot_stamp=result['stamp'],validation_stamp=now)
        return True,chosen

    def diagnostic(self):
        return dict(stats=dict(self.stats),invalidations=dict(self.reasons),parent_task_id=self.parent,ready=self.ready is not None,last=self.last)
