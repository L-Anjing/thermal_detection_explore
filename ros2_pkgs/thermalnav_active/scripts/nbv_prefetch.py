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


def actionable_targets(planner):
    # Match the existing inspection stale-task age. A newly localized or
    # reactivated unresolved target changes priority; disappearance does not
    # resolve its retained task. Position jitter alone is rescored below.
    now=planner.clock();ttl=planner.cfg.get('inspection_task_stale_s',30.)
    live={t['target_id'] for t in planner.target_inputs()[1] if now-t.get('last_seen',now)<=ttl}
    return tuple(row for row in priority_targets(planner) if row[0] in live)


def target_lifecycle(planner):
    live={row[0] for row in actionable_targets(planner)}
    return tuple(sorted((t['target_id'],t.get('inspection_count',0),t.get('state'))
        for t in planner.target_inputs()[1] if t['target_id'] in live))


def score_evidence(candidate):
    c=candidate.components
    return dict(task_id=c.get('coverage_task_id'),thermal=c.get('thermal_gain_now_m2'),
        target=c.get('target_gain_m2_equivalent'),future=c.get('future_thermal_value_m2_equivalent'),
        motion_s=c.get('time_seconds'),utility=candidate.utility)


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


def current_key(node,reliable=False):
    from path_navigation import path_signature
    v=node.current
    key=(node.action_id,tuple(v.cell),float(v.yaw),path_signature(node.visual_path),route_context(node.planner),actionable_targets(node.planner) if reliable else priority_targets(node.planner))
    return (*key,target_lifecycle(node.planner)) if reliable else key


def branch_changed(old,new,planner):
    # Full route revisions and boundary evidence need revalidation; a changed
    # next branch or retained-return instruction needs the full route policy.
    t=planner.room_manager.topology
    def canonical_return(context):
        return tuple((k,t.canonical(v) if k in ('region','branch') else v) for k,v in context[2])
    if canonical_return(old)!=canonical_return(new):return True
    current=t.canonical(planner.room_manager.physical_region)
    def next_branch(context):
        route=list(dict.fromkeys(t.canonical(k) for k in context[1]))
        if current in route:route=route[route.index(current)+1:]
        return route[0] if route else None
    return next_branch(old)!=next_branch(new)


class NextNBVPrefetch:
    """V2 only: candidate rescore, full live safety validation and normal fallback."""
    control_after_publish=True
    def __init__(self,cfg,worker):
        self.cfg=cfg;self.worker=worker;self.parent=None;self.key=None;self.ready=None;self.completed=None
        self.requested_key=None;self.invalidated=False;self.last_request=-math.inf
        self.plan_times=deque(maxlen=32);self.validation_times=deque(maxlen=32)
        self.stats=Counter();self.reasons=Counter();self.last={};self.clock_sample=None;self.factor=1.
        self.events=deque(maxlen=64);self.event_serial=0;self.request_serial=0
        self.observed_key=None;self.last_changes=[];self.observed_route_stamp=None

    def event(self,kind,now=None,**fields):
        self.event_serial+=1
        self.events.append(dict(seq=self.event_serial,event=kind,request=self.request_serial,
            parent=self.parent,stamp=now,wall=time.monotonic(),**fields))

    def audit_before(self,node,now):
        if node.current is None:return
        key=current_key(node,self.control_after_publish)
        if self.parent is not None and key!=self.observed_key:
            changes=self.changes(node,key);self.last_changes=changes
            if changes:self.event('context',now,changes=changes,goal=list(key[1]),yaw=key[2],route=list(key[4][1]))
        self.observed_key=key
        route=node.planner.room_manager.coverage_route
        version=(node.planner.room_manager.topology.revision,getattr(route,'serial',0))
        if self.parent is not None and self.observed_route_stamp is not None and version!=self.observed_route_stamp:
            self.event('version_update',now,version=version)
        self.observed_route_stamp=version

    def audit_request(self,node,now,previous):
        if self.stats['requests']==previous:return
        self.request_serial+=1;self.observed_key=current_key(node,self.control_after_publish)
        self.event('request',now,phase=node.tracker.phase,terminal=self.last['terminal'],
            capture_ms=self.worker.capture_ms,route=list(self.key[4][1]),targets=[r[0] for r in self.key[5]])

    def forecast(self,node,result):
        cells=result['predicted_cells'];missing=[c for c in cells if not node.grid.covered[c[1],c[0]]]
        regions=Counter(str(node.planner.room_manager.topology.at(c)) for c in missing)
        return dict(predicted=len(cells),missing=len(missing),missing_by_region=dict(regions),missing_cells=[list(c) for c in sorted(missing)[:48]])

    def observe(self,node,now):
        self.audit_before(node,now);previous_requests=self.stats['requests']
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
        key=current_key(node,True)
        if self.parent is not None:
            changes=self.changes(node,key)
            material=[v for v in changes if v in ('parent_identity','terminal_goal_material','terminal_yaw_material','route_branch_material','priority_target_new','target_task_priority_changed')]
            if material:self.cancel(','.join(material))
            else:return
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
            # Once following has ended, arrival refinement may move the goal
            # while visual_path still ends at the old reference point. That
            # historical tail is not a future excursion back to the old goal.
            tail=[] if node.tracker.phase in ('BRAKE','FINAL_ALIGN','LOOK') else parent.path[getattr(node.tracker,'remaining_index',1):]
            parent.path=[anchor,*tail]
        meta=dict(variant='v2',terminal=terminal,key=key,parent=parent,actual_pose=tuple(node.pose()),
            context=route_context(node.planner),targets=key[5],priority_state=key[6])
        if self.worker.request(node.planner,node.grid,node.pose(),list(node.views.values()),node.policy,node.radius,now,prefetch=meta):
            self.parent=node.action_id;self.key=key;self.requested_key=key;self.invalidated=False
            self.last_request=wall;self.completed=None;self.stats['requests']+=1
            self.last=dict(parent_task_id=self.parent,terminal=terminal,trigger_phase=node.tracker.phase,request_wall=wall,trigger_budget_s=budget,planning_p95_wall_s=p95)
            self.audit_request(node,now,previous_requests)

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
        elif branch_changed(result['prefetch']['context'],route_context(p),p):reason='route branch changed'
        elif result['planned_context'][2]!=result['prefetch']['context'][2]:reason='return scheduling requires full route commit'
        elif {r[0] for r in actionable_targets(p)}-{r[0] for r in result['prefetch']['targets']}:reason='new priority target'
        elif target_lifecycle(p)!=result['prefetch']['priority_state']:reason='target_task_priority_changed'
        elif not compatible_calibration(result['views'],list(node.views.values())):reason='TF or calibration changed'
        elif math.dist(pose[:2],terminal['pose'][:2])>terminal['position_tolerance_m']:reason='terminal prediction error'
        forecast=self.forecast(node,result)
        self.event('validation',now,forecast=forecast,actual_pose=list(pose),geometry_version=node.grid.frames)
        candidate_events=[]
        candidates=[]
        if not reason:
            g.navigation_pose=tuple(pose);m.grid=g;m.presence(g,pose)
            camera,targets=p.target_inputs();m.set_targets(targets,camera is not None)
            endpoint_safe=g.safe(p.rotation_radius)
            for rank,v in enumerate(result['candidates']):
                # Match NBVPlanner.invalidated's observation endpoint gate in
                # addition to the complete oriented rectangle route below.
                if not g.inside(v.cell) or not endpoint_safe[v.cell[1],v.cell[0]]:
                    candidate_events.append(dict(rank=rank,rejected='current observation endpoint unsafe'));continue
                if p.is_cooled(v,g) or m.task_blocked(v):
                    candidate_events.append(dict(rank=rank,rejected='completed, cancelled or cooled task'));continue
                expected_region=m.topology.canonical(m.topology.at(v.cell))
                if m.memory.get(expected_region,{}).get('status')=='COMPLETED':
                    candidate_events.append(dict(rank=rank,rejected='completed region'));continue
                if (expected_region!=m.physical_region and forecast['missing_by_region'].get(str(m.physical_region),0)
                    and m.memory.get(m.physical_region,{}).get('status')!='COMPLETED'):
                    # The full snapshot policy may have exhausted this region
                    # only because it forecast the parent's observations. A
                    # foreign-region shortlist cannot prove live exhaustion.
                    candidate_events.append(dict(rank=rank,rejected='region departure depends on unrealized local coverage'));continue
                old_gain=v.components.get('expected_task_gain',v.components.get('expected_gain_m2',0.))
                old_score=score_evidence(v)
                if math.dist(pose[:2],terminal['pose'][:2])>.05 or abs(wrap(pose[2]-terminal['yaw']))>.2:
                    v.path=p.plan_path(g,g.cell(pose),v.cell,g.safe(node.radius))
                    if not v.path:
                        self.reasons['actual-pose reconnection unsafe']+=1;candidate_events.append(dict(rank=rank,rejected='actual-pose reconnection unsafe'));continue
                    self.stats['reconnected']+=1
                rejected=revalidate_candidate(p,g,pose,list(node.views.values()),v,node.radius,now,result['stamp'])
                if rejected is None and expected_region!=m.physical_region:
                    route=getattr(m,'coverage_route',None)
                    legs=result.get('candidate_legs',[[] for _ in result['candidates']])[rank]
                    portals=[q for q in m.topology.portals if physical(q)]
                    if route and (legs or portals):
                        legs=[(m.topology.canonical(a),m.topology.canonical(b),portal) for a,b,portal in legs]
                        begin=next((i for i,l in enumerate(legs) if l[0]==m.physical_region),None)
                        route.grid=g;route.portals=portals
                        if begin is None or not route.follows(m,v,legs[begin:]):rejected='trusted portal path changed'
                if rejected:
                    self.reasons[rejected]+=1;candidate_events.append(dict(rank=rank,rejected=rejected));continue
                new_gain=v.components.get('expected_task_gain',v.components.get('expected_gain_m2',0.))
                candidate_events.append(dict(rank=rank,goal=list(v.cell),old_gain=old_gain,new_gain=new_gain,old_score=old_score,new_score=score_evidence(v),rejected=None))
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
        self.event('candidates',now,outcomes=candidate_events)
        self.validation_times.append(time.perf_counter()-start)
        self.parent=None;self.ready=None
        if reason or chosen is None:
            self.stats['invalidated']+=1;self.reasons[reason or 'no live productive candidate']+=1
            self.event('reject',now,reason=reason or 'no live productive candidate',forecast=forecast);return False,None
        p.sequence=[chosen];p.state='SELECTED_'+chosen.action;p.reason=m.reason
        self.stats['reused']+=1;self.last.update(validation_wall_s=self.validation_times[-1],solver_wall_ms=result['solver_wall_ms'])
        chosen.components['prefetch']=dict(parent_task_id=self.completed[0],snapshot_stamp=result['stamp'],validation_stamp=now)
        p.details=dict(prefetch=True,selected=dict(cell=chosen.cell,yaw=chosen.yaw,action=chosen.action,**chosen.components))
        if result.get('detection_shadow') is not None:p.details['detection_shadow']=result['detection_shadow']
        if result.get('hybrid_shadow') is not None:p.details['hybrid_shadow']=result['hybrid_shadow']
        self.event('reuse',now,completed_parent=self.completed[0],goal=list(chosen.cell),validation_s=self.validation_times[-1])
        return True,chosen

    def changes(self,node,key):
        old=self.key
        if old is None:return []
        result=[]
        if key[0]!=old[0]:result.append('parent_identity')
        distance=math.dist(key[1],old[1])*node.grid.res
        if distance:
            result.append('terminal_goal_material' if distance>self.cfg.get('nbv_prefetch_max_start_error_m',.5) else 'terminal_goal_refinement')
        if abs(wrap(key[2]-old[2]))>.2:result.append('terminal_yaw_material')
        elif key[2]!=old[2]:result.append('terminal_yaw_update')
        if key[3]!=old[3]:result.append('path_shape_update')
        if key[4]!=old[4]:
            result.append('route_branch_material' if branch_changed(old[4],key[4],node.planner) else 'route_evidence_update')
        if key[5]!=old[5]:
            result.append('priority_target_new' if {r[0] for r in key[5]}-{r[0] for r in old[5]} else 'target_evidence_update')
        if key[6]!=old[6]:result.append('target_task_priority_changed')
        return result

    def _collect(self):
        previous=self.ready
        result=self.worker.take_prefetch()
        if result is None:return
        if result.get('cancelled') or result.get('error'):
            if self.parent is not None:self.reasons['worker cancelled or failed']+=1
            self.ready=None;return
        self.plan_times.append(result['solver_wall_ms']/1000.)
        if self.parent==result['prefetch']['terminal']['active_task_id'] and not self.invalidated:
            self.ready=result
        if self.ready is not None and self.ready is not previous:
            self.event('ready',self.clock_sample[0] if self.clock_sample else None,ready_wall=self.ready.get('ready_wall'),solver_done_wall=self.ready.get('solver_done_wall'),solver_ms=self.ready['solver_wall_ms'],candidates=len(self.ready['candidates']))
            if self.completed:self.event('lead_time',self.completed[1],seconds=self.completed[2]-self.ready.get('ready_wall',time.monotonic()))
            self.plan_times[-1]=self.worker.last.get('response_wall_ms',self.ready['solver_wall_ms'])/1000.


    def cancel(self,reason):
        if self.parent is not None:self.event('reject',reason=reason,changes=self.last_changes)
        if self.parent is not None:
            self.stats['invalidated']+=1;self.reasons[reason]+=1
        self.worker.cancel();self.parent=None;self.ready=None;self.completed=None;self.invalidated=True

    def finish(self,parent,success,now):
        if parent==self.parent:
            self.event('parent_finish',now,success=success)
            done=(self.ready or {}).get('ready_wall')
            if done is not None:self.event('lead_time',now,seconds=time.monotonic()-done)
        if parent!=self.parent:return
        if success:self.completed=(parent,now,time.monotonic())
        else:self.cancel('parent did not complete measured observation')

    def diagnostic(self):
        return dict(stats=dict(self.stats),invalidations=dict(self.reasons),parent_task_id=self.parent,ready=self.ready is not None,last=self.last,variant='v2',events=list(self.events))

