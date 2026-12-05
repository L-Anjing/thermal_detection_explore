"""Next-NBV proposals on the existing single worker; only the executor commits.

Unlike RACER's replacement of an executing UAV trajectory, this adapter waits
for the parent's measured BRAKE/LOOK/new-frame completion. Predicted coverage
exists only in the worker-owned snapshot. Route/target policies stay upstream.
"""
import copy
import math
import time
from collections import Counter,deque
from reference_prefetch_core import NextNBVPrefetch as OriginalPrefetch
from nbv_prefetch import current_key,branch_changed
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


class NextNBVPrefetchV1(OriginalPrefetch):
    control_after_publish=False
    def __init__(self,cfg,worker):
        super().__init__(cfg,worker)
        self.events=deque(maxlen=64);self.event_serial=0;self.request_serial=0
        self.observed_key=None;self.last_changes=[];self.observed_route_stamp=None

    def event(self,kind,now=None,**fields):
        self.event_serial+=1
        self.events.append(dict(seq=self.event_serial,event=kind,request=self.request_serial,
            parent=self.parent,stamp=now,wall=time.monotonic(),**fields))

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
        return result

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

    def observe(self,node,now):
        self.audit_before(node,now);previous=self.stats['requests']
        super().observe(node,now);self.audit_request(node,now,previous)

    def _collect(self):
        previous=self.ready;super()._collect()
        if self.ready is not None and self.ready is not previous:
            self.event('ready',self.clock_sample[0] if self.clock_sample else None,ready_wall=self.ready.get('ready_wall'),solver_done_wall=self.ready.get('solver_done_wall'),
                solver_ms=self.ready['solver_wall_ms'],candidates=len(self.ready['candidates']))
            if self.completed:self.event('lead_time',self.completed[1],seconds=self.completed[2]-self.ready.get('ready_wall',time.monotonic()))

    def cancel(self,reason):
        if self.parent is not None:self.event('reject',reason=reason,changes=self.last_changes)
        super().cancel(reason)

    def finish(self,parent,success,now):
        if parent==self.parent:
            self.event('parent_finish',now,success=success)
            done=(self.ready or {}).get('ready_wall')
            if done is not None:self.event('lead_time',now,seconds=time.monotonic()-done)
        super().finish(parent,success,now)

    def forecast(self,node,result):
        cells=result['predicted_cells'];missing=[c for c in cells if not node.grid.covered[c[1],c[0]]]
        regions=Counter(str(node.planner.room_manager.topology.at(c)) for c in missing)
        return dict(predicted=len(cells),missing=len(missing),missing_by_region=dict(regions),missing_cells=[list(c) for c in sorted(missing)[:48]])

    def take(self,node,now):
        self._collect();result=self.ready;before=self.stats['invalidated'];parent=self.parent
        probe=[];forecast=None
        twist=node.odom.twist.twist
        if result is not None and self.completed and node.current is None and math.hypot(twist.linear.x,twist.linear.y)<=.03 and abs(twist.angular.z)<=.04:
            forecast=self.forecast(node,result)
            # V1's global coverage gate otherwise leaves no candidate-level
            # evidence. Probe copies at its measured stop; never commit a task.
            if forecast['predicted'] and forecast['missing']/forecast['predicted']>.35:
                probe_start=time.perf_counter()
                planner=copy.copy(node.planner)
                for rank,candidate in enumerate(result['candidates']):
                    candidate=copy.deepcopy(candidate)
                    old_score=score_evidence(candidate)
                    old=candidate.components.get('expected_gain_m2',0.)
                    terminal=result['prefetch']['terminal']
                    if math.dist(node.pose()[:2],terminal['pose'][:2])>.05 or abs(wrap(node.pose()[2]-terminal['yaw']))>.2:
                        candidate.path=planner.plan_path(node.grid,node.grid.cell(node.pose()),candidate.cell,node.grid.safe(node.radius))
                        if not candidate.path:
                            probe.append(dict(rank=rank,old_gain=old,rejected='actual-pose reconnection unsafe'));continue
                    rejected=revalidate_candidate(planner,node.grid,node.pose(),list(node.views.values()),candidate,node.radius,now,result['stamp'])
                    probe.append(dict(rank=rank,old_gain=old,new_gain=candidate.components.get('expected_gain_m2'),old_score=old_score,new_score=score_evidence(candidate),rejected=rejected))
                forecast['audit_probe_ms']=(time.perf_counter()-probe_start)*1000.
        old_reasons=self.reasons.copy();handled,candidate=super().take(node,now)
        if candidate is not None:self.event('reuse',now,completed_parent=parent,goal=list(candidate.cell),validation_s=self.validation_times[-1])
        elif self.stats['invalidated']>before:
            delta={k:v-old_reasons[k] for k,v in self.reasons.items() if v>old_reasons[k]}
            self.event('reject',now,completed_parent=parent,reasons=delta,forecast=forecast,candidates=probe)
        return handled,candidate

    def diagnostic(self):
        result=super().diagnostic();result.update(variant=self.cfg.get('nbv_prefetch_variant','v1'),events=list(self.events))
        return result


