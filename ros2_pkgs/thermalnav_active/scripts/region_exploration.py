"""Opt-in region completion and event policy over the existing room memory.

Grid.covered remains the only thermal observation map. Completion refers to the
known reachable three-height camera proxy, never verified whole-room human search.
"""
import copy
import math
import hashlib
from collections import Counter
import cv2
import numpy as np
from intent_exploration import IntentRegionMemory


def rid(key): return f'T{key:04d}' if key else None

def reachable_frontier_ids(reachable,clusters,kernel):
    # The approach kernel is symmetric: intersection with a dilated frontier
    # equals frontier intersection with dilated reachability. Dilate once.
    near=cv2.dilate(reachable.astype(np.uint8),kernel)>0
    return {i for i,cluster in enumerate(clusters) if np.any(near[cluster[:,1],cluster[:,0]])}


class RegionExploration(IntentRegionMemory):
    def __init__(self, cfg, clock):
        super().__init__(cfg, clock)
        self.inspection_tasks={};self.latest_target_ids=set();self.blocked_tasks=[];self.task_stats=Counter();self.targets = {}; self.targets_fresh = False
        from coverage_route import CoverageRoute
        self.coverage_route = CoverageRoute(cfg, clock) if cfg.get('region_route_mode','baseline')=='racer_route_v1' else None
        self.last_switch = -math.inf
        self.completion_epoch = {}; self.streak = {}; self.deferred_at = {}
        self.target_history = {}; self.target_anchors = {}
        self.empty_since = {};self.region_archive={};self.start_cell=None;self.last_portal_presence=None
    def presence(self,grid,pose):
        previous=self.last_portal_presence
        super().presence(grid,pose)
        if self.start_cell is None:self.start_cell=grid.cell(pose)
        if self.topology.tracker is not None:
            for portal in self.topology.portals:
                x,y=portal['cell'];portal['observed']=portal.get('observed',False) or bool(grid.covered[y,x])
                if previous and previous[1]!=self.physical_region and self.physical_region and previous[1] and portal.get('wall_supported') and not portal.get('tentative',True):
                    old_cell,old_region=previous
                    if {self.topology.canonical(old_region),self.topology.canonical(self.physical_region)}==set(portal['rooms']) and old_cell!=grid.cell(pose) and portal.get('traversable') and math.dist(portal['cell'],grid.cell(pose))*grid.res<1.:
                        portal['passed_count']+=1
                        portal['last_direction']=[self.topology.canonical(old_region),self.physical_region]
                        portal['last_passed_at']=self.clock()
                        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':self.branch_entry_portal=portal.get('portal_id')
            self.last_portal_presence=(grid.cell(pose),self.physical_region)



    def set_targets(self, targets, fresh):
        self.targets_fresh = fresh
        self.latest_target_ids={t['target_id'] for t in targets} if fresh else set()
        # Keep unresolved old records: disappearance/packet expiry is not dismissal.
        for target in targets:
            self.targets[target['target_id']] = copy.deepcopy(target)
            key=target['target_id']
            if key not in self.target_anchors and not self.cfg.get('efficiency_fix_enabled',False):
                origin=target.get('observer_origin')
                cell=self.grid.cell(origin) if origin is not None and hasattr(self,'grid') else self.last_presence
                if cell is not None:self.target_anchors[key]=tuple(cell)
        if not self.cfg.get('efficiency_fix_enabled',False):
            while len(self.targets) > 128: self.targets.pop(next(iter(self.targets)))
        else:self.refresh_inspection_tasks()

    def refresh_inspection_tasks(self):
        """One task per existing track; historical evidence remains in targets."""
        if not self.cfg.get('efficiency_fix_enabled',False):return
        now=self.clock();grid=getattr(self,'grid',None);labels=self.topology.labels
        for key,target in self.targets.items():
            old=self.inspection_tasks.get(key,{})
            region=None;position=target.get('position');seen=float(target.get('last_seen',-1e9))
            if not target.get('needs_inspection',True):state='RESOLVED'
            elif key not in self.latest_target_ids or now-seen>self.cfg.get('inspection_task_stale_s',30.):state='STALE'
            elif position is None:state='UNLOCALIZED'
            elif now-target.get('last_position_stamp',seen)>self.cfg.get('target_max_age_seconds',60.):state='REVISIT_REQUIRED'
            else:
                state='REVISIT_REQUIRED'
                if grid is not None and labels is not None:
                    x,y=grid.cell(position);radius=math.ceil(1./grid.res)
                    if grid.inside((x,y)):
                        region=int(labels[y,x]) or None
                        if region is None:
                            patch=labels[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
                            neighbors=set(map(int,np.unique(patch[patch>0])))
                            if len(neighbors)==1:region=neighbors.pop()
                        if region is not None:state='ACTIVE_UNRESOLVED'
            evidence=(target.get('last_seen'),target.get('inspection_count',0),target.get('last_position_stamp'))
            self.inspection_tasks[key]=dict(state=state,region=region,evidence=evidence,updated=now,
                activated=old.get('activated',now) if old.get('evidence')==evidence else now,
                revisit_queued=state in ('STALE','REVISIT_REQUIRED') and position is not None and target.get('needs_inspection',True),history_retained=True)
        self.task_stats=Counter(t['state'] for t in self.inspection_tasks.values())

    def _task_key(self,v):return (tuple(v.cell),round(v.yaw/.35))

    def _task_evidence(self,v):
        x,y=v.cell;r=math.ceil(1./self.grid.res)
        patch=self.grid.occupancy()[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
        region=self.topology.at(v.cell)
        targets=sorted((t['target_id'],t.get('inspection_count',0)) for t in self.targets.values() if self.inspection_tasks.get(t['target_id'],{}).get('state')=='ACTIVE_UNRESOLVED' and self.inspection_tasks[t['target_id']].get('region')==region)
        return hashlib.sha256(patch.tobytes()+repr(targets).encode()).hexdigest()[:16]

    def task_blocked(self,v):
        now=self.clock();self.blocked_tasks=[t for t in self.blocked_tasks if t['until']>now]
        for task in self.blocked_tasks:
            if math.dist(v.cell,task['cell'])*self.grid.res<.4 and abs(math.atan2(math.sin(v.yaw-task['yaw']),math.cos(v.yaw-task['yaw'])))<.35:
                if self._task_evidence(v)==task['evidence']:return True
        return False

    def feedback(self,grid,result):
        task=getattr(self,'current',None)
        super().feedback(grid,result)
        if not self.cfg.get('efficiency_fix_enabled',False):return
        productive=result.get('kind')=='productive_preemption'
        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b' and not result.get('success') and not productive:
            self.destination=0;self.commitment_release_reason='actual task/path failure'
        if self.events:self.events[-1]['productive_preemption']=productive
        if task and not result.get('success') and not productive:
            from types import SimpleNamespace
            v=SimpleNamespace(cell=task['cell'],yaw=result.get('planned_yaw',0.))
            self.blocked_tasks.append(dict(cell=tuple(v.cell),yaw=v.yaw,evidence=self._task_evidence(v),until=self.clock()+self.cfg.get('region_deferred_retry_s',30.)))
            self.blocked_tasks=self.blocked_tasks[-64:]

    @staticmethod
    def target_state(t):
        return [t.get('state'), t.get('inspection_count', 0), t.get('needs_inspection', True)]

    def update(self, grid, reachable=None, clusters=()):
        tracking=bool(self.cfg.get('stable_region_tracking_enabled',False) and self.topology.tracker is not None)
        if tracking:self.region_archive.update({k:copy.deepcopy(v) for k,v in self.memory.items()})
        super().update(grid, reachable, clusters)
        if tracking:
            for key,record in self.memory.items():
                old=self.region_archive.get(key,{})
                for field in ('status','completion_reason','completed_at','reopened_reason'):
                    if field in old:record[field]=old[field]
                record['lineage']=[dict(e) for e in self.topology.tracker.lineage if key==e.get('parent') or key==e.get('survivor') or key in e.get('children',[]) or key in e.get('sources',[])] if self.topology.tracker else []
        self.grid = grid
        self.refresh_inspection_tasks()
        if reachable is None:
            for r in self.memory.values():r.setdefault('status','UNEXPLORED')
            if tracking:self.region_archive.update({k:copy.deepcopy(v) for k,v in self.memory.items()})
            return
        self.reachable = reachable.copy()
        approach_px = math.ceil(self.cfg.get('approach_distance', 1.8)/grid.res)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*approach_px+1, 2*approach_px+1))
        reachable_frontiers = reachable_frontier_ids(reachable,clusters,kernel)
        for key, r in self.memory.items():
            mask = self.topology.labels == key
            denominator = mask & reachable
            total = int(denominator.sum()); observed = int((denominator & grid.covered).sum())
            frontier = set(r['frontier_ids']); geo = sorted(frontier & reachable_frontiers)
            blocked = sorted(frontier-reachable_frontiers)
            pending = []
            for t in self.targets.values():
                if not t.get('needs_inspection', True): continue
                if self.cfg.get('efficiency_fix_enabled',False):
                    task=self.inspection_tasks.get(t['target_id'],{})
                    if task.get('state')=='ACTIVE_UNRESOLVED' and task.get('region')==key:pending.append(t['target_id'])
                    continue
                cell = grid.cell(t['position']) if t.get('position') is not None else self.target_anchors.get(t['target_id'])
                if (cell is not None and self.topology.at(cell) == key) or (cell is None and key == self.physical_region):
                    pending.append(t['target_id'])
            previous_status=r.get('status');old_record=self.region_archive.get(key,{})
            previous_completion=r.get('completion_reason')
            r.update(region_id=rid(key), geo_frontiers=geo, unreachable_frontiers=blocked,
                     thermal_coverage=observed/max(1, total), thermal_covered_cells=observed,
                     thermal_required_cells=total, thermal_unreachable_cells=int((mask & ~reachable & ~grid.covered).sum()),
                     thermal_coverage_basis='known footprint-reachable cells; actual calibrated thermal three-height proxy',
                     pending_targets=pending,
                     portals=[p for p in self.topology.portals if key in p['rooms']],
                     last_visit=max((e['time'] for e in self._recent(key)), default=None),
                     completion_reason=None, deferred_reason=None)
            stable = (self.targets_fresh and total > 0 and not geo and not blocked and not pending and
                      not any(p.get('tentative',True) for p in r['portals']) and
                      r['thermal_coverage'] >= self.cfg.get('region_completion_coverage', .85))
            # Repeated planning against the same image cannot finish a region.
            epoch = float(np.max(grid.last_seen[mask & grid.covered])) if np.any(mask & grid.covered) else -math.inf
            if epoch > 0 and self.completion_epoch.get(key) != epoch:
                self.streak[key] = self.streak.get(key, 0)+1 if stable else 0
                self.completion_epoch[key] = epoch
            if not stable: self.streak[key] = 0
            recent = self._recent(key)[-self.cfg.get('region_stall_actions', 3):]
            stalled = len(recent) >= self.cfg.get('region_stall_actions', 3) and all(
                (not e['success'] and not e.get('productive_preemption')) or (e['valid_frame'] and e['gain_m2'] < self.cfg['min_actual_gain_m2'] and
                                      not e.get('target_progress')) for e in recent)
            state = 'ACTIVE' if key == self.physical_region else 'UNEXPLORED'
            if self.streak.get(key, 0) >= self.cfg.get('region_completion_observations', 3):
                state = 'COMPLETED'; r['completion_reason'] = 'stable_geometry_and_thermal_proxy_no_pending_targets'
            elif total == 0 or blocked or stalled:
                state = 'DEFERRED'
                r['deferred_reason'] = 'unreachable_frontiers_or_area' if total == 0 or blocked else 'repeated_low_gain_or_execution_failure'
                self.deferred_at.setdefault(key, self.clock())
            else: self.deferred_at.pop(key, None)
            if tracking and previous_status=='COMPLETED':
                new_unseen=(total-observed)*grid.res**2-max(0,old_record.get('thermal_required_cells',0)-old_record.get('thermal_covered_cells',0))*grid.res**2
                if new_unseen<self.cfg.get('region_reopen_unseen_area_m2',1.) and not pending:
                    state='COMPLETED';r['completion_reason']=previous_completion or 'retained_spatial_completion'
                else:r['reopened_reason']='new_unobserved_geometry' if new_unseen>=self.cfg.get('region_reopen_unseen_area_m2',1.) else 'pending_target_world_evidence'
            r['status'] = state
            if state=='COMPLETED':r.setdefault('completed_at',self.clock())
        if tracking:self.region_archive.update({k:copy.deepcopy(v) for k,v in self.memory.items()})
        present = set(self.region_archive) if tracking else set(self.memory)
        for data in (self.streak, self.completion_epoch, self.deferred_at):
            for key in list(data):
                if key not in present: data.pop(key)

    def activate_inspection_candidates(self,candidates):
        if self.cfg.get('efficiency_fix_enabled',False):
            # A valid reachable inspection pose supplies task ownership without
            # assigning a bearing-only detection to the observer's room.
            for candidate in candidates:
                region=self.topology.at(candidate.cell)
                for term in candidate.components.get('inspection_terms',[]):
                    task=self.inspection_tasks.get(term['target_id'])
                    if task is not None and region and term.get('gain',0.)>0 and task['state'] in ('ACTIVE_UNRESOLVED','REVISIT_REQUIRED'):
                        task.update(state='ACTIVE_UNRESOLVED',region=region,activation_reason='safe_inspection_view')
                        record=self.memory.get(region,{})
                        if term['target_id'] not in record.get('pending_targets',[]):record.setdefault('pending_targets',[]).append(term['target_id'])
                        if record.get('status')=='COMPLETED':record.update(status='ACTIVE' if region==self.physical_region else 'UNEXPLORED',reopened_reason='active_reachable_inspection_task')
            self.task_stats=Counter(t['state'] for t in self.inspection_tasks.values())

    def prepare(self, candidates):
        super().prepare(candidates)
        self.activate_inspection_candidates(candidates)
        # A continuously exhausted candidate search is evidence of deferral,
        # not completion. Bounded frontier batches get time to finish first.
        for key, r in self.memory.items():
            if self.groups.get(key): self.empty_since.pop(key, None)
            elif r.get('status') != 'COMPLETED':
                self.empty_since.setdefault(key, self.clock())
                if self.clock()-self.empty_since[key] >= self.cfg.get('region_candidate_stall_s', 15.):
                    r.update(status='DEFERRED', deferred_reason='no_safe_productive_nbv')
                    self.deferred_at.setdefault(key, self.clock())





    def begin(self,v,grid,pose):
        key=self.topology.at(v.cell)
        if self.memory.get(key,{}).get('status')=='DEFERRED':self.deferred_at[key]=self.clock()
        super().begin(v,grid,pose)

    def choose(self, candidates):
        self.prepare(candidates)
        efficient=self.cfg.get('efficiency_fix_enabled',False)
        if self.coverage_route:
            candidates=[v for v in candidates if not self.coverage_route.task(self,v)[1]]
            self.prepare(candidates)
        choices = {k: max(valid, key=lambda v: v.utility) for k, vs in self.groups.items() if (valid:=[v for v in vs if not efficient or not self.task_blocked(v)])}
        if efficient and not choices:
            self.reason='GLOBAL_STALLED: no safe productive candidate outside failed-task cooldown; retry after task evidence/expiry'
            return None
        if not choices: return candidates[0] if candidates else None
        local = self.physical_region; now = self.clock()
        available = {k: v for k, v in choices.items() if self.memory[k].get('status') not in ('COMPLETED', 'DEFERRED')}
        if efficient and not available:
            # Retry a different valid task only when no active region offers work.
            # A deferred local region must not displace a productive other region.
            available.update({k:v for k,v in choices.items() if self.memory[k].get('status')!='COMPLETED'})
        # Recheck deferred areas after a bounded lease; no permanent blacklist.
        if not available:
            available = {k: v for k, v in choices.items() if self.memory[k].get('status') != 'COMPLETED' and
                         now-self.deferred_at.get(k, -math.inf) >= self.cfg.get('region_deferred_retry_s', 30.)}
        if not available:
            self.reason = ('GLOBAL_STALLED: all remaining safe candidates belong to completed regions' if efficient else 'all candidate regions completed or temporarily deferred')
            return None
        best = max(available, key=lambda k:available[k].utility)
        if local in available:
            # Finish useful local search; an outstanding target cannot be bypassed
            # by TargetAwareNBV's former final global max().
            best = local; self.reason = 'stay: active region has safe productive NBVs'
        else: self.reason = 'switch: current region completed, deferred or has no productive NBV'
        # A destination lease prevents switching back while still in transit.
        leased = getattr(self, 'destination', 0)
        if leased in available and now-self.last_switch < self.cfg.get('region_switch_hysteresis_s', 10.): best = leased
        if best != local and best != leased: self.last_switch = now; self.destination = best
        elif best == local: self.destination = 0
        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':
            from thermal_centric import branch_choice
            best=branch_choice(available,local,leased,self.cfg)
            self.destination=best if best!=local else 0
            self.reason='thermal V1 branch commitment; release on low productivity, better region or important target'
        if self.coverage_route:
            guided=self.coverage_route.choose(self,available,self.groups)
            if guided is not None:
                best=guided;self.destination=best if best!=local else 0
                self.reason=self.coverage_route.reason
        chosen = available[best]
        chosen.components['region_intent'] = dict(intent='CONTINUE_CURRENT_REGION' if best == local else 'EXPLORE_NEW_REGION',
            selected_region_id=rid(best), active_region=rid(local), reason=self.reason, source='region_by_region', search_complete=False)
        self.selection = chosen.components['region_intent']
        return chosen

    def diagnostic(self):
        d = super().diagnostic()
        if self.coverage_route:d['global_coverage_route']=self.coverage_route.diagnostic()
        d.update(region_by_region=True, region_status={rid(k): r.get('status') for k, r in self.memory.items()},
                 completed_regions=sum(r.get('status') == 'COMPLETED' for r in self.memory.values()),
                 pending_targets=sum(t.get('needs_inspection', True) for t in self.targets.values()))
        if self.cfg.get('efficiency_fix_enabled',False):
            d.update(inspection_task_states=dict(self.task_stats),pending_targets=self.task_stats.get('ACTIVE_UNRESOLVED',0),historical_target_records=len(self.targets),unlocalized_tasks=self.task_stats.get('UNLOCALIZED',0),revisit_required_tasks=self.task_stats.get('REVISIT_REQUIRED',0),failed_task_cooldowns=len(self.blocked_tasks),revisit_queue=[k for k,t in self.inspection_tasks.items() if t.get('revisit_queued')])
        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':
            d['branch_commitment']=dict(active_region=self.physical_region,destination=getattr(self,'destination',0),entry_portal=getattr(self,'branch_entry_portal',None),recent_transitions=list(self.transitions)[-8:],unfinished_regions=[rid(k) for k,r in self.memory.items() if r.get('status')!='COMPLETED'])
        if self.topology.tracker is not None:
            d['stable_tracking']=dict(self.topology.tracker.stats,lineage=list(self.topology.tracker.lineage),aliases=dict(self.topology.alias),archived_regions=len(self.region_archive))
        return d
