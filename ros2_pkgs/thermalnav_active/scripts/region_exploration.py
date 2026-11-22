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
from event_vlm import EventScheduler, fingerprint


def rid(key): return f'T{key:04d}' if key else None


class RegionExploration(IntentRegionMemory):
    def __init__(self, cfg, clock):
        super().__init__(cfg, clock)
        self.inspection_tasks={};self.latest_target_ids=set();self.blocked_tasks=[];self.task_stats=Counter();self.targets = {}; self.targets_fresh = False; self.priors = {}; self.target_priors = {}
        self.scheduler = EventScheduler(cfg) if cfg.get('event_vlm_enabled', False) else None
        self.frame = None; self.frames = {}; self.last_switch = -math.inf
        self.completion_epoch = {}; self.streak = {}; self.deferred_at = {}
        self.target_history = {}; self.target_anchors = {}
        self.empty_since = {};self.region_archive={};self.shadow_decisions=[];self.start_cell=None;self.last_portal_presence=None
        from stereo_target import StereoTargetLocalizer
        self.rectifier = StereoTargetLocalizer(cfg); self.camera = None; self.prior_context = None

    def set_camera(self, camera): self.camera = camera

    def presence(self,grid,pose):
        previous=self.last_portal_presence
        super().presence(grid,pose)
        if self.start_cell is None:self.start_cell=grid.cell(pose)
        if self.topology.tracker is not None:
            for portal in self.topology.portals:
                x,y=portal['cell'];portal['observed']=portal.get('observed',False) or bool(grid.covered[y,x])
                if previous and previous[1]!=self.physical_region and self.physical_region and previous[1] and portal.get('wall_supported') and not portal.get('tentative',True):
                    old_cell,old_region=previous
                    if {self.topology.canonical(old_region),self.topology.canonical(self.physical_region)}==set(portal['rooms']) and math.dist(old_cell,grid.cell(pose))*grid.res>.1 and math.dist(portal['cell'],grid.cell(pose))*grid.res<1.:
                        portal['passed_count']+=1
                        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':self.branch_entry_portal=portal.get('portal_id')
            self.last_portal_presence=(grid.cell(pose),self.physical_region)


    def observe_frame(self, image, stamp, pose, cells):
        # Only the actual committed, calibrated left thermal observation enters.
        small = cv2.resize(image, (16, 9)) // 32
        signature = fingerprint([small.tolist(), [round(float(v)/s) for v, s in zip(pose[:3], (.8, .8, .4))]])
        self.frame = dict(image=image.copy(), stamp=float(stamp), signature=signature,
                          pose=list(map(float, pose)), cells=set(cells))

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
        frame = self.frame
        if frame and 0 <= self.clock()-frame['stamp'] <= self.cfg.get('event_frame_max_age_s', 3.):
            # Associated visible support is contextual evidence, not proof of a doorway.
            keys = {self.topology.at(c) for c in frame['cells']}
            for key in keys & self.memory.keys(): self.frames[key] = frame
        self.frames = {k: f for k, f in self.frames.items() if k in self.memory and
                       0 <= self.clock()-f['stamp'] <= self.cfg.get('event_memory_max_age_s', 30.)}
        approach_px = math.ceil(self.cfg.get('approach_distance', 1.8)/grid.res)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*approach_px+1, 2*approach_px+1))
        reachable_frontiers = set()
        for i, cluster in enumerate(clusters):
            mask = np.zeros(grid.covered.shape, np.uint8)
            mask[cluster[:, 1], cluster[:, 0]] = 1
            if np.any(reachable & (cv2.dilate(mask, kernel) > 0)): reachable_frontiers.add(i)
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
                     pending_targets=pending, vlm_prior=self.priors.get(key, (0., 0.))[0],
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
        for data in (self.streak, self.completion_epoch, self.deferred_at, self.priors):
            for key in list(data):
                if key not in present: data.pop(key)

    def prepare(self, candidates):
        super().prepare(candidates)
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
        # A continuously exhausted candidate search is evidence of deferral,
        # not completion. Bounded frontier batches get time to finish first.
        for key, r in self.memory.items():
            if self.groups.get(key): self.empty_since.pop(key, None)
            elif r.get('status') != 'COMPLETED':
                self.empty_since.setdefault(key, self.clock())
                if self.clock()-self.empty_since[key] >= self.cfg.get('region_candidate_stall_s', 15.):
                    r.update(status='DEFERRED', deferred_reason='no_safe_productive_nbv')
                    self.deferred_at.setdefault(key, self.clock())

    def context(self, candidates):
        context=dict(region_id=rid(self.physical_region), map_version=self.topology.revision,
                    known_cells=int(np.count_nonzero(self.grid.occupancy()>=0)),
                    target_states={k: self.target_state(t) for k, t in self.targets.items()} if self.targets_fresh else {},
                    candidate_ids=sorted(rid(k) for k in candidates if k != self.physical_region and k in self.frames))
        if self.cfg.get('vlm_multimodal_enabled',False):
            from vlm_context import verified_portals,portal_token
            choices=verified_portals(self);ids=[c['portal_id'] for c in choices]
            context.update(candidate_portal_ids=ids,portal_tokens=sorted([portal_token(p) for p in self.topology.portals if p.get('portal_id') in ids],key=lambda t:t[0]),region_version=self.memory.get(self.physical_region,{}).get('region_version',1))
        return context

    def poll_results(self, candidates):
        if not self.scheduler: return
        context = self.context(candidates)
        if self.prior_context and (self.prior_context['region_id']!=context['region_id'] or
                abs(self.prior_context['map_version']-context['map_version'])>self.cfg.get('event_vlm_map_revision_tolerance',3)):
            self.priors.clear();self.target_priors.clear();self.prior_context=None
        accepted = self.scheduler.poll(context)
        if accepted:
            request, result = accepted; now = self.clock()
            if self.cfg.get('vlm_multimodal_enabled',False) and self.cfg.get('vlm_region_shadow_mode',True):
                self.scheduler.stats['shadow_accepted']+=1
                self.shadow_decisions.append(dict(event=request['event'],region_id=request['region_id'],region_version=request.get('region_version'),candidate_portal_ids=request.get('candidate_portal_ids',[]),result=copy.deepcopy(result),stamp=now,applied=False,context_digest=request.get('context_digest')))
                self.shadow_decisions=self.shadow_decisions[-64:]
                return context
            if result.get('need_additional_observation',False):
                self.scheduler.stats['uncertain']+=1;return context
            self.prior_context = context
            if result['event'] == 'REGION_SWITCH':
                keys = result['ranked_regions']; n = max(1, len(keys)-1)
                for i, key in enumerate(keys): self.priors[int(key[1:])] = (1.-i/n, now)
            elif result['event']=='MULTI_PORTAL_DECISION':
                ids=result['ranked_portal_ids'];n=max(1,len(ids)-1)
                for i,pid in enumerate(ids):
                    portal=next((p for p in self.topology.portals if p.get('portal_id')==pid),None)
                    if portal:
                        neighbor=next(k for k in portal['rooms'] if k!=self.physical_region);self.priors[neighbor]=(1.-i/n,now)
            elif result['event'] == 'TARGET_AMBIGUITY':
                # DISMISS is a bounded down-weight; CONFIRM never confirms identity.
                factor = {'INSPECT': 1.25, 'DISMISS': .75, 'CONFIRM': 1.15}[result['recommendation']]
                self.target_priors[result['target_id']] = (factor, now, request['target_state'])
            else:
                self.stall_advice = (result.get('recommendation',result.get('action_id')), now, self.physical_region)
        return context

    def service_events(self, candidates, planning=True):
        if not self.scheduler: return
        if self.scheduler.pending:
            self.poll_results(candidates);return
        if 0<=self.cfg.get('max_requests_per_run',2)<=self.scheduler.stats['requests']:return
        if self.scheduler.clock()-self.scheduler.last_call<self.cfg.get('event_vlm_cooldown_s',30.):return
        context=self.poll_results(candidates)
        frame = self.frame
        if not self.physical_region or not frame or not 0 <= self.clock()-frame['stamp'] <= self.cfg.get('event_frame_max_age_s', 3.): return
        requests = []
        for key, t in self.targets.items():
            attempted = t.get('inspection_count', 0) > 0
            ambiguous = t.get('state') == 'uncertain' or .35 <= t.get('confidence', 0.) <= .8
            new = key not in self.target_history
            if not self.targets_fresh or not t.get('needs_inspection', True) or not (new or ambiguous or attempted): continue
            evidence = t.get('last_evidence', {}); box = evidence.get('bbox')
            if not box or len(box) != 4 or abs(t.get('last_seen', -1e9)-frame['stamp']) > .15: continue
            x, y, w, h = map(int, box); image = frame['image']
            x0, y0 = max(0, x), max(0, y); x1, y1 = min(image.shape[1], x+w), min(image.shape[0], y+h)
            if x1 <= x0 or y1 <= y0: continue
            # No numeric temperature is derived from the display ROI.
            temp = {k: v for k, v in evidence.items() if k in ('mean_kelvin', 'peak_kelvin', 'min_kelvin') and
                    type(v) in (int, float) and math.isfinite(v)}
            monocular=bool(self.camera and self.camera.get('modality')=='thermal_monocular_lidar')
            if self.camera and not monocular:
                try:
                    c=self.camera; right=c['right']; rotation=np.array(right['rotation']).T@np.array(c['rotation'])
                    translation=np.array(right['rotation']).T@(np.array(c['offset'])-np.array(right['offset']))
                    rectified,*_=self.rectifier.rectify(image,image,np.array(c['K']),np.array(c.get('distortion',[])),
                        np.array(right['K']),np.array(right.get('distortion',[])),rotation,translation)
                    image=np.clip(rectified[0],0,255).astype(np.uint8)
                except (ValueError,KeyError,cv2.error): continue
            requests.append(dict(event='TARGET_AMBIGUITY', target_id=key, target_state=self.target_state(t),
                evidence=fingerprint([(cv2.resize(image[y0:y1,x0:x1],(12,16))//32).tolist(),[round(v/s) for v,s in zip(frame['pose'][:3],(.8,.8,.4))]]),
                target=dict(position=t.get('position'), covariance=t.get('covariance'), confidence=t.get('confidence'),
                            history=t.get('views', [])[-4:], temperature_evidence=temp,
                            spatial_source=('calibrated_monocular_thermal_lidar_projection' if monocular else 'calibrated_thermal_stereo_not_lidar_target_localization')),
                images=[(('synchronized monocular thermal ROI; relative brightness only' if monocular else 'synchronized left thermal ROI; relative brightness only'), image[y0:y1, x0:x1])],
                response_schema=dict(event='TARGET_AMBIGUITY', target_id=key, recommendation='INSPECT|DISMISS|CONFIRM', confidence='0..1', reason='text')))
        local = self.memory.get(self.physical_region, {})
        if planning and local.get('status') == 'DEFERRED':
            requests.append(dict(event='EXPLORATION_STALLED', history=list(self.events)[-6:],
                failure_reason=local.get('deferred_reason'), coverage=local.get('thermal_coverage'),
                images=[('current thermal', frame['image'])], response_schema=dict(event='EXPLORATION_STALLED', recommendation='SWITCH_REGION|CONTINUE_CURRENT_REGION|INSPECT', reason='text')))
        destinations = [k for k in candidates if k != self.physical_region and k in self.frames]
        switching = local.get('status') in ('COMPLETED', 'DEFERRED') or self.physical_region not in candidates
        if planning and switching and len(destinations) >= 2:
            requests.append(dict(event='REGION_SWITCH', candidate_ids=sorted(rid(k) for k in destinations),
                region_summary=[{k: self.memory[key].get(k) for k in ('region_id', 'status', 'thermal_coverage', 'pending_targets')} for key in destinations],
                images=[(rid(k)+' contextual visible access support, not whole-region visibility', self.frames[k]['image']) for k in destinations],
                evidence=[(rid(k), self.frames[k]['signature']) for k in destinations],
                response_schema=dict(event='REGION_SWITCH', ranked_regions=sorted(rid(k) for k in destinations), reason='text')))
        if self.cfg.get('vlm_multimodal_enabled',False):
            from vlm_context import verified_portals,build_context
            choices=verified_portals(self);ids=[p['portal_id'] for p in choices]
            regional=[];local=self.memory.get(self.physical_region,{})
            actions=(['CONTINUE_CURRENT_REGION'] if self.groups.get(self.physical_region) else [])+['EXPLORE_PORTAL:'+k for k in ids]+['DEFER_CURRENT_REGION']
            if len(choices)>=2:
                utility=[p['utility'] for p in choices]
                tied=max(utility)-min(utility)<=self.cfg.get('vlm_portal_tie_relative_margin',.2)*max(.01,max(abs(v) for v in utility))
                if tied:regional.append(dict(event='MULTI_PORTAL_DECISION',evidence=[ids,[(p['neighbor_region'],p['region_status'],p['visited_count']) for p in choices]],response_schema=dict(event='MULTI_PORTAL_DECISION',preferred_portal_id='one candidate_portal_id or null if more observation needed',ranked_portal_ids=ids,reason='at most 400 characters',need_additional_observation='boolean')))
            if local.get('status')=='DEFERRED':regional.append(dict(event='REGION_STALLED',evidence=[local.get('deferred_reason'),ids,len(self.events)],failure_reason=local.get('deferred_reason'),response_schema=dict(event='REGION_STALLED',action_id='one candidate_action_id',reason='at most 400 characters',need_additional_observation='boolean')))
            uncertain=local.get('kind','').startswith('provisional') or (self.topology.tracker is not None and self.topology.tracker.pending is not None)
            if uncertain and self.groups.get(self.physical_region):regional.append(dict(event='NEW_REGION_UNCERTAIN',evidence=[self.physical_region,ids],response_schema=dict(event='NEW_REGION_UNCERTAIN',action_id='one candidate_action_id',reason='at most 400 characters',need_additional_observation='boolean')))
            requests=regional+[r for r in requests if r['event']=='TARGET_AMBIGUITY']
            if requests:
                try:multimodal=build_context(self,requests[0]['event'],choices)
                except ValueError as error:
                    self.scheduler.context_error=str(error);self.scheduler.stats['context_rejected']+=1;return
                self.scheduler.context_error=None
                for r in requests:
                    r.update(copy.deepcopy(multimodal));r['candidate_action_ids']=actions;r['stable_region_id']=context['region_id']
                    r['region_graph']['target_evidence']=[{k:t.get(k) for k in ('target_id','position','covariance','confidence','inspection_count','views')} for t in self.targets.values()]
        for request in requests:
            request.update(session_id='region_events', region_id=context['region_id'], map_version=context['map_version'],
                           image_stamp=frame['stamp'],known_cells=context['known_cells'])
            # Do not hash timestamps, frame IDs, noisy continuous confidence or image bytes.
            evidence = request.get('evidence', frame['signature'])
            request['event_id'] = fingerprint([request['event'], request['region_id'], request.get('target_id'),
                                               request.get('target_state'), request.get('candidate_ids'), evidence])
            if self.scheduler.submit(request):
                if request.get('target_id'): self.target_history[request['target_id']] = request['target_state']
                break

    def inspection_factor(self, target):
        prior = self.target_priors.get(target['target_id'])
        if prior and self.target_state(target) == prior[2] and 0 <= self.clock()-prior[1] <= self.cfg.get('event_prior_ttl_s', 30.): return prior[0]
        return 1.

    def begin(self,v,grid,pose):
        key=self.topology.at(v.cell)
        if self.memory.get(key,{}).get('status')=='DEFERRED':self.deferred_at[key]=self.clock()
        super().begin(v,grid,pose)

    def choose(self, candidates):
        self.prepare(candidates)
        efficient=self.cfg.get('efficiency_fix_enabled',False)
        choices = {k: max(valid, key=lambda v: v.utility) for k, vs in self.groups.items() if (valid:=[v for v in vs if not efficient or not self.task_blocked(v)])}
        if efficient and not choices:
            self.reason='GLOBAL_STALLED: no safe productive candidate outside failed-task cooldown; retry after task evidence/expiry'
            return None
        if not choices: return candidates[0]
        local = self.physical_region; now = self.clock(); ttl = self.cfg.get('event_prior_ttl_s', 30.)
        available = {k: v for k, v in choices.items() if self.memory[k].get('status') not in ('COMPLETED', 'DEFERRED')}
        if efficient:
            # Candidates already passed NBV safety/gain and per-task cooldown.
            # A region-wide lease must not suppress a different valid task.
            available.update({k:v for k,v in choices.items() if self.memory[k].get('status')!='COMPLETED'})
        # Recheck deferred areas after a bounded lease; no permanent blacklist.
        if not available:
            available = {k: v for k, v in choices.items() if self.memory[k].get('status') != 'COMPLETED' and
                         now-self.deferred_at.get(k, -math.inf) >= self.cfg.get('region_deferred_retry_s', 30.)}
        if not available:
            self.reason = ('GLOBAL_STALLED: all remaining safe candidates belong to completed regions' if efficient else 'all candidate regions completed or temporarily deferred')
            return None
        def utility(k):
            prior, stamp = self.priors.get(k, (0., -math.inf))
            return available[k].utility + (min(.25, max(0., self.cfg.get('event_region_prior_weight', .15)))*prior if 0 <= now-stamp <= ttl else 0.)
        best = max(available, key=utility)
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
            best=branch_choice(available,local,leased)
            self.destination=best if best!=local else 0
            self.reason='thermal V1 branch commitment; release on no productive safe task or important target'
        chosen = available[best]
        if self.scheduler and self.priors.get(best) and 0 <= now-self.priors[best][1] <= ttl:
            self.scheduler.stats['applied_region_decisions'] += 1
        chosen.components['region_intent'] = dict(intent='CONTINUE_CURRENT_REGION' if best == local else 'EXPLORE_NEW_REGION',
            selected_region_id=rid(best), active_region=rid(local), reason=self.reason, source='region_by_region', search_complete=False)
        self.selection = chosen.components['region_intent']
        return chosen

    def diagnostic(self):
        d = super().diagnostic()
        d.update(shadow_mode=self.cfg.get('vlm_region_shadow_mode',True),shadow_decisions=list(self.shadow_decisions)[-12:],multimodal_context_error=getattr(self.scheduler,'context_error',None),region_by_region=True, region_status={rid(k): r.get('status') for k, r in self.memory.items()},
                 completed_regions=sum(r.get('status') == 'COMPLETED' for r in self.memory.values()),
                 pending_targets=sum(t.get('needs_inspection', True) for t in self.targets.values()),
                 stalled_vlm_advice=getattr(self,'stall_advice',None),
                 event_vlm=self.scheduler.diagnostic() if self.scheduler else dict(enabled=False))
        if self.cfg.get('efficiency_fix_enabled',False):
            d.update(inspection_task_states=dict(self.task_stats),pending_targets=self.task_stats.get('ACTIVE_UNRESOLVED',0),historical_target_records=len(self.targets),unlocalized_tasks=self.task_stats.get('UNLOCALIZED',0),revisit_required_tasks=self.task_stats.get('REVISIT_REQUIRED',0),failed_task_cooldowns=len(self.blocked_tasks),revisit_queue=[k for k,t in self.inspection_tasks.items() if t.get('revisit_queued')])
        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':
            d['branch_commitment']=dict(active_region=self.physical_region,destination=getattr(self,'destination',0),entry_portal=getattr(self,'branch_entry_portal',None),recent_transitions=list(self.transitions)[-8:],unfinished_regions=[rid(k) for k,r in self.memory.items() if r.get('status')!='COMPLETED'])
        if self.topology.tracker is not None:
            d['stable_tracking']=dict(self.topology.tracker.stats,lineage=list(self.topology.tracker.lineage),aliases=dict(self.topology.alias),archived_regions=len(self.region_archive))
        return d
