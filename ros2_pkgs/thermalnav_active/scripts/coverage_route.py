"""Event-driven guidance over StableRegions. Never owns motion or observations.

Portal incidence nodes retain entry-dependent safe path costs. There are no
centroid edges, synthetic doors, controller commands or coverage-map writes.
"""
import hashlib
import heapq
import math
import time
from collections import Counter, deque
import numpy as np


def physical(p):
    return (p.get('wall_supported', False) and p.get('kind') == 'measured_geometric_neck'
            and p.get('traversable', False) and not p.get('tentative', True)
            and p.get('active', True) and len(set(p['rooms'])) == 2)


class CoverageRoute:
    def __init__(self, cfg, clock):
        self.cfg, self.clock = cfg, clock
        self.route = []; self.legs = []; self.tasks = {}; self.task_buckets = {}; self.serial = 0
        self.signature = None; self.work = set(); self.local = 0
        self.events = deque(maxlen=128); self.stats = Counter(); self.reason = 'not planned'
        self.planner = None; self.cache = {}; self.geometry = None
        self.return_to = None; self.replan = True; self.costs = {}; self.portals = []

    def bind(self, planner, grid, pose):
        self.planner, self.grid, self.pose = planner, grid, tuple(pose)
        self.safe = grid.safe(planner.rotation_radius)
        token = hashlib.sha256(self.safe.tobytes()+planner.room_manager.topology.labels.tobytes()).digest()
        self.geometry_changed = token != self.geometry
        if token != self.geometry:
            self.cache.clear(); self.geometry = token

    def task(self, manager, v):
        """Spatial reference survives raw IDs, split/merge and yaw wrap."""
        g = manager.grid
        xy = tuple(g.world(v.cell)); now = self.clock()
        bucket=tuple(math.floor(x/.4) for x in xy)
        neighbors=[t for dx in (-1,0,1) for dy in (-1,0,1) for t in self.task_buckets.get((bucket[0]+dx,bucket[1]+dy),[])]
        record = next((t for t in neighbors if math.dist(xy,t['xy']) < .4 and
                       abs(math.atan2(math.sin(v.yaw-t['yaw']),math.cos(v.yaw-t['yaw']))) < .35), None)
        if record is None:
            self.serial += 1
            record = dict(task_id=f'N{self.serial:06d}', xy=xy, cell=tuple(v.cell), yaw=float(v.yaw),
                          state='PENDING', attempted=set(), evidence=None, until=0.)
            self.tasks[record['task_id']] = record
            self.task_buckets.setdefault(bucket,[]).append(record)
        record['region'] = manager.topology.at(v.cell)
        # Actual measured coverage is read here; predicted observation is never committed.
        known, unknown = getattr(v, '_visibility', (set(),set()))
        unseen = {c for c in known if not g.covered[c[1],c[0]]}
        x,y=record['cell'];radius=math.ceil(1./g.res)
        patch=g.occupancy()[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
        target_ids=sorted({term['target_id'] for term in v.components.get('inspection_terms',[])})
        targets=tuple((key,manager.targets.get(key,{}).get('inspection_count',0),manager.targets.get(key,{}).get('needs_inspection',True)) for key in target_ids)
        evidence = (frozenset(unknown),hashlib.sha256(patch.tobytes()).digest(),targets)
        novel = bool(unseen-record['attempted']) or evidence != record['evidence']
        if record['state'] == 'DONE' and novel:
            record['state'] = 'PENDING'; self.stats['new_evidence_reactivations'] += 1
        retry_evidence_changed=record['evidence'] is None or evidence[1:]!=record['evidence'][1:]
        blocked = record['state'] == 'DONE' or (record['state']=='FAILED' and not retry_evidence_changed and now < record['until'])
        v.components['coverage_task_id'] = record['task_id']
        record['unseen'] = unseen; record['current_evidence'] = evidence
        return record, blocked

    def feedback(self, task_id, result):
        task = self.tasks.get(task_id)
        if task is None: return
        valid = result.get('timing',{}).get('valid_new_frame',False)
        measured = result.get('actual_gain_m2',0.) > 0 or result.get('actual_new_target_view_evidence',0) > 0
        # Arrival alone and planned/deferred observation can never complete a task.
        if result.get('success') and valid and measured:
            task['state'] = 'DONE'
        elif result.get('kind') == 'productive_preemption':
            task['state'] = 'PENDING'
        else:
            task['state'] = 'FAILED'; task['until'] = self.clock()+self.cfg.get('region_deferred_retry_s',30.)
        task['attempted'] = set(task.get('unseen',()))
        task['evidence'] = task.get('current_evidence')
        self.stats['task_'+task['state'].lower()] += 1

    def path(self, a, b, region, manager, start_yaw=None, goal_yaw=None):
        """Reuse canonical A*/smooth path and full footprint check within one region.

        Portal cells can straddle labels: permit a footprint-sized endpoint disk,
        never a connection spanning arbitrary unrelated logical partitions.
        """
        if self.planner is None: return None
        a,b=tuple(a),tuple(b); key=(a,b,region,start_yaw,goal_yaw)
        if key in self.cache:return self.cache[key]
        mask=self.safe & (manager.topology.labels == region)
        radius=math.ceil(self.planner.rotation_radius/self.grid.res)+1
        for x,y in (a,b):
            yy,xx=np.ogrid[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
            view=mask[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
            view |= self.safe[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1] & ((xx-x)**2+(yy-y)**2<=radius**2)
        route=self.planner.plan_path(self.grid,a,b,mask)
        result=None
        if route:
            points=[self.grid.world(c) for c in route]
            initial=math.atan2(points[1][1]-points[0][1],points[1][0]-points[0][0]) if len(points)>1 else self.pose[2]
            final=math.atan2(points[-1][1]-points[-2][1],points[-1][0]-points[-2][0]) if len(points)>1 else initial
            yaw=initial if start_yaw is None else start_yaw
            end=final if goal_yaw is None else goal_yaw
            pose=[*points[0],yaw,*self.pose[3:]]
            footprint=getattr(self.grid,'footprint',None)
            if footprint is None or footprint.route_free(self.grid,route,pose,end):
                from thermal_centric import motion_time
                model=motion_time(points,yaw,end,0.,0.,self.cfg,self.planner.speed,self.planner.yaw_rate,0.)
                result=dict(seconds=model['seconds'],length_m=sum(math.dist(x,y) for x,y in zip(points,points[1:])),cells=route)
        if len(self.cache)>512:self.cache.clear()
        self.cache[key]=result
        return result

    def graph(self, manager):
        self.portals=[p for p in manager.topology.portals if physical(p)]
        self.adj={}; self.by_region={}; self.nodes={'robot':self.grid.cell(self.pose)}
        for p in self.portals:
            pid=p['portal_id'];self.nodes[pid]=tuple(p['cell'])
            for r in p['rooms']:self.by_region.setdefault(r,[]).append(pid)
        self.by_region.setdefault(manager.physical_region,[]).append('robot')
        for r,nodes in self.by_region.items():
            for a in nodes:
                for b in nodes:
                    if a==b:continue
                    cost=self.path(self.nodes[a],self.nodes[b],r,manager,self.pose[2] if a=='robot' else None)
                    if cost:self.adj.setdefault(a,[]).append((b,cost['seconds'],r))
        self.costs={p['portal_id']:dict(rooms=list(p['rooms']),passed_count=p.get('passed_count',0),
            last_direction=p.get('last_direction'),safe_legs=[dict(to=b,region=r,seconds=c) for b,c,r in self.adj.get(p['portal_id'],[])]) for p in self.portals}

    def refresh_robot(self, manager):
        for edges in self.adj.values():edges[:]=[e for e in edges if e[0]!='robot']
        self.adj['robot']=[]
        self.nodes['robot']=self.grid.cell(self.pose)
        for p in self.portals:
            if manager.physical_region not in p['rooms']:continue
            cost=self.path(self.nodes['robot'],p['cell'],manager.physical_region,manager,self.pose[2])
            if cost:self.adj['robot'].append((p['portal_id'],cost['seconds'],manager.physical_region))

    def shortest(self, start, current, target):
        # Region is part of state: arriving at an incidence node crosses only
        # its measured physical portal; no centroid or implicit adjacency edge.
        queue=[(0.,start,current,[])];seen={}
        while queue:
            cost,node,region,legs=heapq.heappop(queue)
            if cost>=seen.get((node,region),math.inf):continue
            seen[node,region]=cost
            if region==target:return cost,legs
            # A single-exit branch must be able to return through its entry.
            portal=next((p for p in self.portals if p['portal_id']==node),None)
            if portal and region in portal['rooms']:
                other=next(k for k in portal['rooms'] if k!=region)
                heapq.heappush(queue,(cost+2.,node,other,legs+[(region,other,node)]))
            for nxt,weight,inside in self.adj.get(node,[]):
                if inside!=region:continue
                p=next((p for p in self.portals if p['portal_id']==nxt),None)
                if p is None:continue
                other=next(k for k in p['rooms'] if k!=region)
                heapq.heappush(queue,(cost+weight,nxt,other,legs+[(region,other,nxt)]))
        return math.inf,[]

    def follows(self, manager, candidate, legs):
        # Endpoint ownership alone cannot prove that the executed canonical
        # candidate path crosses the planned physical portals in order.
        from path_navigation import route_cells
        crossed=[];previous=manager.physical_region
        for cell in route_cells(candidate.path):
            region=manager.topology.at(cell)
            if not region or region==previous:continue
            portal=next((p for p in self.portals if set(p['rooms'])=={previous,region} and
                math.dist(cell,p['cell'])*self.grid.res<=max(.8,(p.get('width_m') or 0.)/2+self.grid.res)),None)
            if portal is None:return False
            crossed.append(portal['portal_id']);previous=region
        return crossed==[leg[2] for leg in legs]

    def optimize(self, manager, available, reason):
        started=time.perf_counter();self.graph(manager)
        local=manager.physical_region;remaining=set(available)-{local}
        route=[local];legs=[];node='robot';current=local
        # Bounded greedy branch traversal with one destination lookahead. All
        # pair costs are actual within-region safe routes through portal nodes.
        for _ in range(min(len(remaining),int(self.cfg.get('coverage_route_horizon',6)))):
            options=[]
            for target in sorted(remaining):
                cost,path=self.shortest(node,current,target)
                if not path:continue
                exit_node=path[-1][2]
                onward=min((self.shortest(exit_node,target,k)[0] for k in remaining-{target}),default=0.)
                if not math.isfinite(onward):onward=0.
                priority= min(5.,len(manager.memory.get(target,{}).get('pending_targets',[]))*2.)
                options.append((cost+.25*onward-priority,target,path))
            if not options:break
            _,target,path=min(options)
            for a,b,pid in path:
                route.append(b);legs.append(dict(source=a,destination=b,portal=pid))
            node=path[-1][2];current=target;remaining.discard(target)
        self.route,self.legs=route,legs
        self.reason=reason;self.replan=False
        self.stats['replans']+=1;self.stats['planning_ms_total']+=(time.perf_counter()-started)*1000
        self.events.append(dict(stamp=self.clock(),event='replan',reason=reason,route=list(route),legs=list(legs)))

    def return_schedule(self, manager, available, choices):
        """Defer only when a mandatory leaf return passes a cheaper observation.

        Compare robot->task->entry with entry->task->next-exit detours using
        canonical safe routes and posture. No useful next exit: no deferral.
        """
        local=manager.physical_region
        if len(self.legs)<3 or self.legs[0]['source']!=local:return None
        first,back,onward=self.legs[:3]
        leaf=first['destination'];pid=first['portal']
        if back['destination']!=local or back['portal']!=pid:return None
        if len([p for p in self.portals if leaf in p['rooms']])!=1:return None
        if leaf not in available or onward['portal']==pid:return None
        entry=self.nodes[pid];exit_=self.nodes[onward['portal']]
        direct=self.path(self.grid.cell(self.pose),entry,local,manager,self.pose[2])
        returning=self.path(entry,exit_,local,manager)
        if not direct or not returning:return None
        deferred=[]
        for v in choices:
            if v.components.get('inspection_gain',0.)>=self.cfg.get('coverage_route_urgent_gain',.35):continue
            if v.components.get('important_task',False) or any(t.get('gain',0.)>0 for t in v.components.get('inspection_terms',[])):continue
            now_leg=self.path(v.cell,entry,local,manager,v.yaw)
            back_leg=self.path(entry,v.cell,local,manager,goal_yaw=v.yaw)
            next_leg=self.path(v.cell,exit_,local,manager,v.yaw)
            if not all((now_leg,back_leg,next_leg)):continue
            now_cost=v.components.get('time_seconds',math.inf)+now_leg['seconds']-direct['seconds']
            observation_s=self.planner.look_time.predict(0.)['expected_seconds']
            later_cost=back_leg['seconds']+next_leg['seconds']+observation_s-returning['seconds']
            if now_cost>later_cost+self.cfg.get('coverage_return_saving_s',3.):
                task=self.tasks[v.components['coverage_task_id']]
                task.update(state='RETURN_PENDING',return_portal=pid,branch=leaf,
                            defer_evidence=dict(now_extra_s=now_cost,return_extra_s=later_cost))
                deferred.append(task['task_id'])
        if deferred:
            self.return_to=dict(region=local,branch=leaf,portal=pid,tasks=deferred,entered=False)
            self.events.append(dict(stamp=self.clock(),event='defer_return',**self.return_to))
            return leaf if len(deferred)==len(choices) else None
        return None

    def choose(self, manager, available, groups):
        if self.planner is None:return None
        local=manager.physical_region
        signature=tuple(sorted((p['portal_id'],tuple(sorted(p['rooms']))) for p in manager.topology.portals if physical(p)))
        if not signature:
            self.route=[];self.legs=[];self.costs={};self.signature=None
            if self.return_to:
                for key in self.return_to['tasks']:
                    if self.tasks[key]['state']=='RETURN_PENDING':self.tasks[key]['state']='PENDING'
                self.return_to=None
            self.reason='fallback: no trusted physical portal';return None
        # Migrate references by spatial anchors; split/merge is not a new task.
        for t in self.tasks.values():t['region']=manager.topology.at(t['cell'])
        normalized=[]
        for r in self.route:
            r=manager.topology.canonical(r)
            if not normalized or normalized[-1]!=r:normalized.append(r)
        self.route=normalized
        work=set(available)
        reason=None
        if signature!=self.signature:reason='trusted topology changed'
        elif local!=self.local:reason='actual region transition'
        elif self.work-work:reason='region tasks exhausted or invalid'
        elif work-self.work:reason='new region work'
        elif self.replan:reason='safe route invalidated'
        self.signature,self.local,self.work=signature,local,work
        if reason:self.optimize(manager,available,reason)
        elif self.geometry_changed:self.graph(manager)
        self.refresh_robot(manager)
        transfers={}
        for target in available:
            if target==local:continue
            _,legs=self.shortest('robot',local,target)
            if not legs:continue
            valid=[v for v in groups.get(target,[]) if self.follows(manager,v,legs) and not manager.task_blocked(v)]
            if valid:transfers[target]=max(valid,key=lambda v:v.utility)
        urgent=[k for k,v in available.items() if v.components.get('inspection_gain',0.)>=self.cfg.get('coverage_route_urgent_gain',.35)]
        if urgent:
            target=max(urgent,key=lambda k:available[k].utility)
            if target==local or target in transfers:
                if target!=local:available[target]=transfers[target]
                self.reason='important localized inspection';return target
        if self.return_to:
            r=self.return_to
            valid=any(p['portal_id']==r['portal'] and set(p['rooms'])=={r['region'],r['branch']} for p in self.portals)
            leaf_degree=len([p for p in self.portals if r['branch'] in p['rooms']])
            if not valid or leaf_degree!=1:
                for key in r['tasks']:
                    if self.tasks[key]['state']=='RETURN_PENDING':self.tasks[key]['state']='PENDING'
                self.return_to=None
            elif local==r['region'] and r.get('entered',False):
                pending=[v for v in groups.get(local,[]) if v.components.get('coverage_task_id') in r['tasks']]
                if pending:
                    available[local]=max(pending,key=lambda v:v.utility);self.reason='execute retained return task';return local
                self.return_to=None
            elif local==r['branch']:
                r['entered']=True
            elif local==r['region'] and r['branch'] in transfers:
                immediate=[v for v in groups.get(local,[]) if v.components.get('coverage_task_id') not in r['tasks']]
                if immediate:
                    available[local]=max(immediate,key=lambda v:v.utility)
                    self.reason='finish immediate local tasks before leaf';return local
                self.reason='enter branch with retained return tasks';available[r['branch']]=transfers[r['branch']];return r['branch']
        if local in available:
            feasible=dict(transfers)
            feasible[local]=available[local]
            leaf=self.return_schedule(manager,feasible,groups.get(local,[]))
            if leaf is not None:available[leaf]=transfers[leaf]
            if leaf is None and self.return_to:
                immediate=[v for v in groups.get(local,[]) if v.components.get('coverage_task_id') not in self.return_to['tasks']]
                if immediate:available[local]=max(immediate,key=lambda v:v.utility)
            self.reason='cheaper mandatory return task' if leaf else 'continue safe local branch tasks'
            return leaf if leaf is not None else local
        # Transit lease uses the same manager.destination as legacy commitment.
        destination=manager.topology.canonical(getattr(manager,'destination',0))
        targets=[destination] if destination in available else []
        targets += [r for r in self.route[1:] if r in available and r not in targets]
        targets += [r for r in sorted(available) if r not in targets]
        for target in targets:
            if target not in transfers:continue
            cost,legs=self.shortest('robot',local,target)
            if not legs:continue
            # Revalidate current robot->portal legs on the current safe mask;
            # topology is persistent, safety is never a cached authorization.
            first=legs[0];p=next(p for p in self.portals if p['portal_id']==first[2])
            if not self.path(self.grid.cell(self.pose),p['cell'],local,manager,self.pose[2]):continue
            available[target]=transfers[target]
            self.reason='next safe route region';return target
        self.reason='fallback: no executable trusted connection';return None

    def diagnostic(self):
        return dict(mode='racer_route_v1',route=list(self.route),legs=list(self.legs),reason=self.reason,
                    task_states=dict(Counter(t['state'] for t in self.tasks.values())),
                    tasks=[{k:v for k,v in t.items() if k in ('task_id','cell','region','state','return_portal','defer_evidence')} for t in list(self.tasks.values())[-32:]],
                    return_visit=self.return_to,portals=self.costs,stats=dict(self.stats),events=list(self.events)[-16:])
