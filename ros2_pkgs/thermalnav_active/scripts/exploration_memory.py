"""Small spatial decision memory over the existing reachable metric regions.

These are 4m exploration patches, not semantic rooms. Only executed frame
evidence updates progress; predicted candidate unions are read-only estimates.
"""
import math
from collections import defaultdict,deque
from nbv_feedback import continuous_gain


class ObservationBarrier:
    """An explicit committed camera-map epoch, not a fixed sleep."""
    def __init__(self,max_age=2.,timeout=15.):
        self.max_age=max_age;self.timeout=timeout;self.revision=0;self.latest=None
        self.minimum=-math.inf;self.required_revision=1;self.armed_wall=None
        self.timeouts=0;self.reported_timeout=False;self.waiting=True

    def commit(self,pair,scan,published):
        if abs(published-pair)>.031 or abs(scan-pair)>.25:return
        if self.latest and pair<=self.latest['pair']:return
        self.revision+=1;self.latest=dict(pair=pair,scan=scan,published=published,revision=self.revision)

    def arm(self,minimum,wall,require_new):
        self.minimum=minimum;self.required_revision=self.revision+int(require_new)
        self.armed_wall=wall;self.reported_timeout=False;self.waiting=True

    def ready(self,now,scan,wall):
        m=self.latest
        valid=bool(m and m['revision']>=self.required_revision and m['pair']>=self.minimum and 0.<=now-m['pair']<=self.max_age and abs(m['pair']-m['scan'])<=.25 and scan>=m['pair']-.25 and 0.<=now-scan<=1.)
        self.waiting=not valid
        if valid:self.armed_wall=None;self.reported_timeout=False
        else:
            if self.armed_wall is None:self.armed_wall=wall
            if wall-self.armed_wall>self.timeout and not self.reported_timeout:
                self.timeouts+=1;self.reported_timeout=True
        return valid

    def diagnostic(self):
        return dict(revision=self.revision,latest=self.latest,required_revision=self.required_revision,minimum_stamp=self.minimum if math.isfinite(self.minimum) else None,max_age_seconds=self.max_age,timeouts=self.timeouts,state='MAP_UPDATE_TIMEOUT' if self.reported_timeout else 'WAIT_FRESH_MAP' if self.waiting else 'READY')


class RegionMemory:
    def __init__(self,regions,cfg,clock):
        self.regions=regions;self.cfg=cfg;self.clock=clock;self.active=None
        self.entered=0.;self.entry_actions=0;self.groups={};self.reason='waiting'
        self.switches=0;self.transfer_m=0.;self.backtrack_m=0.
        self.last_pose=None;self.transferring=False;self.returning=False
        self.last_selection={};self.move_ratios=deque(maxlen=12)

    @staticmethod
    def region_id(xy):return tuple(int(math.floor((float(v)+2.)/4.)) for v in xy[:2])

    def record(self,key):
        base=self.regions.history.setdefault(key,dict(visits=0,state='PARTIAL',kind='provisional_metric_region'))
        return base.setdefault('exploration',dict(executed=0,observations=0,actual_gain_m2=0.,failures=0,timeouts=0,failure_streak=0,low_yield_streak=0,events=[],last_feedback=-1e9,selected=0,candidate_count=0,frontier_ids=[],active=False,reachable_cells=0))

    def prepare(self,grid,reachable,clusters,candidates):
        self.groups=defaultdict(list)
        for base in self.regions.history.values():
            r=base.get('exploration')
            if r:r.update(candidate_count=0,frontier_ids=[],active=False,reachable_cells=0)
        # Reuse the existing stable metric IDs, restricted to this robot's
        # actual A*-reachable component. Frontier fragments belong to patches.
        ys,xs=reachable.nonzero();counts=defaultdict(int)
        for x,y in zip(xs,ys):counts[self.region_id(grid.world((int(x),int(y))))]+=1
        for key,n in counts.items():self.record(key)['reachable_cells']=n
        for i,cluster in enumerate(clusters):
            for key in {self.region_id(grid.world(c)) for c in cluster}:
                if key in counts:self.record(key)['frontier_ids'].append(i)
        for v in candidates:
            key=self.region_id(grid.world(v.cell));v.components['region_id']=list(key)
            self.groups[key].append(v)
        for key,views in self.groups.items():
            r=self.record(key);known=set();unknown=set()
            for v in views:
                a,b=v._visibility;known|=a&v.cells;unknown|=b&v.cells
            unknown-=known
            union=(len(known)+self.cfg['unknown_weight']*len(unknown))*grid.res**2
            r.update(candidate_count=len(views),candidate_union_gain_m2=union,active=key==self.active)
        return self.groups



    def begin(self,v,grid,pose):
        key=self.region_id(grid.world(v.cell));r=self.record(key);now=self.clock()
        changed=key!=self.active
        self.returning=bool(changed and r['selected']>0)
        self.transferring=v.action=='MOVE' and key!=self.region_id(pose)
        if changed:
            self.switches+=int(self.active is not None);self.active=key;self.entered=now;self.entry_actions=0
        r['selected']+=1;self.entry_actions+=1;self.last_pose=tuple(pose[:2])
        for k,base in self.regions.history.items():
            if 'exploration' in base:base['exploration']['active']=k==key

    def motion(self,pose):
        if self.last_pose is not None:
            distance=math.dist(self.last_pose,pose[:2])
            if self.transferring:self.transfer_m+=distance
            if self.transferring and self.returning:self.backtrack_m+=distance
        self.last_pose=tuple(pose[:2])

    def feedback(self,result):
        if self.active is None:return
        r=self.record(self.active);success=result['success'];gain=result['actual_gain_m2'];now=self.clock()
        r['executed']+=1;r['observations']+=int(success);r['actual_gain_m2']+=gain
        r['failures']+=int(not success);r['timeouts']+=int(result['timing'].get('timed_out',False))
        pose_failure=not success and result.get('kind') not in ('sensor_timeout','invalidated')
        if success:r['failure_streak']=0
        elif pose_failure:r['failure_streak']+=1
        low=bool(success and result['timing'].get('valid_new_frame') and (result['low_yield'] or gain<self.cfg['min_actual_gain_m2']))
        r['low_yield_streak']=r['low_yield_streak']+1 if low else 0
        event=dict(time=now,action=result['action'],success=success,predicted_gain_m2=result['predicted_gain_m2'],actual_gain_m2=gain,elapsed_s=result['elapsed'],cause=result['timing']['cause'],valid_new_frame=result['timing']['valid_new_frame'],low_yield=low)
        r['events']=(r['events']+[event])[-8:];r['last_feedback']=now
        recent=r['events'][-3:];r['marginal_gain_m2_per_second']=sum(e['actual_gain_m2'] for e in recent)/max(.01,sum(e['elapsed_s'] for e in recent))
        if success and result['timing'].get('valid_new_frame') and not result['timing'].get('timed_out') and result['action']=='MOVE' and result.get('predicted_time_s',0)>0:
            # Remove the previous learned scale before measuring the next one.
            ratio=result['elapsed']/result['predicted_time_s']*result.get('move_time_factor',1.)
            self.move_ratios.append(max(1.,min(6.,ratio)))
        result.update(region_id=list(self.active),region_marginal_gain_m2_per_second=r['marginal_gain_m2_per_second'],region_selection_reason=self.reason,region_switches=self.switches,cross_region_transfer_m=self.transfer_m,cross_region_backtrack_m=self.backtrack_m)
        self.transferring=False;self.returning=False;self.last_pose=None

    def move_factor(self):
        value=1.
        for ratio in self.move_ratios:value=.75*value+.25*ratio
        return value

    def diagnostic(self):
        return dict(active_region=None if self.active is None else list(self.active),switches=self.switches,cross_region_transfer_m=self.transfer_m,cross_region_backtrack_m=self.backtrack_m,reason=self.reason,selection=self.last_selection,move_time_factor=self.move_factor(),coverage_basis='calibrated_stereo_height_bands; not thermal search coverage')
