"""Measured-free-space topology and room-level decision memory (no ROS/GT).

Rooms are conservative geometric hypotheses, not semantic labels. Camera ground
support, stereo-height coverage proxy and verified person-search evidence remain
separate. All proposed goals still pass NBV's original score/A*/footprint gates.
"""
import math
import time
from collections import defaultdict, deque
import cv2
import numpy as np


class RoomMap:
    def __init__(self, cfg=None):
        self.cfg=cfg or {}; self.labels=None; self.previous_occ=None
        self.next_id=1; self.rooms={}; self.portals=[]; self.alias={}; self.revision=0
        self.portal_evidence={}
        self.segmenter=None;self.proposal_kinds={};self.tracker=None;self.notified_portals=set()
        if self.cfg.get('region_segmentation_backend')=='rose2':
            from rose2_backend import ROSE2Bridge
            self.segmenter=ROSE2Bridge(self.cfg)
            if self.cfg.get('stable_region_tracking_enabled',False):
                from stable_regions import StableRegions
                self.tracker=StableRegions(self.cfg)

    def _confirm_portals(self,grid):
        current={}
        for p in self.portals:
            key=(tuple(sorted(p['rooms'])),tuple(p['cell']))
            old=self.portal_evidence.get(key,dict(frames=0,stamp=None))
            count=old['frames']+int(old['stamp']!=grid.frames)
            current[key]=dict(frames=count,stamp=grid.frames)
            p['stable_observations']=count
            p['tentative']=count<self.cfg.get('region_portal_observations',3)
        self.portal_evidence=current

    def canonical(self, key):
        seen=set()
        while key in self.alias and key not in seen:
            seen.add(key);key=self.alias[key]
        return key

    def at(self, cell):
        x,y=cell
        return int(self.labels[y,x]) if self.labels is not None and 0<=y<self.labels.shape[0] and 0<=x<self.labels.shape[1] else 0

    def _wall_gap(self, occ, cell, res):
        """Both sides must end on measured occupied, not an unknown frontier."""
        x,y=cell; limit=math.ceil(self.cfg.get('room_max_passage_width_m',1.8)/res)
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            lengths=[]
            for sign in (-1,1):
                hit=None
                for k in range(1,limit+1):
                    xx=x+sign*dx*k; yy=y+sign*dy*k
                    if not (0<=xx<occ.shape[1] and 0<=yy<occ.shape[0]):break
                    value=int(occ[yy,xx])
                    if value<0:break
                    if value==100:
                        # Ignore isolated occupied speckles as door jambs.
                        patch=occ[max(0,yy-1):yy+2,max(0,xx-1):xx+2]
                        if np.count_nonzero(patch==100)>=3:hit=k*math.hypot(dx,dy)*res
                        break
                lengths.append(hit)
            if all(v is not None for v in lengths) and sum(lengths)<=self.cfg.get('room_max_passage_width_m',1.8):return sum(lengths)
        return None

    def _baseline_proposals(self,grid,occ):
        free=occ==0; clearance=cv2.distanceTransform(free.astype(np.uint8),cv2.DIST_L2,5)*grid.res
        cores=(clearance>=self.cfg.get('room_core_clearance_m',.9)).astype(np.uint8)
        n,cc,stats,_=cv2.connectedComponentsWithStats(cores,connectivity=4)
        labels=np.zeros(occ.shape,np.int32); queue=deque(); next_label=0
        for k in range(1,n):
            if stats[k,cv2.CC_STAT_AREA]*grid.res**2<self.cfg.get('room_min_core_area_m2',1.):continue
            next_label+=1; ys,xs=np.where(cc==k);labels[ys,xs]=next_label;queue.extend(zip(ys.tolist(),xs.tolist()))
        h,w=occ.shape
        def flood():
            while queue:
                y,x=queue.popleft();value=labels[y,x]
                for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                    if 0<=yy<h and 0<=xx<w and free[yy,xx] and labels[yy,xx]==0:
                        labels[yy,xx]=value;queue.append((yy,xx))
        flood()
        # Free components without a wide core are provisional geometry regions.
        n,cc=cv2.connectedComponents((free&(labels==0)).astype(np.uint8),connectivity=4)
        for k in range(1,n):
            if np.count_nonzero(cc==k)*grid.res**2<self.cfg.get('room_min_provisional_area_m2',.5):continue
            next_label+=1;labels[cc==k]=next_label
        edges=defaultdict(list)
        for axis in (0,1):
            a=labels[:-1,:] if axis==0 else labels[:,:-1]
            b=labels[1:,:] if axis==0 else labels[:,1:]
            yy,xx=np.where((a>0)&(b>0)&(a!=b))
            for y,x in zip(yy.tolist(),xx.tolist()):
                other=(x,y+1) if axis==0 else (x+1,y)
                edges[tuple(sorted((int(a[y,x]),int(b[y,x]))))].append(((x,y),other))
        parent={k:k for k in range(1,next_label+1)}
        def root(k):
            while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
            return k
        narrow=[]
        for (a,b),cells in edges.items():
            values=[clearance[y,x] for (x,y),_ in cells]
            gap=None; center=None
            if np.percentile(values,90)<=self.cfg.get('room_core_clearance_m',.9)+grid.res:
                for c,_ in sorted(cells,key=lambda e:clearance[e[0][1],e[0][0]])[::max(1,len(cells)//12)]:
                    width=self._wall_gap(occ,c,grid.res)
                    if width is not None:gap=width;center=c;break
            if gap is None:parent[root(b)]=root(a)
            else:narrow.append((a,b,cells,center,gap))
        for k in range(1,next_label+1):labels[labels==k]=-root(k)
        labels=-labels
        # Optional geodesic distance patches for a long corridor/open hall.
        # These are logical boundaries, never claimed to be physical doorways.
        logical=[];span=self.cfg.get('region_logical_radius_m',0.)
        if span>0:
            limit=max(1,math.ceil(span/grid.res));fresh=np.zeros_like(labels);number=0
            for old in sorted(set(np.unique(labels))-{0}):
                yy,xx=np.where(labels==old)
                center=int(np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2))
                number+=1;seeds=[(int(yy[center]),int(xx[center]),number)]
                # Farthest-point seeding followed by geodesic Voronoi avoids
                # the one-cell tails produced by sequential radius-limited floods.
                while True:
                    distance=np.full(labels.shape,-1,np.int32);todo=deque()
                    fresh[yy,xx]=0
                    for sy,sx,value in seeds:
                        distance[sy,sx]=0;fresh[sy,sx]=value;todo.append((sy,sx))
                    while todo:
                        y,x=todo.popleft();d=distance[y,x]
                        for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                            if 0<=ny<h and 0<=nx<w and labels[ny,nx]==old and distance[ny,nx]<0:
                                fresh[ny,nx]=fresh[y,x];distance[ny,nx]=d+1;todo.append((ny,nx))
                    far=int(np.argmax(distance[yy,xx]))
                    if distance[yy[far],xx[far]]<=limit or len(seeds)>=128:break
                    number+=1;seeds.append((int(yy[far]),int(xx[far]),number))
                minimum=self.cfg.get('region_logical_min_area_m2',1.)/grid.res**2
                for _,_,value in seeds:
                    mask=fresh==value
                    if mask.sum()>=minimum:continue
                    border=(cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0)&~mask&(labels==old)
                    ids,counts=np.unique(fresh[border],return_counts=True)
                    valid=ids>0
                    if valid.any():fresh[mask]=ids[valid][int(np.argmax(counts[valid]))]
            logical_pairs=defaultdict(list)
            for axis in (0,1):
                a=fresh[:-1,:] if axis==0 else fresh[:,:-1];b=fresh[1:,:] if axis==0 else fresh[:,1:]
                yy,xx=np.where((a>0)&(b>0)&(a!=b))
                for y,x in zip(yy.tolist(),xx.tolist()):
                    other=(x,y+1) if axis==0 else (x+1,y)
                    logical_pairs[tuple(sorted((int(a[y,x]),int(b[y,x]))))].append(((x,y),other))
            # Physical necks survive as physical edges; logical seams carry no width claim.
            physical={}
            for a,b,cells,center,width in narrow:
                for c,d in cells:
                    aa,bb=int(fresh[c[1],c[0]]),int(fresh[d[1],d[0]])
                    if aa and bb and aa!=bb:
                        pair=tuple(sorted((aa,bb)))
                        if pair not in physical:physical[pair]=[[],c,width]
                        physical[pair][0].append((c,d))
                        logical_pairs.pop(tuple(sorted((aa,bb))),None)
            narrow=[(a,b,cells,center,width) for (a,b),(cells,center,width) in physical.items()]
            logical=[(a,b,cells,cells[len(cells)//2][0],None) for (a,b),cells in logical_pairs.items()]
            labels=fresh;parent={k:k for k in range(1,number+1)}
        return labels,narrow,logical,root

    def _external_proposals(self,grid,occ,labels):
        edges=defaultdict(list);clearance=cv2.distanceTransform((occ==0).astype(np.uint8),cv2.DIST_L2,5)*grid.res
        for axis in (0,1):
            a=labels[:-1,:] if axis==0 else labels[:,:-1];b=labels[1:,:] if axis==0 else labels[:,1:]
            yy,xx=np.where((a>0)&(b>0)&(a!=b))
            for y,x in zip(yy.tolist(),xx.tolist()):
                other=(x,y+1) if axis==0 else (x+1,y)
                edges[tuple(sorted((int(a[y,x]),int(b[y,x]))))].append(((x,y),other))
        narrow=[];logical=[]
        for (a,b),cells in edges.items():
            width=None;center=cells[len(cells)//2][0]
            for c,_ in sorted(cells,key=lambda e:clearance[e[0][1],e[0][0]])[::max(1,len(cells)//12)]:
                width=self._wall_gap(occ,c,grid.res)
                if width is not None:center=c;break
            (narrow if width is not None else logical).append((a,b,cells,center,width))
        return labels,narrow,logical,lambda k:k

    def update(self, grid):
        occ=grid.occupancy()
        if self.segmenter is not None:
            labels,self.proposal_kinds,backend_changed=self.segmenter.update(grid,occ)
        else:backend_changed=False
        if self.tracker is not None:
            from stable_regions import update_stable_map
            return update_stable_map(self,grid,labels,self.proposal_kinds,backend_changed)
        if self.previous_occ is not None and np.array_equal(occ,self.previous_occ) and not backend_changed:
            self._confirm_portals(grid);return False
        if self.segmenter is None:labels,narrow,logical,root=self._baseline_proposals(grid,occ)
        else:labels,narrow,logical,root=self._external_proposals(grid,occ,labels)
        # One-to-one overlap assignment: splits keep the dominant parent's ID;
        # mergers retire aliases. Persistent cell-anchored memory is not copied.
        pairs=[]
        if self.labels is not None:
            mask=(labels>0)&(self.labels>0)
            if mask.any():
                unique,counts=np.unique(np.c_[labels[mask],self.labels[mask]],axis=0,return_counts=True)
                pairs=sorted([(int(n),int(o),int(c)) for (n,o),c in zip(unique,counts)],key=lambda q:q[2],reverse=True)
        assigned={};used=set()
        for new,old,count in pairs:
            if new not in assigned and old not in used and count>=3:
                assigned[new]=old;used.add(old)
        for k in np.unique(labels):
            if k and k not in assigned:assigned[int(k)]=self.next_id;self.next_id+=1
        stable=np.zeros_like(labels)
        for k,key in assigned.items():stable[labels==k]=key
        old_present=set(np.unique(self.labels))-{0} if self.labels is not None else set()
        for old in old_present-used:
            matches=[q for q in pairs if q[1]==old]
            if matches:self.alias[int(old)]=assigned[matches[0][0]]
        self.labels=stable;self.rooms={}
        for key in sorted(set(assigned.values())):
            yy,xx=np.where(stable==key)
            self.rooms[key]=dict(room_id=f'T{key:04d}',kind=self.proposal_kinds.get(next((k for k,v in assigned.items() if v==key),0),'geometric_region'),area_m2=float(len(xx)*grid.res**2),bounds_cells=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],centroid_cell=[float(xx.mean()),float(yy.mean())],neighbors=[])
        safe=grid.safe(self.cfg.get('room_footprint_radius_m',.38));self.portals=[]
        for a,b,cells,center,width in narrow+logical:
            aa,bb=assigned[root(a)],assigned[root(b)]
            if aa==bb:continue
            # A proposed passage is not permission to traverse. Check the real
            # safety mask at the seam; A* remains mandatory for every action.
            traversable=any(safe[c[1],c[0]] and safe[d[1],d[0]] for c,d in cells)
            portal=dict(rooms=[aa,bb],cell=list(center),width_m=width,traversable=bool(traversable),kind='measured_geometric_neck' if width is not None else 'logical_distance_boundary',
                        required_radius_m=self.cfg.get('room_footprint_radius_m',.38))
            self.portals.append(portal)
            if traversable:
                self.rooms[aa]['neighbors'].append(bb);self.rooms[bb]['neighbors'].append(aa)
        self.previous_occ=occ.copy();self.revision+=1
        self._confirm_portals(grid)
        return True


class RoomManager:
    def __init__(self,cfg,clock=time.monotonic):
        self.cfg=cfg;self.clock=clock;self.topology=RoomMap(cfg);self.active=0;self.active_anchor=None
        self.groups={};self.memory={};self.reason='waiting for measured geometry'
        self.covered_before=None;self.gain_cells=None;self.action_cells=None;self.events=deque(maxlen=512)
        self.selected_rooms=[];self.switches=0;self.current=None;self.last_pose=None
        self.trajectory_distance=0.;self.visit=None;self.visits=deque(maxlen=256)
        self.pending_distance=0.;self.ground_seen=None

    def update(self,grid,reachable=None,clusters=()):
        self.topology.update(grid)
        anchored=self.topology.at(self.active_anchor) if self.active_anchor is not None else 0
        self.active=anchored or self.topology.canonical(self.active)
        if self.gain_cells is None:
            self.gain_cells=np.zeros(grid.covered.shape,np.float64)
            self.action_cells=np.zeros((*grid.covered.shape,4),np.int32)
        if self.covered_before is not None:self.gain_cells+=(grid.covered&~self.covered_before)*grid.res**2
        self.covered_before=grid.covered.copy()
        self.memory={k:v for k,v in self.memory.items() if k in self.topology.rooms}
        for key,base in self.topology.rooms.items():
            mask=self.topology.labels==key;record=self.memory.setdefault(key,{})
            count=self.action_cells[mask].sum(axis=0)
            record.update(base,state='ACTIVE' if key==self.active else 'EXHAUSTED',geometry_known_m2=base['area_m2'],stereo_proxy_observed_m2=float(np.sum(grid.covered&mask)*grid.res**2),ground_observed_m2=None if self.ground_seen is None else float(np.sum(self.ground_seen&mask)*grid.res**2),verified_search_evidence=False,search_progress='UNKNOWN',actual_new_m2=float(self.gain_cells[mask].sum()),MOVE=int(count[0]),LOOK=int(count[1]),failures=int(count[2]),valid_observations=int(count[3]),candidate_count=0,frontier_ids=[],reachable_cells=record.get('reachable_cells') if reachable is None else int(np.sum(reachable&mask)))
        for i,cluster in enumerate(clusters):
            for key in {self.topology.at(tuple(c)) for c in cluster}:
                if key in self.topology.rooms:self.memory[key]['frontier_ids'].append(i)

    def extra_positions(self,grid,pose,reachable,goal_safe,positions):
        """Diversify within the active room; every sample uses original evaluate."""
        existing=[c for c,_ in positions];global_extra=[]
        # Do not let the old metric-patch budget starve a distant room. One
        # representative per reachable geometric room precedes local sampling.
        for key in self.topology.rooms:
            if any(self.topology.at(c)==key for c in existing):continue
            yy,xx=np.where(reachable&goal_safe&(self.topology.labels==key))
            if len(xx):
                distances=(xx-grid.cell(pose)[0])**2+(yy-grid.cell(pose)[1])**2
                i=int(np.argmin(distances));global_extra.append(((int(xx[i]),int(yy[i])),None))
            if len(global_extra)>=self.cfg.get('room_global_extra_positions',6):break
        positions=positions+global_extra
        if not self.active:return positions
        ys,xs=np.where(reachable&goal_safe&(self.topology.labels==self.active))
        start=grid.cell(pose);selected=[]
        # Prefer proximity to measured unobserved support; it is not fake gain.
        unseen=(~grid.covered).astype(np.uint8)
        density=cv2.boxFilter(unseen,cv2.CV_32F,(15,15))
        cells=[(int(x),int(y)) for x,y in zip(xs,ys) if x%4==0 and y%4==0 and math.dist((x,y),start)*grid.res>=.8]
        cells.sort(key=lambda c:float(density[c[1],c[0]])/(1.+math.dist(c,start)*grid.res),reverse=True)
        existing=[c for c,_ in positions]
        for c in cells:
            if all(math.dist(c,d)*grid.res>=self.cfg['position_separation'] for d in existing+selected):selected.append(c)
            if len(selected)>=self.cfg.get('room_extra_positions',4):break
        return positions+[(c,None) for c in selected]

    def prepare(self,candidates):
        self.groups=defaultdict(list)
        for v in candidates:
            key=self.topology.at(v.cell)
            if not key:continue
            self.groups[key].append(v);v.components['room_id']=f'T{key:04d}'
        for key in self.topology.rooms:
            r=self.memory[key];r['candidate_count']=len(self.groups.get(key,[]));recent=self._recent(key)
            r['best_expected_gain_m2']=max((v.components.get('expected_gain_m2',0.) for v in self.groups.get(key,[])),default=0.)
            r['recent_gain_m2']=sum(e['gain_m2'] for e in recent)
            r['recent_failures']=sum(not e['success'] for e in recent)
            r['marginal_gain_m2_per_s']=r['recent_gain_m2']/max(.1,sum(e['elapsed_s'] for e in recent))
            if r['candidate_count']:r['state']='ACTIVE' if key==self.active else 'AVAILABLE'
            elif r.get('reachable_cells')==0:r['state']='BLOCKED'
            else:r['state']='EXHAUSTED'

    def _recent(self,key):
        return [e for e in self.events if self.topology.at(tuple(e['cell']))==key and self.clock()-e['time']<self.cfg.get('room_feedback_seconds',120.) and self.topology.rooms.get(key,{}).get('area_m2',0.)<=e.get('known_area_m2',0.)+max(.5,.2*e.get('known_area_m2',0.))]


    def begin(self,v,grid,pose):
        key=self.topology.at(v.cell);old=self.active
        if old and key!=old:self.switches+=1
        self.active=key;self.active_anchor=tuple(v.cell);self.selected_rooms.append(key);self.selected_rooms=self.selected_rooms[-256:]
        self.current=dict(room=key,cell=tuple(v.cell),action=v.action,start=self.clock(),distance=0.,area=self.gain_cells.copy())
        self.last_pose=tuple(pose)

    def motion(self,pose):
        if self.last_pose is not None:
            d=math.dist(pose[:2],self.last_pose[:2]);self.trajectory_distance+=d
            if self.current:self.current['distance']+=d
        self.last_pose=tuple(pose)

    def feedback(self,grid,result):
        self.update(grid)
        if not self.current:return
        c=self.current;key=self.topology.at(c['cell']);x,y=c['cell'];a=self.action_cells[y,x]
        a[0 if c['action']=='MOVE' else 1]+=1;a[2]+=int(not result['success']);a[3]+=int(result.get('timing',{}).get('valid_new_frame',False) and result['success'])
        gain=float((self.gain_cells-c['area'])[self.topology.labels==key].sum())
        event=dict(cell=list(c['cell']),room_id=f'T{key:04d}',time=self.clock(),start=c['start'],action=c['action'],success=result['success'],gain_m2=gain,global_gain_m2=result.get('actual_gain_m2',0.),distance_m=c['distance'],elapsed_s=self.clock()-c['start'],reason=result.get('reason',''),valid_frame=result.get('timing',{}).get('valid_new_frame',False),known_area_m2=self.topology.rooms.get(key,{}).get('area_m2',0.))
        self.events.append(event)
        # Only an executed observation is a search visit. Crossing intermediate
        # rooms along a path is transit and never increments re-entry counters.
        actual_pose=result.get('timing',{}).get('actual_pose')
        arrived=result['success'] or bool(actual_pose and math.dist(actual_pose[:2],grid.world(c['cell']))<=.35 and event['valid_frame'])
        if not arrived:
            result['room_feedback']=event;self.current=None;self.update(grid);return
        if self.visit and self.topology.canonical(self.visit['room'])!=key:
            self.visits.append(self.visit);self.visit=None
        if self.visit is None:self.visit=dict(room=key,start=c['start'],duration_s=0.,gain_m2=0.,distance_m=0.,actions=0)
        self.visit['duration_s']+=event['elapsed_s'];self.visit['gain_m2']+=gain;self.visit['distance_m']+=c['distance'];self.visit['actions']+=1
        result['room_feedback']=event;self.current=None;self.update(grid)

    def diagnostic(self):
        raw=list(self.visits)+([self.visit] if self.visit else []);visits=[];seen=set();repeats=[]
        for old in raw:
            v=dict(old,room=self.topology.canonical(old['room']))
            if visits and visits[-1]['room']==v['room']:
                for name in ('duration_s','gain_m2','distance_m','actions'):visits[-1][name]+=v[name]
            else:visits.append(v)
        for v in visits:
            key=self.topology.canonical(v['room'])
            if key in seen:repeats.append(v)
            seen.add(key)
        return dict(active_room=None if not self.active else f'T{self.active:04d}',reason=self.reason,revision=self.topology.revision,segmentation='provisional_measured_geometry_not_semantic_rooms',rooms=[dict(self.memory[k]) for k in self.topology.rooms],portals=self.topology.portals,room_selection_switches=self.switches,room_switches=max(0,len(visits)-1),search_reentries=len(repeats),zero_gain_search_reentries=sum(v['gain_m2']<self.cfg['min_actual_gain_m2'] for v in repeats),zero_gain_return_travel_m=sum(v['distance_m'] for v in repeats if v['gain_m2']<self.cfg['min_actual_gain_m2']),visits=visits[-32:],recent_events=list(self.events)[-16:],searched_claims=0)
