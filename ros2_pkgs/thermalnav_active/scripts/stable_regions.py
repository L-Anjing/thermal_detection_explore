"""Spatial association helper for the existing RoomMap; never owns observations.

Overlap/retention matching follows incremental occupancy-grounded region tracking
(e.g. https://github.com/crcz25/OccuSG), without importing its scene-graph stack.
ROSE2 labels remain proposals. Missing masks are temporarily archived, not freed.
"""
from collections import deque,Counter
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

class StableRegions:
    def __init__(self,cfg):
        self.cfg=cfg;self.res=.2;self.labels=None;self.next_id=1;self.masks={};self.records={};self.alias={};self.lineage=deque(maxlen=256);self.pending=None;self.committed_occ=None;self.portals={};self.next_portal=1;self.next_logical=1
        self.stats=dict(commits=0,pending_proposals=0,splits=0,merges=0,reacquired=0,ghosts=0,geometry_expansions=0,rejected_unsupported=0,pending_expired=0,pending_reason_counts={})
    def canonical(self,k):
        seen=set()
        while k in self.alias and k not in seen:seen.add(k);k=self.alias[k]
        return k
    def _new(self):
        k=self.next_id;self.next_id+=1;return k
    def expand(self,occ):
        if self.labels is None:self.labels=np.zeros_like(occ,np.int32)
        if self.cfg.get('nbv_backend','python')=='cpp':
            from cpp_nbv import library
            np.copyto(self.labels,library().expand_regions(self.labels,np.asarray(occ==0,dtype=np.uint8)))
            return self.labels
        self.labels[occ!=0]=0
        # Grow only into measured Free adjacent to an existing stable region.
        # No propagation through occupied/unknown, and no invented navigation Free.
        todo=deque();h,w=occ.shape
        yy,xx=np.where((occ==0)&(self.labels==0))
        for y,x in zip(yy,xx):
            neighbors=[int(self.labels[ny,nx]) for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)) if 0<=ny<h and 0<=nx<w and self.labels[ny,nx]>0]
            if neighbors:self.labels[y,x]=min(neighbors);todo.append((int(y),int(x)))
        while todo:
            y,x=todo.popleft()
            for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=ny<h and 0<=nx<w and occ[ny,nx]==0 and self.labels[ny,nx]==0:
                    self.labels[ny,nx]=self.labels[y,x];todo.append((ny,nx))
        return self.labels
    def conservative_proposal(self,proposal,occ,kinds,stamp,physical_pairs):
        """Reject unsupported topology locally, not the whole measured update."""
        import cv2
        before=self.labels.copy();old_occ=self.committed_occ
        if old_occ is None:return proposal,kinds
        added=(old_occ==0)&(occ==100);removed=(old_occ==100)&(occ==0)
        result=proposal.copy();kinds=dict(kinds);blocked=set();reasons=Counter()
        dilate=lambda m:cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        ids=list(map(int,np.unique(before[before>0])));masks={k:before==k for k in ids}
        areas={k:int(mask.sum()) for k,mask in masks.items()};intersections={}
        for old,mask in masks.items():
            raw,count=np.unique(proposal[mask],return_counts=True)
            intersections[old]={int(k):int(n) for k,n in zip(raw,count) if k>0}
            children={int(k) for k,n in zip(raw,count) if k>0 and n>=max(3,.15*areas[old])}
            confirmed=self.records.get(old,{}).get('kind','').startswith('rose2')
            if len(children)>1 and confirmed and not any(a in children and b in children for a,b in physical_pairs) and np.count_nonzero(added&dilate(mask))<3:
                blocked.add(old);reasons['unsupported_open_space_split']+=1
        for raw in np.unique(proposal[proposal>0]):
            parents={k for k in masks if intersections[k].get(int(raw),0)>=max(3,.15*areas[k])}
            if len(parents)<2:continue
            protected=any(p.get('active') and p.get('wall_supported') and set(p['rooms'])<=parents for p in self.portals.values())
            if protected:
                near=sum(dilate(masks[k]).astype(np.int16) for k in parents)
                if np.count_nonzero(removed&(near>=2))<3:blocked.update(parents);reasons['measured_portal_merge_without_wall_change']+=1
        synthetic=int(proposal.max())+1
        for old in sorted(blocked):
            result[masks[old]]=synthetic;kinds[synthetic]=self.records.get(old,{}).get('kind','rose2_observed_component');synthetic+=1
        self.stats['rejected_unsupported']+=sum(reasons.values())
        self.stats['last_rejection_reasons']=dict(reasons)
        return result,kinds

    def associate(self,proposal,occ,kinds,stamp,physical_pairs=()):
        proposal=np.where(occ==0,proposal,0).astype(np.int32);self.expand(occ)
        if self.cfg.get('efficiency_fix_enabled',False):proposal,kinds=self.conservative_proposal(proposal,occ,kinds,stamp,physical_pairs)
        current=self.labels.copy();old_ids=[k for k,r in self.records.items() if self.canonical(k)==k and stamp-r['last_seen']<=self.cfg.get('region_missing_grace_s',60.)]
        raw_ids=list(map(int,np.unique(proposal[proposal>0])));new_masks={k:proposal==k for k in raw_ids}
        # Include provisional regions first seen while ROSE2 was bootstrapping.
        for k in map(int,np.unique(current[current>0])):
            self.masks[k]=current==k
            if k not in old_ids:old_ids.append(k)
        # Areas/centroids are invariant throughout one association. Repeating
        # full-map reductions inside each old/new pair stalls the ROS owner.
        old_areas={k:int(self.masks[k].sum()) for k in old_ids}
        new_areas={k:int(new_masks[k].sum()) for k in raw_ids}
        old_centers={}
        overlap=np.zeros((len(raw_ids),len(old_ids)),float);scores=overlap.copy()
        raw_index={k:i for i,k in enumerate(raw_ids)}
        # One scan per old mask counts ALL proposal labels. Pairwise full-map
        # intersections otherwise grow as old_regions * new_regions * cells.
        for j,old in enumerate(old_ids):
            labels,counts=np.unique(proposal[self.masks[old]],return_counts=True)
            for label,count in zip(labels,counts):
                i=raw_index.get(int(label))
                if i is not None:overlap[i,j]=int(count)
        for i,k in enumerate(raw_ids):
            new=new_masks[k];ny,nx=np.where(new)
            for j,old in enumerate(old_ids):
                mask=self.masks[old];inter=int(overlap[i,j])
                if inter<3:continue
                retention=inter/max(1,old_areas[old]);iou=inter/max(1,old_areas[old]+new_areas[k]-inter)
                if max(retention,iou)<self.cfg.get('region_association_min_overlap',.2):continue
                if old not in old_centers:
                    oy,ox=np.where(mask);old_centers[old]=(ox.mean(),oy.mean())
                ox,oy=old_centers[old];distance=math.hypot(nx.mean()-ox,ny.mean()-oy)
                scores[i,j]=iou+.6*retention+.2*inter/max(1,new_areas[k])+.03/(1+distance)
        thresholds={k:max(3,.15*old_areas[k]) for k in old_ids}
        split_old=[j for j in range(len(old_ids)) if sum(overlap[i,j]>=thresholds[old_ids[j]] for i in range(len(raw_ids)))>1]
        merge_new=[i for i in range(len(raw_ids)) if sum(overlap[i,j]>=thresholds[old_ids[j]] for j in range(len(old_ids)))>1]
        # Provisional cold-start components may be consolidated by repeated
        # ROSE2 proposals. Confirmed regions need relevant physical evidence;
        # an unrelated wall change elsewhere must never justify their topology.
        import cv2
        confirmed=lambda j:self.records.get(old_ids[j],{}).get('kind','').startswith('rose2')
        added_wall=np.zeros_like(occ,bool) if self.committed_occ is None else (self.committed_occ==0)&(occ==100)
        removed_wall=np.zeros_like(occ,bool) if self.committed_occ is None else (self.committed_occ==100)&(occ==0)
        dilate=lambda mask:cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        justified=True
        for j in split_old:
            if not confirmed(j):continue
            children={raw_ids[i] for i in range(len(raw_ids)) if overlap[i,j]>=thresholds[old_ids[j]]}
            physical=any(a in children and b in children for a,b in physical_pairs)
            justified &= physical or np.count_nonzero(added_wall&dilate(self.masks[old_ids[j]]))>=3
        for i in merge_new:
            parents=[j for j in range(len(old_ids)) if overlap[i,j]>=thresholds[old_ids[j]]]
            if not any(confirmed(j) for j in parents):continue
            near=sum(dilate(self.masks[old_ids[j]]).astype(np.int16) for j in parents)
            protected=any(p.get('active') and p.get('wall_supported') and set(p['rooms'])<={old_ids[j] for j in parents} for p in self.portals.values())
            justified &= (self.cfg.get('efficiency_fix_enabled',False) and not protected) or np.count_nonzero(removed_wall&(near>=2))>=3
        substantial=bool(split_old or merge_new)
        if substantial:
            # Repeated compatible proposals corroborate an observed structural
            # change. Repetition alone cannot turn an open-space cut into rooms.
            same=False
            if self.pending is not None:
                prev=self.pending['labels'];mask=(proposal>0)&(prev>0);pairs=[]
                if mask.any():
                    u,c=np.unique(np.c_[proposal[mask],prev[mask]],axis=0,return_counts=True)
                    pairs=sorted(zip(c,u),reverse=True,key=lambda z:int(z[0]));used_a=set();used_b=set();matched=0
                    for count,(a,b) in pairs:
                        if int(a) not in used_a and int(b) not in used_b:matched+=int(count);used_a.add(int(a));used_b.add(int(b))
                    same=matched/max(1,mask.sum())>=.9
            confirmations=self.pending['confirmations']+1 if same else 1
            first=self.pending.get('first',stamp) if self.pending is not None else stamp
            reason='missing_physical_evidence' if not justified else 'awaiting_consistent_topology'
            self.pending=dict(labels=proposal.copy(),confirmations=confirmations,reason=reason,first=first)
            reasons=self.stats['pending_reason_counts'];reasons[reason]=reasons.get(reason,0)+1
            self.stats.update(pending_reason=reason,pending_confirmations=confirmations)
            if self.cfg.get('efficiency_fix_enabled',False) and stamp-first>self.cfg.get('region_pending_max_age_s',40.):
                self.pending=None;self.stats['pending_expired']+=1;self.stats['pending_reason']='rejected_unstable_or_unsupported_topology'
                return self.bootstrap(proposal,occ,kinds,stamp),False
            if not justified or confirmations<self.cfg.get('region_topology_confirmations',2):
                self.stats['pending_proposals']+=1
                return self.bootstrap(proposal,occ,kinds,stamp),False
        assigned={};used=set()
        if scores.size:
            aa,bb=linear_sum_assignment(-scores)
            for i,j in zip(aa,bb):
                if scores[i,j]>0:assigned[raw_ids[i]]=old_ids[j];used.add(old_ids[j])
        for key in raw_ids:
            if key not in assigned:assigned[key]=self._new()
        result=np.zeros_like(proposal)
        for key,stable in assigned.items():result[proposal==key]=stable
        for j in split_old:
            children=[assigned[raw_ids[i]] for i in range(len(raw_ids)) if overlap[i,j]>=3]
            self.lineage.append(dict(event='split',stamp=stamp,parent=old_ids[j],children=sorted(set(children))));self.stats['splits']+=1
        survivors=set(assigned.values())
        retired_owner={old_ids[j]:int(np.argmax(overlap[:,j])) for j in range(len(old_ids)) if old_ids[j] not in survivors and np.any(overlap[:,j]>=3)}
        for i in merge_new:
            merged=[old_ids[j] for j in range(len(old_ids)) if overlap[i,j]>=3 and retired_owner.get(old_ids[j])==i]
            for old in merged:self.alias[old]=assigned[raw_ids[i]]
            if merged:self.lineage.append(dict(event='merge',stamp=stamp,survivor=assigned[raw_ids[i]],sources=merged));self.stats['merges']+=1
        self.labels=result;self.expand(occ);self.committed_occ=occ.copy();self.pending=None;self.stats['commits']+=1;self.stats['pending_reason']=None
        self.remember(stamp,kinds,assigned)
        return self.labels.copy(),True
    def bootstrap(self,proposal,occ,kinds,stamp):
        # Preserve the previous partition; new disconnected measured components
        # get provisional identities rather than resetting existing ones.
        import cv2
        previous=self.labels.copy() if self.labels is not None else np.zeros_like(occ)
        self.expand(occ)
        if self.cfg.get('efficiency_fix_enabled',False) and np.any((previous==0)&(self.labels>0)):self.stats['geometry_expansions']+=1
        missing=(occ==0)&(self.labels==0);n,cc=cv2.connectedComponents(missing.astype(np.uint8),connectivity=4)
        for i in range(1,n):
            if np.count_nonzero(cc==i)<max(3,self.cfg.get('room_min_provisional_area_m2',.5)/self.res**2):continue
            component=cc==i;present=set(map(int,np.unique(self.labels[self.labels>0])));matches=[]
            for old,record in self.records.items():
                if old in present or self.canonical(old)!=old or stamp-record['last_seen']>self.cfg.get('region_missing_grace_s',60.):continue
                inter=int(np.count_nonzero(component&self.masks[old]))
                if inter>=3 and inter/max(1,self.masks[old].sum())>=.5:matches.append((inter,old))
            self.labels[component]=max(matches)[1] if matches else self._new()
        self.remember(stamp,{},{})
        if self.committed_occ is None:self.committed_occ=occ.copy()
        return self.labels.copy()
    def remember(self,stamp,kinds,assigned):
        present=set(map(int,np.unique(self.labels[self.labels>0])))
        for key in present:
            previous=self.records.get(key,{})
            if previous and previous.get('missing'):self.stats['reacquired']+=1
            mask=self.labels==key;old=self.masks.get(key);added=int(np.count_nonzero(mask&~old)) if old is not None else int(mask.sum())
            raw=[r for r,s in assigned.items() if s==key]
            self.records[key]=dict(previous,last_seen=stamp,missing=False,raw_region_ids=raw or previous.get('raw_region_ids',[]),kind=kinds.get(raw[0],previous.get('kind','provisional_known_free')) if raw else previous.get('kind','provisional_known_free'),added_cells=added)
            self.masks[key]=mask.copy()
        for key in set(self.records)-present:self.records[key]['missing']=True
        self.stats['ghosts']=sum(r.get('missing',False) and self.canonical(k)==k for k,r in self.records.items())
    def portals_update(self,proposals,stamp,res,frame):
        result=[];used=set()
        for old in self.portals.values():old['active']=False
        for source in proposals:
            p=dict(source);physical=p['kind']=='measured_geometric_neck';matches=[]
            for pid,old in self.portals.items():
                if pid in used or bool(old['wall_supported'])!=physical:continue
                distance=math.dist(p['cell'],old['cell'])*res
                pairs_equal={self.canonical(k) for k in p['rooms']}=={self.canonical(k) for k in old['rooms']}
                if distance<=self.cfg.get('portal_association_distance_m',.8) and (physical or pairs_equal):matches.append((distance,pid))
            pid=min(matches)[1] if matches else (f'P{self.next_portal:03d}' if physical else f'L{self.next_logical:03d}')
            if not matches:
                if physical:self.next_portal+=1
                else:self.next_logical+=1
            old=self.portals.get(pid,{});count=old.get('stable_observations',0)+int(old.get('scan_frame')!=frame)
            p.update(active=True,portal_id=pid,wall_supported=physical,stable_observations=count,tentative=count<self.cfg.get('region_portal_observations',3),last_updated=stamp,scan_frame=frame,passed_count=old.get('passed_count',0),observed=old.get('observed',False),last_direction=old.get('last_direction'),last_passed_at=old.get('last_passed_at'),connects_unknown=False)
            self.portals[pid]=p;used.add(pid);result.append(p)
        return result

def update_stable_map(topology,grid,proposal,kinds,proposal_changed):
    """Commit through RoomMap's existing wall/safety checks and identity fields."""
    occ=grid.occupancy();tracker=topology.tracker;tracker.res=grid.res;stamp=float(grid.last_scan)
    if tracker.labels is None:tracker.labels=np.zeros_like(occ,np.int32)
    if proposal_changed:
        _,physical,_,_=topology._external_proposals(grid,occ,proposal)
        labels,committed=tracker.associate(proposal,occ,kinds,stamp,[(a,b) for a,b,*_ in physical])
    else:labels=tracker.bootstrap(proposal,occ,kinds,stamp);committed=False
    topology.labels=labels;topology.alias=tracker.alias;topology.next_id=tracker.next_id
    old_rooms=topology.rooms;topology.rooms={}
    for key in map(int,np.unique(labels[labels>0])):
        yy,xx=np.where(labels==key);record=tracker.records[key];old=old_rooms.get(key,{})
        area=float(len(xx)*grid.res**2)
        reference_area=old.get('version_area_m2',area);version=old.get('region_version',1)+int(abs(area-reference_area)>=topology.cfg.get('region_version_area_change_m2',4.))
        version_area=area if version!=old.get('region_version',1) else reference_area
        topology.rooms[key]=dict(room_id=f'T{key:04d}',stable_region_id=f'T{key:04d}',raw_region_ids=record.get('raw_region_ids',[]),region_version=version,version_area_m2=version_area,kind=record.get('kind','provisional_known_free'),area_m2=area,bounds_cells=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],centroid_cell=[float(xx.mean()),float(yy.mean())],neighbors=[],last_updated=stamp)
    _,narrow,logical,_=topology._external_proposals(grid,occ,labels);safe=grid.safe(topology.cfg.get('room_footprint_radius_m',.38));portals=[]
    for a,b,cells,center,width in narrow+logical:
        if a==b:continue
        portals.append(dict(rooms=[a,b],cell=list(center),width_m=width,traversable=bool(any(safe[c[1],c[0]] and safe[d[1],d[0]] for c,d in cells)),kind='measured_geometric_neck' if width is not None else 'logical_distance_boundary',required_radius_m=topology.cfg.get('room_footprint_radius_m',.38)))
    topology.portals=tracker.portals_update(portals,stamp,grid.res,grid.frames)
    for p in topology.portals:
        if p['traversable']:
            a,b=p['rooms'];topology.rooms[a]['neighbors'].append(b);topology.rooms[b]['neighbors'].append(a)
        if p['wall_supported'] and not p['tentative'] and p['portal_id'] not in topology.notified_portals:
            topology.notified_portals.add(p['portal_id']);topology.segmenter.notify_portal()
    signature=(tuple(sorted(topology.rooms)),tuple(sorted((p['portal_id'],tuple(sorted(p['rooms'])),p['traversable'],p['tentative']) for p in topology.portals)))
    changed=signature!=getattr(topology,'stable_signature',None)
    if changed:topology.revision+=1
    topology.stable_signature=signature;topology.previous_occ=occ.copy()
    return changed or committed
