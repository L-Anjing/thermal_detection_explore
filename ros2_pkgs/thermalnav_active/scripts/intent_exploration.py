"""Geometric region intentions over shared topology, observation history and safe NBVs.

Labels are measured geometric hypotheses, never confirmed semantic rooms.
Cell-anchored RoomManager events retain their ownership through split/merge.
This module writes no maps, coordinates, motion commands or search-completion.
"""
import copy
import hashlib
import json
import math
from collections import deque
import numpy as np
from room_manager import RoomManager
from nbv_planner import NBVPlanner

STATES=('UNVISITED','EXPLORING','PARTIALLY_EXPLORED','SATURATED','BLOCKED','SEARCHED')






def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]


class IntentRegionMemory(RoomManager):
    """Extend the existing region memory, not a second topology/history owner."""
    def __init__(self,cfg,clock):
        super().__init__(cfg,clock)
        self.physical_region=0;self.transitions=deque(maxlen=64);self.last_presence=None
        self.selection={}
        self.cell_visits=None;self.last_search_region=0
        self.traversed_cells=None;self.motion_grid=None

    def update(self,grid,reachable=None,clusters=()):
        super().update(grid,reachable,clusters)
        self.motion_grid=grid
        if self.traversed_cells is None or self.traversed_cells.shape!=grid.covered.shape:
            self.traversed_cells=np.zeros_like(grid.covered,dtype=bool)
        # RoomManager's cell arrays own counts/gains; events own reasons/frames.
        # No gain is copied when region IDs split/merge.
        if self.cell_visits is None:self.cell_visits=np.zeros(grid.covered.shape,np.int32)
        for key,r in self.memory.items():
            r.update(geometry_confidence='provisional_measured_geometry',
                     person_search_coverage='UNKNOWN',
                     last_leave_reason=None,last_reenter_reason=None)
            r['state']='EXPLORING' if key==self.physical_region and self.groups.get(key) else 'PARTIALLY_EXPLORED' if r['valid_observations'] or r['actual_new_m2']>0 else 'UNVISITED'
            r['search_visits']=int(self.cell_visits[self.topology.labels==key].sum())
            for event in self.transitions:
                if self.topology.at(tuple(event['from_cell']))==key:r['last_leave_reason']=event['reason']
                if self.topology.at(tuple(event['to_cell']))==key:r['last_reenter_reason']=event['reason']

    def motion(self,pose):
        # Transit history is separate from verified observation/search visits.
        grid=self.motion_grid
        if grid is not None and self.traversed_cells is not None:
            from path_navigation import route_cells
            previous=self.last_pose if self.last_pose is not None else pose
            radius=max(0,int(math.ceil(self.cfg.get('thermal_revisit_radius_m',.3)/grid.res)))
            for x,y in route_cells([grid.cell(previous),grid.cell(pose)]):
                if grid.inside((x,y)):
                    self.traversed_cells[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]=True
        super().motion(pose)

    def presence(self,grid,pose):
        cell=grid.cell(pose);key=self.topology.at(cell)
        self.physical_region=key
        # Active search context follows actual position, never a remote goal
        # merely selected or cancelled on the way there.
        if self.current is None:
            self.active=key;self.active_anchor=cell if key else None
        self.last_presence=cell

    def prepare(self,candidates):
        super().prepare(candidates)
        for key,r in self.memory.items():
            recent=self._recent(key);valid=[e for e in recent if e.get('valid_frame') and e['success']]
            low=len(valid)>=2 and all(e['gain_m2']<self.cfg['min_actual_gain_m2'] for e in valid[-2:])
            failed=len(recent)>=2 and all(not e['success'] for e in recent[-2:])
            views=self.groups.get(key,[])
            if (r.get('reachable_cells')==0 and r['frontier_ids']) or (failed and not views):state='BLOCKED'
            elif low:state='SATURATED'
            elif key==self.physical_region and views:state='EXPLORING'
            elif r['valid_observations'] or r['actual_new_m2']>0:state='PARTIALLY_EXPLORED'
            else:state='UNVISITED'
            # New useful candidates/geometry can reactivate a saturated region.
            if low and views and max(v.components.get('expected_gain_m2',0.) for v in views)>=self.cfg.get('intent_reactivate_gain_m2',1.):
                state='EXPLORING' if key==self.physical_region else 'PARTIALLY_EXPLORED'
            r['state']=state;r['remaining_directions']=[round(float(v.yaw),3) for v in sorted(views,key=lambda v:v.utility,reverse=True)[:4]]

    def signature(self,key,grid):
        mask=self.topology.labels==key
        return hashlib.sha256(np.packbits(mask).tobytes()+grid.occupancy()[mask].tobytes()).hexdigest()[:20]

    def choose(self,candidates):
        self.prepare(candidates)
        if not self.groups:
            self.reason='no topology-associated safe candidate: geometry fallback'
            self.selection=dict(intent='GEOMETRY_FALLBACK',selected_region_id=None,reason=self.reason,source='geometry',search_complete=False)
            candidates[0].components['region_intent']=dict(self.selection)
            return candidates[0]
        choices={k:max(vs,key=lambda v:v.utility) for k,vs in self.groups.items()}
        best=max(choices,key=lambda k:choices[k].utility);local=self.physical_region
        reason='select safe reachable geometric region';intent='EXPLORE_NEW_REGION'
        if local in choices:
            recent=self._recent(local)
            declining=len(recent)>=2 and all((not e['success']) or (e.get('valid_frame') and e['gain_m2']<self.cfg['min_actual_gain_m2']) for e in recent[-2:])
            # Relative comparison in original utility units; no forced lease or
            # number-of-LOOK completion. Large improvements can still leave.
            comparable=choices[best].utility<=choices[local].utility*(1.+self.cfg.get('intent_switch_relative_margin',.35))
            if not declining and comparable:
                best=local;reason='stay: useful local candidates and no material global improvement'
            elif declining:reason='switch allowed: measured marginal gain/failure decline'
            else:reason='switch allowed: material utility improvement over safe local alternatives'
        if best==local:intent='CONTINUE_CURRENT_REGION'
        elif self.memory[best]['valid_observations']:intent='REVISIT_REGION'
        chosen=choices[best]
        looks=[v for v in self.groups.get(local,[]) if v.action=='LOOK']
        if best==local and looks:
            look=max(looks,key=lambda v:v.utility)
            if look.utility>=chosen.utility*self.cfg.get('intent_observe_relative_utility',.9):
                chosen=look;intent='OBSERVE_CURRENT';reason='useful safe current-position LOOK before local translation'
        self.reason=reason
        self.selection=dict(intent=intent,selected_region_id=f'T{best:04d}',active_region=None if not local else f'T{local:04d}',reason=reason,
                            source='hierarchical_geometry',eligible_regions=len(choices),
                            current_candidates=len(self.groups.get(local,[])),search_complete=False)
        chosen.components['region_intent']=dict(self.selection)
        return chosen

    def begin(self,v,grid,pose):
        super().begin(v,grid,pose)
        self.current['intent']=copy.deepcopy(v.components.get('region_intent',{}))
        # Retain actual current region during transit; destination is separate.
        self.active=self.physical_region;self.active_anchor=grid.cell(pose)

    def feedback(self,grid,result):
        if self.current:
            cell=self.current['cell'];intent=self.current.get('intent',{})
        else:return
        super().feedback(grid,result)
        actual=result.get('timing',{}).get('actual_pose')
        reached=result['success'] and result.get('timing',{}).get('valid_new_frame',False)
        if actual:reached=reached and math.dist(actual[:2],grid.world(cell))<=.35
        if not reached:return
        key=self.topology.at(cell);old=self.topology.at(getattr(self,'last_search_cell',cell)) if self.last_search_region else 0
        kind='LOCAL_OBSERVATION'
        if old and old!=key:
            kind='REVISIT' if self.cell_visits[self.topology.labels==key].any() else 'NEW_REGION'
            old_cell=getattr(self,'last_search_cell',cell)
            self.transitions.append(dict(time=self.clock(),from_cell=list(old_cell),to_cell=list(cell),kind=kind,
                                         reason=intent.get('reason',self.reason),gain_m2=result.get('room_feedback',{}).get('gain_m2')))
        self.cell_visits[cell[1],cell[0]]+=1;self.last_search_region=key;self.last_search_cell=cell
        result['region_visit_kind']=kind
        # No unsupported REDUNDANT_REVISIT label: low realized gain alone cannot
        # invalidate a justified expectation. Transit is recorded separately.

    def diagnostic(self):
        d=super().diagnostic()
        d.update(selection=self.selection,physical_region=None if not self.physical_region else f'T{self.physical_region:04d}',
                 region_states={f'T{k:04d}':r['state'] for k,r in self.memory.items()},
                 transitions=list(self.transitions),completion='UNKNOWN_PERSON_SEARCH',
                 redundant_revisits=None,person_discoveries=None)
        return d


class ExplorationPlanner(NBVPlanner):
    def __init__(self,config,**kwargs):
        super().__init__(dict(config,hierarchical_enabled=True),**kwargs)
        self.room_manager=IntentRegionMemory(self.cfg,self.clock)

    def begin(self,v,grid,pose):
        super().begin(v,grid,pose);self.room_manager.begin(v,grid,pose)

    def observe_execution(self,*args,**kwargs):
        super().observe_execution(*args,**kwargs)
        pose=kwargs.get('pose',args[5] if len(args)>5 else None)
        if pose is not None and self.active:self.room_manager.motion(pose)

    def plan(self,grid,pose,camera_views,policy='exploration',radius=.38):
        m=self.room_manager;m.update(grid);m.grid=grid;m.presence(grid,pose)
        return super().plan(grid,pose,camera_views,policy,radius)

    def select_candidate(self,default,grid,pose):
        return self.room_manager.choose(self.candidates)

    def feedback(self,v,grid,success,reason=''):
        super().feedback(v,grid,success,reason)
        self.room_manager.feedback(grid,self.last_result)
        self.last_result['region_intent']=copy.deepcopy(v.components.get('region_intent',{}))



    def diagnostics(self):
        d=super().diagnostics();d['policy']='exploration';d['room_memory']=self.room_manager.diagnostic();return d


# Import compatibility only: both names are the SAME maintained implementation.
IntentNBV=ExplorationPlanner
