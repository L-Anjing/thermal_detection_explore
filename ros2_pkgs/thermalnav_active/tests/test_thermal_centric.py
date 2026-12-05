"""V1 mathematical and safe-topology regressions; no synthetic coverage commits."""
import sys,math,copy
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from thermal_centric import motion_time,thermal_union,future_value,branch_choice,exit_lookahead
from test_target_aware import config,fixture
from target_aware import TargetAwareNBV
from nbv_planner import NBVViewpoint
from test_room_manager import fork


def test_a_orientation_and_motion_concurrent_turn_cost():
 p=[[0,0],[4,0]];f=motion_time(p,0,0,.8,0,{},1.2,1.5);b=motion_time(p,math.pi,0,.8,0,{},1.2,1.5)
 assert motion_time(p,.3,0,0.,0.,{},1.2,1.5)['initial_align_s']>0
 assert f['seconds']<b['seconds'];assert f['initial_align_s']==0;assert b['initial_align_s']>0
 assert motion_time([[0,0],[0,0]],0,0,0,0,{})['seconds']>=2


def test_b_covered_thermal_still_has_bounded_unknown_opportunity():
 g,pose,cam,t=fixture();g.covered[:]=True;g.log[:,60:]=0.;cfg=config();p=TargetAwareNBV(dict(cfg,thermal_centric_mode='v1_b'))
 v=NBVViewpoint((54,40),0.,set(),[(40,40),(54,40)],'MOVE');assert g.safe(.4313)[40,54];v._visibility=(set(),{(60,y) for y in range(34,47)})
 before=g.log.copy();value=future_value(g,v,p.room_manager,cfg)
 v._thermal_weights={};v.components=dict(score=0.,path_m=3.6,revisit=0.);
 from thermal_centric import rank
 assert not rank(p,v,g,pose,0.);assert v.components['thermal_gain_now_m2']==0.;assert v.utility>0.
 assert not v.components['productive_task'] # Future without an observed portal cannot justify travel.
 assert 0<value<=4.;np.testing.assert_array_equal(before,g.log)
 g.log[:,60:]=3.;assert future_value(g,v,p.room_manager,cfg)==0


def test_c_union_does_not_repeat_coverage_or_write_map():
 covered=np.zeros((8,8),bool);weights={}
 for _ in range(30):
  for cell in ((2,2),(3,2)):weights[cell]=max(weights.get(cell,0),.65)
 assert abs(thermal_union(weights,covered,.2)-2*.65*.04)<1e-8
 weights[(2,2)]=1.;assert thermal_union(weights,covered,.2)<.081
 covered[2,2]=True;assert abs(thermal_union(weights,covered,.2)-.65*.04)<1e-8


def test_d_e_branch_commitment_releases_without_valid_local_task():
 a=S(utility=.101,components={});b=S(utility=.1,components={})
 assert branch_choice({1:a,2:b},2,0)==2
 assert branch_choice({1:a},2,0)==1
 # Destination remains committed even before physical entry; no lease timeout.
 assert branch_choice({1:a,2:b},0,2)==2


def test_f_high_value_large_angle_target_look_is_not_filtered():
 g,pose,cam,t=fixture();cfg=dict(config(),thermal_centric_mode='v1_a',efficiency_fix_enabled=False)
 p=TargetAwareNBV(cfg,clock=lambda:10.,speed=1.2,yaw_rate=1.5);p.target_packet=dict(stamp=10.,camera=cam,targets=[t]);p.original_views=[]
 v=NBVViewpoint(g.cell(pose),math.pi,set(),[g.cell(pose)],'LOOK');v._visibility=(set(),set())
 # Face a real target behind the body, rather than fabricating gain.
 t['position']=[-3.5,0.,.9];clear=np.full(g.log.shape,10.)
 assert p.score(v,g,pose,clear,.38);assert v.components['inspection_gain']>0
 assert v.components['motion_time']['final_turn_rad']>3.;assert v.utility>0


def test_g_loop_next_route_does_not_force_entry_portal_and_checks_obstacles():
 g,m=fork();cfg=dict(config(),thermal_centric_mode='v1_b');p=TargetAwareNBV(cfg,speed=1.2,yaw_rate=1.5);p.room_manager=m;p.candidates=[]
 for key in (2,3):
  s=m.groups[key][0];v=NBVViewpoint(s.cell,0.,set(),s.path,'MOVE');v.utility=.2;v._thermal_weights={v.cell:1.};v.components=dict(expected_task_gain=3.,time_seconds=10.,revisit_cost=0.,target_gain_m2_equivalent=0.);p.candidates.append(v)
 exit_lookahead(p,g,[*g.world((44,44)),0.,.2])
 assert all(v.components['exit_lookahead']['safe_route'] for v in p.candidates)
 assert all(not v.components['exit_lookahead']['forced_entry_portal'] for v in p.candidates)
 # Block both exits. No second leg may cross Occupied.
 g.log[58:61,:]=3.;g.log[:,58:61]=3.
 for v in p.candidates:v.components.pop('exit_lookahead',None)
 exit_lookahead(p,g,[*g.world((44,44)),0.,.2]);assert not any('exit_lookahead' in v.components for v in p.candidates)


def test_real_v1_candidate_log_is_json_serializable_after_timing_feedback():
 import json
 from nbv_planner import predict_visibility
 g,pose,cam,t=fixture();cfg=dict(config(),thermal_centric_mode='v1_a',efficiency_fix_enabled=False)
 p=TargetAwareNBV(cfg,clock=lambda:10.,speed=1.2,yaw_rate=1.5)
 views=[(np.array(cam['offset']),np.array(cam['rotation']),np.array(cam['K']),cam['width'],cam['height'])]
 p.original_views=views
 # Exercise the same numpy values introduced by timing-model observations.
 p.look_time.predict=lambda angle:dict(expected_seconds=np.float64(1.8),success_seconds=np.float64(1.8))
 for mode in ('v1_a','v1_b'):
  p.cfg['thermal_centric_mode']=mode
  v=NBVViewpoint(g.cell((3.,0.)),np.float64(.3),set(),[g.cell(pose),g.cell((3.,0.))],'MOVE')
  v._visibility,_=p.execution_visibility(g,pose,v,views,g.occupancy());p.score(v,g,pose,np.full(g.log.shape,10.),.38)
  json.dumps(v.components)


def test_second_leg_inspection_counts_only_novel_target_ids():
 g,m=fork();p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b'),speed=1.2,yaw_rate=1.5);p.room_manager=m;p.candidates=[]
 for key,terms in ((2,[dict(target_id='A',gain=1.)]),(3,[dict(target_id='A',gain=.9),dict(target_id='B',gain=.1)])):
  s=m.groups[key][0];v=NBVViewpoint(s.cell,0.,set(),s.path,'MOVE');v.utility=.2;v._thermal_weights={};v.components=dict(expected_task_gain=3.,time_seconds=10.,revisit_cost=0.,inspection_terms=terms);p.candidates.append(v)
 exit_lookahead(p,g,[*g.world((44,44)),0.,.2]);v=p.candidates[0];future_time=v.components['exit_lookahead']['time_s']
 expected=(3.+.25*(4.*.1/1.1))/(13.+.25*future_time)
 assert abs(v.components['exit_lookahead']['next_target_gain_m2_equivalent']-4.*.1/1.1)<1e-9
 assert abs(v.components['exit_lookahead']['paired_utility']-expected)<1e-9
 assert v.utility>=.2 # Examined candidates are not penalized against unexamined ones.


def test_destination_commitment_and_significant_new_topology_release():
 a=S(utility=.101,components={});b=S(utility=.1,components={})
 assert branch_choice({1:a,2:b},1,2)==2
 a.utility=.5;a.components['new_topology_opportunity']=True
 assert branch_choice({1:a,2:b},2,2)==1
 a.components.clear();assert branch_choice({1:a,2:b},2,2)==1
 a.utility=.15;assert branch_choice({1:a,2:b},2,2)==2


def test_second_leg_prediction_uses_candidate_pose_and_real_safe_route():
 from unittest.mock import patch
 from path_navigation import path_signature
 g,m=fork();p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b'),speed=1.2,yaw_rate=1.5);p.room_manager=m;p.candidates=[];p.original_views=[]
 for key in (2,3):
  s=m.groups[key][0];v=NBVViewpoint(s.cell,0.,set(),s.path,'MOVE');v.utility=.2;v._thermal_weights={v.cell:1.};v.components=dict(expected_task_gain=3.,time_seconds=10.,revisit_cost=0.);p.candidates.append(v)
 old_paths=[copy.deepcopy(v.path) for v in p.candidates]
 with patch.object(p,'execution_visibility',wraps=p.execution_visibility) as prediction:
  exit_lookahead(p,g,[*g.world((44,44)),0.,.2])
  assert prediction.call_count==2
  for call in prediction.call_args_list:
   _,start,second,_,_=call.args
   previous=next(v for v in p.candidates if tuple(g.world(v.cell))==tuple(start[:2]))
   assert second.path[0]==previous.cell;assert second.path[-1]==second.cell
 for v,old in zip(p.candidates,old_paths):
  assert v.path==old;assert v.components['exit_lookahead']['next_thermal_gain_m2']==0.
  assert v.utility>=.2;assert v.components['exit_lookahead']['second_route_signature']


def test_future_portal_discount_requires_observed_wall_support():
 g,pose,cam,t=fixture();g.log[:,60:]=0.;p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b'))
 v=NBVViewpoint((54,40),0.,set(),[(40,40),(54,40)],'MOVE');v._visibility=(set(),{(60,y) for y in range(34,47)})
 portal=dict(cell=[54,40],traversable=True,tentative=False,wall_supported=False)
 p.room_manager.topology.portals=[portal];logical=future_value(g,v,p.room_manager,p.cfg)
 portal['wall_supported']=True;physical=future_value(g,v,p.room_manager,p.cfg)
 assert logical>0 and abs(physical-2*logical)<1e-9


def test_low_gain_long_move_rejected_but_local_look_and_important_target_survive():
 from thermal_centric import rank
 g,pose,cam,t=fixture();p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b'))
 def view(action,path_m,cells,path):
  v=NBVViewpoint(cells[-1],0.,set(),path,action)
  v._visibility=(set(cells),set());v._thermal_weights={c:1. for c in cells}
  v.components=dict(score=0.,path_m=path_m,revisit=0.)
  return v
 cells=[(40+i,40) for i in range(8)] # 0.32 m², like the reported action #13.
 move=view('MOVE',4.22,cells,[(40,40),(61,40)])
 assert not rank(p,move,g,pose,.0526)
 assert move.components['direct_gain_m2']<move.components['minimum_direct_gain_m2']
 look=view('LOOK',0.,cells,[(40,40)])
 assert rank(p,look,g,pose,0.)
 assert rank(p,move,g,pose,.35);assert move.components['important_task']


def test_repeated_route_requires_more_gain_than_a_new_route():
 from thermal_centric import rank
 g,pose,cam,t=fixture();p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b'))
 p.room_manager.traversed_cells=np.zeros_like(g.log)
 def candidate():
  cells={(x,y) for x in range(40,45) for y in range(40,45)}
  v=NBVViewpoint((60,40),0.,cells,[(40,40),(60,40)],'MOVE')
  v._visibility=(cells,set());v._thermal_weights={c:1. for c in cells}
  v.components=dict(score=0.,path_m=4.,revisit=0.)
  return v
 # One square metre no longer earns a four metre move, even on a new route.
 v=candidate();assert not rank(p,v,g,pose,0.)
 # A little more direct gain admits the new route but not a fully visited one.
 v._thermal_weights[(45,40)]=1.;v._thermal_weights[(46,40)]=1.
 assert rank(p,v,g,pose,0.)
 p.room_manager.traversed_cells[:]=1
 assert not rank(p,v,g,pose,0.)


def test_actual_transit_marks_intermediate_route_without_claiming_search_coverage():
 from intent_exploration import IntentRegionMemory
 g,pose,cam,t=fixture();m=IntentRegionMemory(config(),lambda:10.);m.update(g)
 original=g.covered.copy();actions=m.action_cells.copy()
 m.motion((*g.world((40,40)),0.,.7));m.motion((*g.world((50,40)),0.,.7))
 assert m.traversed_cells[40,45] # Includes the traversed segment, not only endpoints.
 assert m.traversed_cells[41,45] # Nearby parallel sampling still counts as a revisit.
 assert not m.traversed_cells[50,45]
 np.testing.assert_array_equal(g.covered,original)
 np.testing.assert_array_equal(m.action_cells,actions)
