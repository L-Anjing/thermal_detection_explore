#!/usr/bin/env python3
"""Small same-input frozen real-LiDAR BEV scoring audit; no ROS, no map writes."""
import sys,json,math,time,copy,argparse
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from nbv_planner import NBVViewpoint
from target_aware import TargetAwareNBV
from thermal_centric import exit_lookahead
from test_target_aware import config
ROOT=Path(__file__).resolve().parents[3]


def compare(source,near_fill=False):
 source=source.resolve()
 cfg=config();result=[];decisions=[json.loads(l) for l in (source/'actions.decisions.jsonl').read_text().splitlines()]
 robot=__import__('yaml').safe_load((ROOT/'config/robot_scout_mini.yaml').read_text());camera=robot['thermal_camera']
 executions=[json.loads(l) for l in (source/'actions.execution.jsonl').read_text().splitlines()]
 targets=[json.loads(l) for l in (source/'targets.jsonl').read_text().splitlines()]
 # Current mainline calibrated sensor, not a claim to recover historical tilt.
 width=camera['width'];height=camera['height'];fx=width/(2*math.tan(math.radians(camera['horizontal_fov_deg'])/2));K=np.array([[fx,0,width/2],[0,fx,height/2],[0,0,1.]])
 R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
 views=[(np.array([camera['position'][k] for k in ('x','y','z')]),R,K,width,height)]
 for file in sorted(source.glob('frame_*.npz')):
  f=np.load(file);stamp=float(f['stamp']);d=min(decisions,key=lambda d:abs(d['stamp']-stamp));e=min(executions,key=lambda e:abs(e['stamp']-stamp));pose=e['pose'];g=Grid(float(f['resolution']),len(f['occ']),floor=0.)
  assert abs(float(f['origin'][0])-float(f['origin'][1]))<1e-8
  g.origin=float(f['origin'][0]);occ=f['occ'];g.log[:]=np.where(occ==0,-3.,np.where(occ==100,3.,0.));g.covered[:]=f['planner_covered'] if 'planner_covered' in f else f['thermal_observation']==0
  from near_field import platform_near_field_config
  thermal=__import__('yaml').safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml').read_text())
  g.near_field_cfg=platform_near_field_config(robot,near_fill,thermal)
  captured=json.loads(str(f['thermal_model_json'])) if 'thermal_model_json' in f else None
  provenance='current calibrated level camera; historical tilt unavailable'
  if captured and captured.get('camera_origin'):
   body=captured['body_pose'];yaw=body[2];C=np.array([[math.cos(yaw),-math.sin(yaw),0.],[math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
   origin=np.array(captured['camera_origin']);actual_R=np.array(captured['camera_rotation']);K=np.array(captured['K']);width,height=captured['width'],captured['height']
   offset=C.T@(origin-np.array([body[0],body[1],0.]));R=C.T@actual_R;views=[(offset,R,K,width,height)]
   g.ground.normal=np.array(captured['ground_normal']);g.ground.offset=captured['ground_offset']
   g.near_field_cfg.update(z_bands=captured['z_bands'],aggregation=captured['aggregation'],min_range_m=captured['min_range_m'])
   pose=[*body,0.];provenance='captured valid-frame TF/K/ground/bands and body pose'
  safe=g.safe(.4313);clear=cv2.distanceTransform((occ==0).astype(np.uint8),cv2.DIST_L2,5)*g.res
  packets=[t for t in targets if t['stamp']<=stamp]
  packet=packets[-1] if packets else None
  calibrated=dict(offset=views[0][0].tolist(),rotation=R.tolist(),K=K.tolist(),width=width,height=height,modality='thermal_monocular_lidar',localization_method='lidar_projection')
  initial=(g.log.copy(),g.covered.copy());state=(e['linear_speed'],e['angular_speed_reported']);rows={}
  # Identical real historical candidate endpoints; paths are recomputed on the
  # same frozen safe mask. No hidden unknown cells are promoted to Free.
  candidates=d['eligible_candidates'][:18]
  for label,mode,motion in (('baseline','baseline',True),('thermal_only','v1_a',False),('motion','v1_a',True),('future','v1_b',True),('branch_exit','v1_b',True)):
   p=TargetAwareNBV(dict(cfg,thermal_centric_mode=mode,event_vlm_enabled=False,region_by_region_enabled=True),clock=lambda:stamp,speed=1.2,yaw_rate=1.5)
   if packet:p.target_packet=dict(stamp=packet['stamp'],camera=calibrated,targets=copy.deepcopy(packet['targets']))
   p.motion_state=state;p.original_views=views;p.room_manager.grid=g;p.room_manager.topology.labels=f['labels'];p.candidates=[];start=time.perf_counter()
   for old in candidates:
    c=tuple(old['cell'])
    if not g.inside(c) or not safe[c[1],c[0]]:continue
    path=p.plan_path(g,g.cell(pose),c,safe)
    if not path:continue
    v=NBVViewpoint(c,old['yaw'],set(),path,old['action']);v._visibility,_=p.execution_visibility(g,pose,v,views,occ)
    # Historical target evidence is read-only; calibrated level camera is
    # shared by every variant. Target Belief is never updated by replay.
    accepted=p.score(v,g,pose,clear,.4313)
    if label=='thermal_only':
     v.utility=v.components['expected_task_gain']/(v.components['path_m']/1.2+4.)-v.components['revisit_cost'];v.components['score']=v.utility
    v.components['accepted']=bool(accepted);p.candidates.append(v)
   if label=='branch_exit':
    p.candidates=[v for v in p.candidates if v.components['accepted']]
    exit_lookahead(p,g,pose)
   ordered=sorted((v for v in p.candidates if v.components['accepted']),key=lambda v:v.utility,reverse=True);selected=ordered[0] if ordered else None
   if label=='branch_exit' and ordered:
    from thermal_centric import branch_choice
    groups={}
    for v in ordered:groups.setdefault(p.room_manager.topology.at(v.cell),v)
    selected=groups[branch_choice(groups,p.room_manager.topology.at(g.cell(pose)),0)]
   rows[label]=dict(computation_ms=(time.perf_counter()-start)*1000.,selected_cell=list(selected.cell) if selected else None,top=[dict(cell=list(v.cell),yaw=v.yaw,accepted=v.components['accepted'],thermal_m2=v.components.get('thermal_gain_now_m2',v.components['known_new_m2']),future=v.components.get('future_thermal_value_m2_equivalent',0.),target=v.components.get('inspection_gain',0.),seconds=v.components['time_seconds'],initial_turn=v.components.get('motion_time',{}).get('initial_turn_rad',None),final_turn=v.components.get('motion_time',{}).get('final_turn_rad',None),revisit=v.components['revisit'],repeated_path_m=v.components.get('repeated_path_m',0.),utility=v.utility) for v in ordered[:3]])
  np.testing.assert_array_equal(g.log,initial[0]);np.testing.assert_array_equal(g.covered,initial[1]);result.append(dict(camera_provenance=provenance,coverage_source='planner_covered' if 'planner_covered' in f else 'measured_camera_display_proxy_not_exact_planner_history',map=str(file.relative_to(ROOT)),stamp=stamp,state=pose+list(state),variants=rows))
 return dict(forward_near_fill_enabled=near_fill,method='same frozen real LiDAR/thermal history, at most 18 historical candidate endpoints; empty replay action history; per-frame captured TF/K/ground where available, otherwise disclosed level calibration; nearest recorded vx/wz; latest past target packet',frames=result)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--source',type=Path,default=ROOT/'log/efficiency_fix/baseline');parser.add_argument('--near-fill',action='store_true');a=parser.parse_args();r=compare(a.source,a.near_fill);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2));print('Offline maps:',len(r['frames']))
 for f in r['frames']:print(Path(f['map']).name,{k:v['selected_cell'] for k,v in f['variants'].items()})
