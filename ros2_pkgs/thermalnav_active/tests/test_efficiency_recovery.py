"""Regressions for recorded heading excursions, task lifetime and local recovery."""
import copy,json,math,sys,unittest
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
from active_core import Grid
from path_navigation import LookaheadTracker,segment_safe,smooth_path,path_signature
from navigation_control import wrap
from stable_regions import StableRegions
from region_exploration import RegionExploration
from test_target_aware import config
from test_multimodal_context import fork

class EfficiencyRecoveryTests(unittest.TestCase):
 def test_recorded_heading_excursions_keep_safe_continuous_tracking(self):
  frozen=json.loads((Path(__file__).parent/'data/heading_excursions.json').read_text());g=Grid(frozen['grid_resolution'],frozen['grid_size']);g.log[:]=-3.;safe=g.safe(.4313)
  for row in frozen['samples']:
   phases=[]
   for enabled in (False,True):
    t=LookaheadTracker(dict(efficiency_fix_enabled=enabled),1.,1.5);t.begin(row['goal_yaw'],True);t.phase='FOLLOW';t.follow_seconds=1.;t.progress=row['tracking']['progress_m'];t.route_id=row['route_signature'];t.v=row['linear_speed'];t.w=row['angular_speed_reported']
    v,w=t.step_route(g,row['pose'],row['path'],safe,True,row['linear_speed'],row['angular_speed_reported']);phases.append(t.phase)
    self.assertTrue(t.diagnostic.get('rollout_safe',True));self.assertGreaterEqual(v,0.);self.assertLessEqual(abs(w),1.5)
   self.assertEqual(phases,['ALIGN','FOLLOW'])
  self.assertEqual(len(frozen['samples']),3)

 def test_required_look_yaw_and_obstacle_stop_remain(self):
  g=Grid(.1,100);g.log[:]=-3.;safe=g.safe(.38);path=[g.cell((0,0)),g.cell((2,0))];t=LookaheadTracker(dict(efficiency_fix_enabled=True));t.begin(.8,False);pose=[0.,0.,0.]
  for _ in range(180):
   v,w=t.step(pose,None,True,0.,.1);pose[2]=wrap(pose[2]+w*.1)
   if t.phase=='LOOK':break
  self.assertEqual(t.phase,'LOOK');self.assertLess(abs(wrap(pose[2]-.8)),.08)
  t.begin(.8,True);safe[path[-1][1],path[-1][0]]=False
  self.assertEqual(t.step_route(g,pose,path,safe,True),(0.,0.));self.assertTrue(t.path_blocked)

 def test_partial_region_update_keeps_supported_ids_without_infinite_pending(self):
  cfg=dict(efficiency_fix_enabled=True);t=StableRegions(cfg);occ=np.zeros((40,60),np.int8);raw=np.ones_like(occ)
  t.associate(raw,occ,{1:'rose2'},1.);initial=t.labels.copy();raw[:,30:]=2
  # This is an unsupported open-space cut: reject locally, not global Pending.
  labels,accepted=t.associate(raw,occ,{1:'rose2',2:'rose2'},11.)
  self.assertTrue(accepted);np.testing.assert_array_equal(labels,initial);self.assertIsNone(t.pending)
  self.assertGreater(t.stats['rejected_unsupported'],0)
  # A measured wall then supports a real split; history remains spatial.
  covered=np.zeros_like(occ,bool);covered[4:20,4:20]=True;before=covered.copy();occ[:,29]=100;raw[:,29]=0
  t.associate(raw,occ,{1:'rose2',2:'rose2'},21.);labels,accepted=t.associate(raw,occ,{1:'rose2',2:'rose2'},31.)
  self.assertTrue(accepted);self.assertNotEqual(labels[10,10],labels[10,40]);self.assertFalse(np.any(labels[occ!=0]));np.testing.assert_array_equal(covered,before)

 def test_expansion_and_protected_portal_history_survive_split_merge(self):
  t=StableRegions(dict(efficiency_fix_enabled=True));occ=np.full((50,60),-1,np.int8);occ[5:40,5:25]=0;raw=np.where(occ==0,8,0)
  labels,_=t.associate(raw,occ,{8:'rose2'},1.);identity=int(labels[10,10]);occ[5:40,25:45]=0;raw=np.where(occ==0,77,0)
  labels,ok=t.associate(raw,occ,{77:'rose2'},11.);self.assertTrue(ok);self.assertEqual(labels[10,40],identity)
  occ[5:40,25]=100;split=np.where(occ==0,3,0);split[5:40,26:45]=9
  t.associate(split,occ,{3:'rose2',9:'rose2'},21.);labels,ok=t.associate(split,occ,{3:'rose2',9:'rose2'},31.);self.assertTrue(ok)
  left,right=int(labels[10,10]),int(labels[10,40]);self.assertNotEqual(left,right)
  portal=dict(rooms=[left,right],cell=[25,20],width_m=1.2,traversable=True,kind='measured_geometric_neck')
  record=t.portals_update([portal],31.,.2,4)[0];record.update(passed_count=2,observed=True);pid=record['portal_id']
  merged=np.where(occ==0,19,0);labels,ok=t.associate(merged,occ,{19:'rose2'},41.)
  self.assertTrue(ok);self.assertNotEqual(labels[10,10],labels[10,40]);self.assertIn('measured_portal_merge_without_wall_change',t.stats['last_rejection_reasons'])
  occ[5:40,25]=0;merged=np.where(occ==0,19,0)
  t.associate(merged,occ,{19:'rose2'},51.);labels,ok=t.associate(merged,occ,{19:'rose2'},61.);self.assertTrue(ok);self.assertEqual(labels[10,10],labels[10,40]);self.assertTrue(t.alias)
  self.assertEqual(t.portals[pid]['passed_count'],2);self.assertTrue(t.portals[pid]['observed'])

 def test_inspection_history_is_not_an_unbounded_active_todo_list(self):
  cfg=config();cfg.update(efficiency_fix_enabled=True,event_vlm_enabled=False);now=[10.];g=Grid(.2,50);g.log[:]=-3.;m=RegionExploration(cfg,lambda:now[0]);m.grid=g;m.topology.labels=np.ones(g.log.shape,np.int32)
  target=dict(target_id='T1',position=[*g.world((20,20)),.8],last_seen=10.,last_position_stamp=10.,needs_inspection=True,inspection_count=0)
  bearing=dict(target_id='T2',position=None,last_seen=10.,needs_inspection=True,inspection_count=0)
  for _ in range(10):m.set_targets([target,bearing],True)
  self.assertEqual(len(m.targets),2);self.assertEqual(m.task_stats['ACTIVE_UNRESOLVED'],1);self.assertEqual(m.task_stats['UNLOCALIZED'],1)
  self.assertIsNone(m.inspection_tasks['T2']['region']);saved=copy.deepcopy(m.targets)
  now[0]=55.;m.set_targets([],True);self.assertEqual(m.task_stats['ACTIVE_UNRESOLVED'],0);self.assertEqual(m.targets,saved)
  target.update(last_seen=55.,last_position_stamp=55.);m.set_targets([target],True);self.assertEqual(m.task_stats['ACTIVE_UNRESOLVED'],1);self.assertIn('T2',m.targets)
  other=dict(target,target_id='T3');m.set_targets([target,other],True);self.assertEqual(m.task_stats['ACTIVE_UNRESOLVED'],2);self.assertEqual(len(m.targets),3)

 def test_deferred_region_does_not_block_another_safe_task(self):
  g,m=fork();m.cfg['efficiency_fix_enabled']=True;m.inspection_tasks={};m.memory[1]['status']='DEFERRED';m.memory[2]['status']='DEFERRED';m.groups={1:m.groups[1],2:m.groups[2]};m.deferred_at={1:10.,2:10.};v=m.groups[1][0]
  # Actual historical stall: current region was deferred despite valid NBVs.
  with patch.object(m,'prepare'):self.assertIs(m.choose([v,*m.groups[2]]),v)
  m.blocked_tasks=[dict(cell=v.cell,yaw=v.yaw,evidence=m._task_evidence(v),until=40.)]
  with patch.object(m,'prepare'):
   selected=m.choose([*m.groups[1],*m.groups[2]])
  self.assertIs(selected,m.groups[2][0]);self.assertEqual(m.topology.at(selected.cell),2)
  other=m.groups[2][0];m.blocked_tasks.append(dict(cell=other.cell,yaw=other.yaw,evidence=m._task_evidence(other),until=40.))
  with patch.object(m,'prepare'):self.assertIsNone(m.choose([v,other]))
  self.assertTrue(m.reason.startswith('GLOBAL_STALLED'))

class CurrentMapDisplayTests(unittest.TestCase):
 def test_stale_region_mask_cannot_paint_new_unknown_or_obstacle(self):
  from test_region_markers import scene
  from region_markers import region_markers
  from builtin_interfaces.msg import Time
  g,m,_,_=scene();y,x=np.argwhere(m.topology.labels>0)[10];g.log[y,x]=0.;y2,x2=np.argwhere(m.topology.labels>0)[20];g.log[y2,x2]=3.;before=m.topology.labels.copy()
  markers=region_markers(g,m,Time(sec=1))
  for marker in markers.markers:
   if marker.ns=='region_fill':
    for point in marker.points:
     cx,cy=g.cell((point.x,point.y));self.assertEqual(g.occupancy()[cy,cx],0)
  np.testing.assert_array_equal(m.topology.labels,before)

class ArrivalAndDisplayTests(unittest.TestCase):
 def test_measured_chassis_stop_precedes_final_observation_rotation(self):
  g=Grid(.1,180);g.log[:]=-3.;safe=g.safe(.4313);path=[g.cell((-3.,0.)),g.cell((3.,0.))]
  t=LookaheadTracker(dict(efficiency_fix_enabled=True),1.2,1.5);t.begin(math.pi/2,True);pose=[*g.world(path[0]),0.];speed=omega=0.;first_final=None;max_past=-1e9;brakes=0
  for _ in range(1600):
   old=pose.copy();v,w=t.step_route(g,pose,path,safe,True,speed,omega,.1)
   self.assertFalse(t.path_blocked);self.assertGreaterEqual(v,0.)
   if t.phase=='BRAKE':brakes+=1
   if t.phase=='FINAL_ALIGN' and first_final is None:first_final=speed
   # Measured body response obeys finite chassis acceleration, not instant stop.
   speed+=max(-.06,min(.06,v-speed));omega+=max(-.08,min(.08,w-omega))
   mid=pose[2]+omega*.05;pose[0]+=speed*math.cos(mid)*.1;pose[1]+=speed*math.sin(mid)*.1;pose[2]=wrap(pose[2]+omega*.1)
   a=((old[0]-g.origin)/g.res-.5,(old[1]-g.origin)/g.res-.5);b=((pose[0]-g.origin)/g.res-.5,(pose[1]-g.origin)/g.res-.5)
   self.assertTrue(segment_safe(a,b,safe));max_past=max(max_past,pose[0]-g.world(path[-1])[0])
   if t.phase=='LOOK' and abs(omega)<.04:break
  self.assertEqual(t.phase,'LOOK');self.assertLess(abs(wrap(pose[2]-math.pi/2)),.12);self.assertLess(first_final,.03);self.assertLess(max_past,.05);self.assertLess(math.dist(pose[:2],g.world(path[-1])),.35);self.assertGreater(brakes,0)

 def test_productive_preemption_is_not_a_verified_arrival_or_failure(self):
  from test_frontier_search import fixture
  from nbv_planner import NBVPlanner
  g,pose,views,cfg=fixture();cfg['efficiency_fix_enabled']=True;now=[10.];p=NBVPlanner(cfg,clock=lambda:now[0]);v=p.plan(g,pose,views);self.assertIsNotNone(v);p.begin(v,g,pose)
  g.visual_new+=10;now[0]+=2.;p.feedback(v,g,False,'productive_preemption: remaining coverage acquired en route')
  self.assertEqual(p.last_result['kind'],'productive_preemption');self.assertFalse(p.last_result['success']);self.assertEqual(p.metrics['failures'],0);self.assertEqual(p.metrics['verified_observations'],0);self.assertEqual(p.metrics['productive_preemptions'],1)

 def test_fresh_odometry_proves_stability_while_waiting_for_new_image(self):
  from active_node import ActiveNode
  from scout_active import ScoutActiveNode
  from execution_observer import PoseStability
  from nav_msgs.msg import Odometry
  node=object.__new__(ScoutActiveNode);node.planner=S(cfg=dict(efficiency_fix_enabled=True));node.current=object();node.tracker=S(phase='LOOK');node.look_stability=PoseStability();now=[10.];node.get_clock=lambda:S(now=lambda:S(nanoseconds=int(now[0]*1e9)));node.pose=lambda:(0.,0.,0.,.158)
  with patch.object(ActiveNode,'on_odom',side_effect=lambda msg:setattr(node,'odom',msg)):
   for stamp in (10.,10.4,10.9):
    now[0]=stamp+.05;msg=Odometry();msg.header.stamp.sec=int(stamp);msg.header.stamp.nanosec=int(round((stamp-int(stamp))*1e9));node.on_odom(msg)
  self.assertTrue(node.look_stability.ready());self.assertAlmostEqual(node.look_stability.anchor[0],10.)
  # No image was synthesized, accepted, or marked observed by this callback.
  self.assertFalse(hasattr(node,'goal_observation_stamp'))

 def test_sensor_wait_keeps_zero_motion_and_only_fresh_measured_stability(self):
  import time
  from active_node import ActiveNode
  from scout_active import ScoutActiveNode
  from execution_observer import PoseStability
  from nav_msgs.msg import Odometry
  node=object.__new__(ScoutActiveNode);node.planner=S(cfg=dict(efficiency_fix_enabled=True));node.current=object();node.tracker=S(phase='LOOK');node.look_stability=PoseStability();node.odom=Odometry();node.odom.header.stamp.sec=11;node.odom_wall=time.monotonic();node.get_clock=lambda:S(now=lambda:S(nanoseconds=11_100_000_000));node.settle=(10.,9.9)
  node.look_stability.update(10.,(0,0,0));node.look_stability.update(11.,(0,0,0));commands=[]
  def parent_gate():
   commands.append((0.,0.));node.look_stability.reset();node.settle=None;node.diagnostic='BLOCKED: stale odometry, scan or valid stereo pair'
  with patch.object(ActiveNode,'tick',side_effect=parent_gate):node.tick()
  self.assertEqual(commands,[(0.,0.)]);self.assertTrue(node.look_stability.ready());self.assertEqual(node.settle,(10.,9.9))
  node.odom_wall-=2.
  with patch.object(ActiveNode,'tick',side_effect=parent_gate):node.tick()
  self.assertFalse(node.look_stability.ready());self.assertIsNone(node.settle)

 def test_overall_cruise_reaches_user_limit_and_offaxis_end_has_no_dead_zone(self):
  g=Grid(.1,180);g.log[:]=-3.;safe=g.safe(.4313);path=[g.cell((-3,0)),g.cell((3,0))];t=LookaheadTracker(dict(efficiency_fix_enabled=True,tracking_cruise_speed_m_s=1.2),1.2,1.5);t.begin(0.,True);t.phase='FOLLOW';t.v=1.15
  v,_=t.step_route(g,(*g.world(path[0]),0.),path,safe,True,1.15,0.,.1);self.assertGreater(v,1.0)
  # At the end arc but 0.3m lateral offset, stopping-distance logic must
  # retain positive approach capability rather than parking outside capture.
  t.begin(0.,True);t.phase='FOLLOW';t.progress=6.;t.route_id=path_signature(path);end=g.world(path[-1]);pose=[end[0],end[1]+.3,-math.pi/2]
  v,_=t.step_route(g,pose,path,safe,True,0.,0.,.1)
  self.assertGreater(v,0.);self.assertFalse(t.path_blocked)

 def test_safety_stop_recovery_uses_measured_speed_without_skipping_checks(self):
  g=Grid(.1,180);g.log[:]=-3.;safe=g.safe(.4313);path=[g.cell((-3,0)),g.cell((3,0))];pose=(*g.world(path[0]),0.)
  t=LookaheadTracker(dict(efficiency_fix_enabled=True),1.2,1.5);t.begin(0.,True);t.phase='FOLLOW';t.v=.7;t.stop();self.assertEqual(t.v,0.)
  v,_=t.step_route(g,pose,path,safe,True,.6,0.,.1)
  self.assertGreater(v,.6);self.assertLessEqual(v,.66+1e-9);self.assertTrue(t.diagnostic['rollout_safe'])
  t.stop();safe[path[-1][1],path[-1][0]]=False
  self.assertEqual(t.step_route(g,pose,path,safe,True,.6,0.,.1),(0.,0.));self.assertTrue(t.path_blocked)
  # If the chassis actually stopped, the same 0.6 m/s² ramp starts at zero.
  safe[:]=True;t.begin(0.,True);t.phase='FOLLOW';t.stop();v,_=t.step_route(g,pose,path,safe,True,0.,0.,.1);self.assertLessEqual(v,.06+1e-9)

 def test_current_pose_arrow_uses_same_live_tf_as_robot_model(self):
  from nav_msgs.msg import OccupancyGrid,Odometry
  from bev_debug_node import robot_heading_marker
  grid=OccupancyGrid();odom=Odometry();odom.child_frame_id='base_link';odom.pose.pose.position.x=10.;odom.pose.pose.position.y=-4.;odom.pose.pose.position.z=.158
  marker=robot_heading_marker(grid,odom)
  self.assertEqual(marker.header.frame_id,'base_link');self.assertTrue(marker.frame_locked);self.assertEqual(marker.pose.position.x,0.);self.assertEqual(marker.pose.position.y,0.);self.assertEqual(marker.pose.orientation.w,1.)

if __name__=='__main__':unittest.main()
