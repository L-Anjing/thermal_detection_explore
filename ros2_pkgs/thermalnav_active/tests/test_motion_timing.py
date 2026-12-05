import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from types import SimpleNamespace as S
from collections import deque
import numpy as np
from motion_timing import motion_camera_stamp,valid_camera_input,control_dt
from active_visualization import overlay_marker
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from rclpy.serialization import serialize_message
from builtin_interfaces.msg import Time as Stamp

def image(t,frame):
 return S(width=4,height=3,header=S(frame_id=frame,stamp=Stamp(sec=int(t),nanosec=int(round((t-int(t))*1e9)))))
def node(stereo=False):
 frames=['left','right'] if stereo else ['mono'];images={i:deque([image(10.5,f)]) for i,f in enumerate(frames)}
 return S(images=images,infos={i:S(width=4,height=3,header=S(frame_id=f),k=[10.,0.,2.,0.,10.,1.,0.,0.,1.]) for i,f in enumerate(frames)},monocular=not stereo,tf=S(can_transform=lambda *a:True),frame='odom',body='base')

def test_fresh_input_and_geometry_do_not_require_a_delayed_coverage_commit():
 n=S(command_lease=True,last_pair=8.,last_thermal_input=10.5,grid=S(last_scan=10.0))
 assert motion_camera_stamp(n,10.6)==10.5
 assert n.last_pair==8. # Liveness never advances observation/LOOK evidence.
 for field,value in [('last_thermal_input',9.59),('last_thermal_input',11.61)]:
  old=getattr(n,field);setattr(n,field,value);assert not math.isfinite(motion_camera_stamp(n,10.6));setattr(n,field,old)
 n.last_thermal_input=10.61;n.grid.last_scan=10.62;assert motion_camera_stamp(n,10.6)==10.61 # /clock callback lag
 n.grid.last_scan=9.59;assert not math.isfinite(motion_camera_stamp(n,10.6))
 n.command_lease=False;assert motion_camera_stamp(n,10.6)==8.

def test_live_input_requires_sync_calibration_and_both_measured_transforms():
 n=node(True);assert valid_camera_input(n)==10.5
 n.images[1]=deque([image(10.54,'right')]);assert valid_camera_input(n) is None
 n=node();n.infos[0].k[0]=float('nan');assert valid_camera_input(n) is None
 n=node();n.tf.can_transform=lambda parent,*_:parent!='base';assert valid_camera_input(n) is None
 n=node();n.images[0][0].width=5;assert valid_camera_input(n) is None

def test_wall_control_uses_physics_elapsed_time_without_minimum_acceleration():
 assert control_dt(None,10.)==0.
 assert control_dt(10.,10.)==0.
 assert control_dt(10.,9.)==0.
 assert abs(control_dt(10.,10.06)-.06)<1e-12
 assert control_dt(10.,11.)==.2
 from navigation_control import ForwardTracker
 t=ForwardTracker(1.2,1.5);t.phase='FOLLOW';t.step((0.,0.,0.),(10.,0.),True,0.,dt=0.)
 assert t.v==0.

def test_overlay_reuses_immutable_geometry_but_copies_mutated_metadata():
 m=Marker();m.points=[Point(x=1.,y=2.,z=3.)];m.scale.x=1.;m.color.r=.5
 before=serialize_message(m);copy=overlay_marker(m)
 assert serialize_message(copy)==before
 assert copy.points is m.points
 copy.scale.x=.2;copy.color.r=.9;copy.lifetime.sec=3
 assert serialize_message(m)==before


def test_physics_step_origin_is_the_last_published_command_header():
 from active_node import ActiveNode
 from rclpy.time import Time
 sent=[]
 n=S(command_lease=True,odom=None,get_clock=lambda:S(now=lambda:Time(seconds=10.25)),cmd=S(publish=sent.append))
 ActiveNode.velocity(n,.4,.1)
 assert n.last_command_ros==10.25
 assert sent[0].header.stamp.sec==10 and sent[0].header.stamp.nanosec==250000000
 assert abs(control_dt(n.last_command_ros,10.30)-.05)<1e-12


def test_cached_grid_points_preserve_geometry_order_and_invalidate_transform():
 from active_visualization import cached_cell_points
 from active_core import Grid
 visual=S(point=lambda x,y,z:Point(x=float(x),y=float(y),z=float(z)));grid=Grid(.2,20)
 cells=[(2,3),(4,5)];points=cached_cell_points(visual,grid,'observed_history',iter(cells),.08)
 expected=[Point(x=float(grid.world(c)[0]),y=float(grid.world(c)[1]),z=.08) for c in cells]
 assert [serialize_message(p) for p in points]==[serialize_message(p) for p in expected]
 again=cached_cell_points(visual,grid,'observed_history',list(reversed(cells)),.08)
 assert again[0] is points[1] and again[1] is points[0]
 grid.origin-=1.;shifted=cached_cell_points(visual,grid,'observed_history',cells,.08)
 assert shifted[0] is not points[0] and shifted[0].x==points[0].x-1.
 assert points[0].z==.08


def test_humble_executor_checks_control_between_queued_slow_callbacks():
 import time,rclpy
 from rclpy.clock import Clock,ClockType
 from rclpy.executors import SingleThreadedExecutor
 from control_executor import ControlPriorityExecutor
 def measure(prioritized):
  rclpy.init(args=[]);n=rclpy.create_node('isolated_control_priority_test');clock=Clock(clock_type=ClockType.STEADY_TIME);calls=[]
  for delay in (.10,.07,.08):n.create_timer(1.,lambda d=delay:time.sleep(d),clock=clock)
  n.control=n.create_timer(.1,lambda:calls.append(time.perf_counter()),clock=clock)
  executor=ControlPriorityExecutor(n) if prioritized else SingleThreadedExecutor();executor.add_node(n)
  try:
   end=time.perf_counter()+2.4
   while time.perf_counter()<end:executor.spin_once(timeout_sec=.02)
   return np.diff(calls),getattr(n,'control_priority_dispatches',0)
  finally:executor.shutdown();n.destroy_node();rclpy.try_shutdown()
 ordinary,_=measure(False);priority,dispatches=measure(True)
 assert len(priority)>12 and dispatches>0
 assert max(ordinary)>.30
 assert max(priority)<.28,(max(ordinary),max(priority))
