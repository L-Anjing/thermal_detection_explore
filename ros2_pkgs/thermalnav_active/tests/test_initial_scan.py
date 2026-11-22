"""Measured multi-turn initialization, one-shot lifetime and bounded failures."""
import math,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from initial_scan import InitialScan
from navigation_control import wrap


def running(**overrides):
 cfg=dict(enabled=True,rotation_angle_deg=360.,angular_velocity=.5,timeout_s=20.,run_once_per_mission=True);cfg.update(overrides)
 scan=InitialScan(cfg);assert scan.begin(1.,10.,1.,[0.,0.,3.],5.,[]);return scan


def test_accumulates_actual_yaw_across_pi_and_requires_post_stop_evidence():
 scan=running();t=1.;yaw=3.
 for i in range(128):
  t+=.1;yaw+=.05;scan.observe(t,[0.,0.,wrap(yaw)],0.,.5,t,5+i*.2,['T1']);scan.observe_thermal(t,wrap(yaw),math.radians(70))
 assert scan.progress>=2*math.pi;assert scan.starts==1;assert not scan.begin(t,20.,t,[0,0,0],0,[])
 assert scan.stop_rotation(t);assert scan.state=='SETTLING';assert not scan.complete(t,[0,0,wrap(yaw)],0,.0,t,True)
 for _ in range(10):t+=.1;scan.observe(t,[0.,0.,wrap(yaw)],0.,0.,t,40.,['T1','T2'])
 assert not scan.complete(t,[0.,0.,wrap(yaw)],0.,0.,t,False)
 assert scan.complete(t,[0.,0.,wrap(yaw)],0.,0.,t,True);assert scan.state=='DONE';assert not scan.pending
 assert abs(scan.end_pose[2]-wrap(yaw))<1e-9;assert abs(scan.end_pose[2]-3.)>.05
 data=scan.snapshot(t+20);assert data['coverage_gain_m2']==35.;assert len(data['samples'])>5;json.dumps(data)


def test_command_or_normalized_final_yaw_cannot_fake_full_rotation():
 scan=running()
 for i in range(30):scan.observe(1.+i*.1,[0.,0.,3.],0.,.5,1.+i*.1,5.,[])
 assert scan.progress==0.;assert not scan.stop_rotation(4.)
 scan.monitor(7.,17.);assert scan.state=='INITIAL_SCAN_FAILED';assert 'progress' in scan.reason


def test_timeout_partial_keeps_real_progress_and_stops_reinitialization():
 scan=running()
 for i in range(1,20):scan.observe(1.+i*.5,[0.,0.,wrap(3+i*.2)],0.,.4,1.+i*.5,8.,[])
 scan.monitor(22.,32.);assert scan.state=='INITIAL_SCAN_PARTIAL';assert scan.progress<2*math.pi;assert not scan.pending
 assert not scan.begin(22.,32.,22.,[0,0,0],0,[])


def test_wait_timeout_and_wall_clock_stall_are_bounded():
 scan=InitialScan(dict(enabled=True));scan.monitor(0.,1.);scan.monitor(21.,22.);assert scan.state=='INITIAL_SCAN_FAILED'
 scan=running();scan.monitor(2.,80.);assert scan.failed;assert 'wall watchdog' in scan.reason


def test_drift_and_contact_failure_do_not_claim_complete_coverage():
 scan=running();scan.observe(1.1,[.4,0.,-3.2],.3,.5,1.1,8.,[]);assert not scan.failed;assert scan.max_drift>.39
 scan=running();scan.fail(2.,'chassis collision');assert scan.failed;assert scan.snapshot(2.)['cumulative_deg']==0


def test_disabled_feature_is_inert_and_multiple_turns_work():
 scan=InitialScan(dict(enabled=False),max_yaw_rate=.4);scan.monitor(500.,1000.);assert not scan.pending;assert scan.state=='DISABLED'
 scan=running(rotation_angle_deg=720.,timeout_s=40.);t=1.;yaw=3.
 for _ in range(255):t+=.1;yaw+=.05;scan.observe(t,[0,0,wrap(yaw)],0.,.5,t,5.,[])
 assert scan.progress>4*math.pi;assert scan.stop_rotation(t)


def test_adapter_initializes_only_after_parent_freshness_ownership_and_before_plan():
 import ast
 p=Path(__file__).resolve().parents[1]/'scripts/active_node.py';tree=ast.parse(p.read_text());tick=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='tick')
 body=ast.unparse(tick)
 assert body.index('stale odometry')<body.index('self.tick_initial_scan(')<body.index('self.planner.plan(')
 assert body.index('multiple cmd_vel publishers')<body.index('self.tick_initial_scan(')
 assert 'self.initial_scan.pending' in body


def test_contact_while_waiting_stops_before_first_rotation_command():
 from types import SimpleNamespace as S
 from scout_active import ScoutActiveNode
 calls=[];node=S(initial_scan=InitialScan(dict(enabled=True)),enabled=True,execution_now=lambda:2.,velocity=lambda *args:calls.append(args),write_initial_scan=lambda:None)
 ScoutActiveNode.on_initial_contacts(node,S(contacts=[object()]))
 assert not node.enabled;assert node.initial_scan.state=='INITIAL_SCAN_FAILED';assert calls==[()]


def test_safe_rotation_drift_is_diagnostic_and_never_forces_return_to_start():
 scan=running();t=1.;yaw=3.
 for _ in range(128):t+=.1;yaw+=.05;scan.observe(t,[.25,0.,wrap(yaw)],0.,.5,t,20.,[]);scan.observe_thermal(t,wrap(yaw),math.radians(70))
 assert not scan.failed;assert scan.stop_rotation(t)
 for _ in range(10):t+=.1;scan.observe(t,[.25,0.,wrap(yaw)],0.,0.,t,20.,[])
 assert scan.complete(t,[.25,0.,wrap(yaw)],0.,0.,t,True)
 assert scan.state=='DONE'
 assert scan.snapshot(t)['final_net_drift_m']==.25


def test_corridor_is_skipped_once_but_open_space_runs_scan():
 import numpy as np
 from active_core import Grid
 from initial_scan import start_geometry
 g=Grid(.1,120);g.log[:]=3.;g.log[8:112,53:67]=-3.;e=start_geometry(g,(0.,0.,0.),.43,.62)
 assert e['decision']=='SKIPPED_NARROW_CORRIDOR';assert e['known_length_m']>=3*e['width_m']
 scan=InitialScan(dict(enabled=True));assert scan.skip(1.,e,[0.,0.,0.],5.,[]);assert not scan.pending;assert scan.starts==0
 assert not scan.begin(2.,2.,2.,[0,0,0],5.,[])
 g.log[8:112,8:112]=-3.;assert start_geometry(g,(0.,0.,0.),.43,.62)['decision']=='SCAN'


def test_unknown_is_not_invented_as_corridor_walls():
 from active_core import Grid
 from initial_scan import start_geometry
 g=Grid(.1,120);g.log[:]=0.;g.log[50:70,50:70]=-3.
 assert start_geometry(g,(0.,0.,0.),.43,.62)['decision']=='SCAN'
 g.log[:]=0.;assert start_geometry(g,(0.,0.,0.),.43,.62)['decision']=='WAIT'


def test_full_measured_yaw_without_real_frame_headings_is_not_complete():
 scan=running();t=1.;yaw=3.
 for _ in range(128):t+=.1;yaw+=.05;scan.observe(t,[0.,0.,wrap(yaw)],0.,.5,t,20.,[])
 scan.observe_thermal(t,wrap(yaw),math.radians(70));assert scan.stop_rotation(t)
 for _ in range(10):t+=.1;scan.observe(t,[0.,0.,wrap(yaw)],0.,0.,t,20.,[])
 assert not scan.complete(t,[0.,0.,wrap(yaw)],0.,0.,t,True)
 assert scan.snapshot(t)['thermal_heading_coverage_deg']==70


def test_body_lateral_orbit_is_separate_from_forward_velocity_feedback():
 scan=running(angular_velocity=1.0);t=1.;yaw=3.;radius=.1
 scan.origin=[-radius*math.cos(yaw),-radius*math.sin(yaw),yaw]
 scan.last_pose=list(scan.origin)
 for _ in range(20):
  t+=.02;yaw+=.02
  scan.observe(t,[-radius*math.cos(yaw),-radius*math.sin(yaw),wrap(yaw)],.1,1.,t,20.,[])
 # Rotation around a forward pivot produces side velocity, not forward motion.
 assert not scan.failed;assert abs(scan.forward_speed)<1e-5;assert abs(scan.lateral_speed)>.09
