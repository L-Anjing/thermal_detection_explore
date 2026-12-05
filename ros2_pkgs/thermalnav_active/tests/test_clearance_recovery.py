"""Real corner-overlap stall plus physical-body and sensor-stop regressions."""
import math,sys
from pathlib import Path
import numpy as np,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from clearance_recovery import ClearanceRecovery,escape_heading,rotation_escape,measured_drift_free
from footprint_collision import RectFootprint
from test_footprint_collision import fixture,obstacle


def real_stall():
    f=np.load(Path(__file__).parent/'data/inflation_corner_stall_real_bev.npz')
    g=Grid(float(f['resolution']),len(f['occ']));g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.))
    robot=yaml.safe_load((Path(__file__).resolve().parents[3]/'config/robot_scout_mini.yaml').read_text())['robot']
    return g,RectFootprint(robot),list(f['pose'])


def test_real_stall_recovers_to_full_margin_without_changing_maps_or_coverage():
    g,m,p=real_stall();before=g.log.copy();assert not m.pose_free(g,p)
    assert m.pose_free(g,p,extra=.02-m.margin)
    target=escape_heading(g,m,p);assert target is not None
    assert rotation_escape(g,m,p,target)
    r=ClearanceRecovery();now=0.;omega=0.
    for _ in range(160):
        command=r.step(g,m,p,0.,omega,now)
        if command is None:break
        assert r.state!='BLOCKED',r.reason
        if command:
            assert abs(command)<=.15;assert rotation_escape(g,m,p,r.target)
        # Measured angular acceleration and small skid drift, not a yaw teleport.
        omega+=max(-.08,min(.08,command-omega));p[2]+=omega*.1
        p[0]+=.01*abs(omega)*.1
        assert m.pose_free(g,p,extra=.02-m.margin)
        now+=.1
    assert command is None;assert m.pose_free(g,p);assert r.attempts==1
    np.testing.assert_array_equal(before,g.log);assert not g.covered.any()


def test_actual_body_collision_unknown_and_worsening_rotation_stay_stopped():
    for value in (3.,0.,float('nan')):
        g,m=fixture();obstacle(g,.15,.15,value);r=ClearanceRecovery()
        assert r.step(g,m,(0.,0.,0.),0.,0.,0.)==0.;assert r.state=='BLOCKED'
    g,m,p=real_stall()
    assert not rotation_escape(g,m,p,p[2]+.5)
    assert not rotation_escape(g,m,p,p[2]+math.pi)


def test_recovery_waits_for_stop_and_rechecks_new_obstacles_and_timeout():
    g,m,p=real_stall();r=ClearanceRecovery()
    assert r.step(g,m,p,.1,.1,0.)==0.;assert r.state=='IDLE';assert r.attempts==0
    assert r.step(g,m,p,0.,0.,1.)!=0.
    assert r.step(g,m,p,0.,0.,14.)==0.;assert r.state=='BLOCKED'
    r=ClearanceRecovery();assert r.step(g,m,p,0.,0.,0.)!=0.
    c=g.cell(p);g.log[c[1],c[0]]=3.
    assert r.step(g,m,p,0.,0.,.1)==0.;assert r.state=='BLOCKED'


def test_measured_lateral_drift_is_not_projected_onto_forward_axis():
    g,m=fixture(.025);obstacle(g,0.,.45)
    assert m.pose_free(g,(0.,0.,0.))
    assert m.rollout_free(g,(0.,0.,0.),0.,0.,.3,0.)
    assert not measured_drift_free(g,m,(0.,0.,0.),0.,.3,0.)


def test_unknown_at_start_can_resolve_into_real_measured_clearance():
    g,m,p=real_stall();c=g.cell(p);original=float(g.log[c[1],c[0]])
    g.log[c[1],c[0]]=0.;r=ClearanceRecovery()
    assert r.step(g,m,p,0.,0.,0.)==0.;assert r.attempts==0
    g.log[c[1],c[0]]=original
    assert r.step(g,m,p,0.,0.,3.)!=0.;assert r.state=='ROTATING'


def test_node_recovery_keeps_freshness_owner_gate_and_waits_new_map_after_stop():
    import time
    from types import SimpleNamespace as S
    from unittest.mock import patch
    from active_node import ActiveNode
    from scout_active import ScoutActiveNode
    from nav_msgs.msg import Odometry
    g,m,p=real_stall();g.footprint=m;node=object.__new__(ScoutActiveNode)
    node.clearance_recovery=ClearanceRecovery();node.grid=g;node.current=None
    node.autonomous=node.enabled=node.healthy=True;node.initial_scan=S(pending=False)
    node.odom=Odometry();node.odom.header.stamp.sec=11;node.odom.pose.pose.orientation.w=1.
    node.odom_wall=node.scan_wall=time.monotonic();node.last_pair=11.
    node.get_clock=lambda:S(now=lambda:S(nanoseconds=11_100_000_000));node.execution_now=lambda:11.1
    node.cmd_topic='/cmd_vel';node.count_publishers=lambda topic:1;node.pose=lambda:p
    node.tracker=S(phase='IDLE');node.planner=S(state='',reason='');node.nbv_action_log=''
    commands=[];arms=[];node.observation_barrier=S(arm=lambda *a,**kw:arms.append((a,kw)))
    with patch.object(ActiveNode,'velocity',side_effect=lambda v,w:commands.append((v,w))):
        assert node.tick_clearance_recovery();assert commands[-1][0]==0.;assert 0<abs(commands[-1][1])<=.15
        count=len(commands);node.odom_wall-=2.
        assert not node.tick_clearance_recovery();assert len(commands)==count
        node.odom_wall=time.monotonic();node.count_publishers=lambda topic:2
        assert not node.tick_clearance_recovery();assert len(commands)==count
        node.count_publishers=lambda topic:1
        p[2]=node.clearance_recovery.target
        assert node.tick_clearance_recovery();assert commands[-1]==(0.,0.)
        assert not node.tick_clearance_recovery();assert arms[-1][1]['require_new']
    assert not g.covered.any()
