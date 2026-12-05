"""Dropped callback / real jump regressions at the actual SCOUT odom boundary."""
import math,sys,time
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from odometry_guard import continuity


def test_reported_move_over_one_meter_is_valid_across_callback_gap():
    before=(-3.830659527673411,-2.7573622218161637,-2.4526981270479875,.15656)
    after=(-4.642595886535168,-3.431922539447335,-2.4472324336150395,.15656)
    event=continuity(before,152.48,after,153.44,153.457,1.2,1.5)
    assert event['step_m']>1.;assert event['kind']=='gap';assert event['accept'];assert not event['fault']
    # Same displacement within one 50 Hz frame remains an actual fault.
    event=continuity(before,153.42,after,153.44,153.457,1.2,1.5)
    assert event['fault'];assert event['kind']=='impossible_motion'


def test_clock_reset_out_of_order_duplicates_and_angular_bounds():
    p=(0.,0.,0.,.15)
    assert continuity(p,10.,p,9.98,10.1,1.2,1.5)['kind']=='out_of_order'
    assert continuity(p,10.,p,.1,.12,1.2,1.5)['kind']=='clock_reset'
    assert continuity(p,10.,p,10.,10.1,1.2,1.5)['kind']=='duplicate'
    assert continuity(p,10.,(.5,0.,0.,.15),10.,10.1,1.2,1.5)['kind']=='conflicting_stamp'
    assert continuity(p,10.,(0.,0.,math.pi,.15),10.02,10.1,1.2,1.5)['fault']
    assert continuity((0.,0.,math.pi-.01,.15),10.,(0.,0.,-math.pi+.01,.15),10.02,10.1,1.2,1.5)['accept']


def node_and_message():
    from scout_active import ScoutActiveNode
    from nav_msgs.msg import Odometry
    node=object.__new__(ScoutActiveNode);node.frame='odom';node.odometry_source='gazebo_model_pose_3d'
    node.odom=None;node.enabled=node.healthy=True;node.max_speed=1.2;node.max_yaw_rate=1.5
    node.distance=0.;node.last_pose=None;node.robot={'odom_topic':'/odom'};node.count_publishers=lambda topic:1
    node.nbv_action_log='';node.planner=S(state='',reason='');now=[10.]
    node.get_clock=lambda:S(now=lambda:S(nanoseconds=int(now[0]*1e9)))
    faults=[]
    node.abort=lambda reason:faults.append(reason)
    def message(stamp,x=0.,yaw=0.):
        m=Odometry();m.header.frame_id='odom';m.header.stamp.sec=int(stamp);m.header.stamp.nanosec=int(round((stamp-int(stamp))*1e9))
        m.pose.pose.position.x=x;m.pose.pose.orientation.w=math.cos(yaw/2);m.pose.pose.orientation.z=math.sin(yaw/2)
        return m
    return node,now,faults,message


def test_node_gap_keeps_enabled_and_distance_without_parent_fixed_meter_check():
    node,now,faults,message=node_and_message()
    node.on_odom(message(10.));now[0]=11.02;node.on_odom(message(11.,1.1))
    assert node.enabled and node.healthy;assert node.distance==pytest.approx(1.1)
    assert not faults;assert node.odometry_diagnostic['kind']=='gap'
    assert node.odometry_diagnostic['dt_s']==pytest.approx(1.)


def test_node_rejects_real_jump_before_pose_distance_and_map_can_change():
    node,now,faults,message=node_and_message()
    original=message(10.);node.on_odom(original);now[0]=10.04
    node.on_odom(message(10.02,1.1))
    assert not node.enabled and not node.healthy;assert node.odom is original
    assert node.distance==0.;assert node.planner.state=='ODOMETRY_FAULT'
    assert 'impossible_motion' in faults[-1];assert 'FAST-LIO' not in faults[-1]
    node.on_odom(message(10.04,.01))
    assert node.odom is original;assert len(faults)==1 # Sticky quarantine, no repeated fault spam.


def test_late_frame_is_ignored_without_poisoning_current_epoch_or_pose():
    node,now,faults,message=node_and_message();original=message(10.)
    node.on_odom(original);node.on_odom(message(9.98,1.5))
    assert node.odom is original;assert node.enabled and node.healthy;assert not faults
    now[0]=.12;node.on_odom(message(.1))
    assert node.odom is original;assert not node.enabled;assert 'clock_reset' in faults[-1]


def test_duplicate_publishers_and_nonfinite_pose_stop_before_acceptance():
    node,now,faults,message=node_and_message();node.count_publishers=lambda topic:2
    node.on_odom(message(10.));assert node.odom is None;assert not node.enabled
    assert 'multiple_publishers' in faults[-1]
    node,now,faults,message=node_and_message();node.on_odom(message(10.,float('nan')))
    assert node.odom is None;assert not node.enabled;assert 'invalid_pose' in faults[-1]
