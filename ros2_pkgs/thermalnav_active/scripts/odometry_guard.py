"""Timestamp-aware odometry continuity at the SCOUT sensor boundary.

Callback scheduling gaps are not pose resets. Impossible motion, conflicting
same-stamp poses, invalid data and actual simulation-clock resets still stop
navigation before the suspect pose can enter mapping or distance accounting.
"""
import math
from active_core import wrap


def message_pose(message):
    p=message.pose.pose.position;q=message.pose.pose.orientation
    twist=message.twist.twist
    values=(p.x,p.y,p.z,q.x,q.y,q.z,q.w,twist.linear.x,twist.linear.y,twist.linear.z,twist.angular.x,twist.angular.y,twist.angular.z)
    if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite odometry pose')
    norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
    if not .99<=norm<=1.01:raise ValueError('invalid odometry quaternion')
    return (p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),p.z)


def continuity(previous_pose,previous_stamp,pose,stamp,ros_now,max_speed,max_yaw_rate):
    dt=stamp-previous_stamp;distance=math.dist(previous_pose[:2],pose[:2]);angle=abs(wrap(pose[2]-previous_pose[2]))
    # Small measured base-point skid motion is allowed in addition to forward
    # speed. The tolerance is per message pair, never multiplied by wall time.
    translation_limit=.08+(max_speed+.15)*max(0.,dt)
    rotation_limit=.10+max_yaw_rate*max(0.,dt)
    result=dict(previous_stamp=previous_stamp,stamp=stamp,dt_s=dt,step_m=distance,
        turn_rad=angle,max_step_m=translation_limit,max_turn_rad=rotation_limit,
        previous_pose=list(previous_pose),pose=list(pose))
    if dt<0:
        kind='clock_reset' if ros_now<previous_stamp-.1 else 'out_of_order'
    elif dt==0:
        kind='duplicate' if distance<=.02 and angle<=.02 else 'conflicting_stamp'
    elif distance>translation_limit or angle>rotation_limit:
        kind='impossible_motion'
    else:kind='gap' if dt>.25 else 'continuous'
    result.update(kind=kind,accept=kind in ('continuous','gap'),fault=kind in ('clock_reset','conflicting_stamp','impossible_motion'))
    return result
