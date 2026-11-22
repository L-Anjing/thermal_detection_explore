"""Read-only LOOK stability diagnostics and explicit execution time domain."""
import math

class PoseStability:
    # Reuse existing arrival-refinement drift bounds, with the existing .7s
    # observation duration. Distinct odometry timestamps, not callback counts.
    def __init__(self):self.reset()
    def reset(self):self.anchor=None;self.stamp=None;self.reason='not_in_look'
    def update(self,stamp,pose):
        if self.stamp is not None and stamp<self.stamp:self.reset()
        if self.stamp is not None and stamp==self.stamp:return
        self.stamp=stamp
        if self.anchor is None:self.anchor=(stamp,tuple(pose));self.reason='waiting_measured_stability';return
        _,old=self.anchor
        yaw=abs(math.atan2(math.sin(pose[2]-old[2]),math.cos(pose[2]-old[2])))
        if math.dist(pose[:2],old[:2])>.02 or yaw>.02:
            self.anchor=(stamp,tuple(pose));self.reason='measured_pose_drift'
        elif self.ready():self.reason='stable_waiting_post_stability_frame'
    def ready(self):return bool(self.anchor and self.stamp-self.anchor[0]>=.7)
    def diagnostic(self):return dict(reason=self.reason,anchor_stamp=None if self.anchor is None else self.anchor[0],odom_stamp=self.stamp,stable_s=0. if self.anchor is None else self.stamp-self.anchor[0],ready=self.ready())


def execution_time(mode,wall,simulation):
    if mode not in ('wall','simulation'):raise ValueError('execution_clock must be wall or simulation')
    return simulation if mode=='simulation' else wall
