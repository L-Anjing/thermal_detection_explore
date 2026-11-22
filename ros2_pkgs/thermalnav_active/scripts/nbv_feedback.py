"""Passive execution timing and a bounded, success-only LOOK cost model.

These observers never command motion, accept an image, or change a timeout.
All times use the planner's clock (simulation time when use_sim_time is set).
"""
import math
from collections import deque


def continuous_gain(area,scale):
    if not math.isfinite(area) or not math.isfinite(scale) or area<0. or scale<=0.:
        raise ValueError('finite nonnegative gain and positive scale required')
    # Equivalent to area/(area+scale), without overflow at large finite inputs.
    if area>scale:return 1./(1.+scale/area)
    ratio=area/scale
    return ratio/(1.+ratio)


class ExecutionTiming:
    def __init__(self,now,action):
        self.start=self.last=now;self.action=action
        self.bucket='alignment_s';self.phase='FINAL_ALIGN' if action=='LOOK' else 'ALIGN'
        self.totals={k:0. for k in ('alignment_s','stable_wait_s','frame_wait_s','translation_s','blocked_s','sensor_wait_s','ready_s','other_s')}
        self.valid_new_frame=False;self.first_frame_s=None;self.settled=False
        self.position_error=None;self.yaw_error=None;self.pose=None;self.transitions=[]

    def observe(self,now,phase,settled=False,valid_new_frame=False,position_error=None,yaw_error=None,pose=None):
        self.totals[self.bucket]+=max(0.,now-self.last);self.last=now
        if phase!=self.phase:
            self.transitions.append(dict(at_s=now-self.start,phase=phase));self.transitions=self.transitions[-32:]
        self.phase=phase;self.settled=bool(settled)
        self.valid_new_frame |= bool(valid_new_frame)
        if valid_new_frame and self.first_frame_s is None:self.first_frame_s=now-self.start
        self.position_error=position_error;self.yaw_error=yaw_error;self.pose=None if pose is None else list(pose)
        if phase in ('ALIGN','FINAL_ALIGN'):self.bucket='alignment_s'
        elif phase=='LOOK':self.bucket='stable_wait_s' if not settled else 'frame_wait_s' if not valid_new_frame else 'ready_s'
        elif phase in ('FOLLOW','BRAKE'):self.bucket='translation_s'
        elif phase=='BLOCKED':self.bucket='blocked_s'
        elif phase=='SENSOR_WAIT':self.bucket='sensor_wait_s'
        else:self.bucket='other_s'

    def snapshot(self,now,success=False,reason='',censored=False):
        totals=dict(self.totals);totals[self.bucket]+=max(0.,now-self.last)
        timeout='timeout' in reason
        if success:cause='completed'
        elif censored:cause='run_ended'
        elif self.phase=='SENSOR_WAIT' or reason.startswith('sensor timeout'):cause='sensor_data_wait'
        elif timeout and self.position_error is not None and self.position_error>.35:cause='position_not_reached'
        elif timeout and self.yaw_error is not None and abs(self.yaw_error)>.12:cause='rotation_alignment_not_reached'
        elif timeout and not self.valid_new_frame:cause='valid_frame_wait'
        elif timeout and not self.settled:cause='stability_wait'
        elif timeout:cause='completion_dispatch_wait'
        else:cause=reason
        return dict(total_s=max(0.,now-self.start),**totals,phase=self.phase,valid_new_frame=self.valid_new_frame,first_valid_frame_s=self.first_frame_s,last_position_error_m=self.position_error,last_yaw_error_rad=self.yaw_error,actual_pose=self.pose,success=bool(success),timed_out=timeout,censored=bool(censored),cause=cause,transitions=list(self.transitions))


class LookTimeModel:
    def __init__(self,cfg,yaw_rate):
        self.cfg=cfg;self.nominal_rate=1./yaw_rate
        if cfg.get('look_time_window',12)<1 or not 0.<cfg.get('look_time_ema_alpha',.35)<=1. or cfg.get('look_failure_prior_successes',3.)<=0.:
            raise ValueError('positive LOOK window/prior and EMA alpha in (0,1] required')
        self.samples=deque(maxlen=cfg.get('look_time_window',12))
        self.outcomes=deque(maxlen=cfg.get('look_time_window',12)*2)

    def update(self,angle,timing,success,reason):
        if timing.get('censored') or reason in ('user stop','manual goal override') or reason.startswith('candidate invalidated:'):return
        if timing.get('timed_out'):success=False
        elapsed=timing.get('total_s',0.)
        if not math.isfinite(elapsed) or elapsed<=0:return
        if success and not timing.get('valid_new_frame'):return
        self.outcomes.append(dict(success=bool(success),timed_out=timing.get('timed_out',False),elapsed=elapsed,cause=timing.get('cause')))
        # A timeout is a right-censored failure, never a normal completion.
        if not success or timing.get('timed_out'):return
        alignment=timing.get('alignment_s',0.)+timing.get('translation_s',0.)+timing.get('blocked_s',0.)
        self.samples.append(dict(angle=abs(angle),alignment_s=alignment,overhead_s=max(0.,elapsed-alignment)))

    def predict(self,angle):
        rate=self.nominal_rate;overhead=self.cfg.get('look_time_prior_overhead_s',1.)
        alpha=self.cfg.get('look_time_ema_alpha',.35)
        for sample in self.samples:
            measured=sample['alignment_s']/max(self.cfg.get('look_time_min_angle_rad',.35),sample['angle'])
            measured=max(self.nominal_rate,min(self.cfg.get('look_time_max_s_per_rad',45.),measured))
            rate=(1-alpha)*rate+alpha*measured
            overhead=(1-alpha)*overhead+alpha*sample['overhead_s']
        normal=max(.7,abs(angle)*rate+overhead)
        failed=[r for r in self.outcomes if not r['success']]
        probability=len(failed)/(self.cfg.get('look_failure_prior_successes',3.)+len(self.outcomes))
        failure_cost=sum(r['elapsed'] for r in failed)/len(failed) if failed else normal
        # Risk-adjusted opportunity cost: normal completion plus a separate
        # expected wasted-attempt surcharge. Failures do not lower time cost.
        expected=normal+probability*failure_cost
        timeouts=sum(r['timed_out'] for r in self.outcomes)
        return dict(success_seconds=normal,expected_seconds=expected,seconds_per_radian=rate,overhead_seconds=overhead,failure_probability=probability,timeout_probability=timeouts/(self.cfg.get('look_failure_prior_successes',3.)+len(self.outcomes)),failure_cost_seconds=failure_cost,success_samples=len(self.samples),failure_samples=len(failed),timeout_samples=timeouts)
