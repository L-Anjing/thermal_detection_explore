"""Forward-only path execution. No map, planner, bridge or gait mutation."""
import math


def wrap(a):return (a+math.pi)%(2*math.pi)-math.pi

def limited(value,previous,step):return max(previous-step,min(previous+step,value))


class ForwardTracker:
    def __init__(self,max_speed=.35,max_yaw_rate=.4):
        self.max_speed=max_speed;self.max_yaw_rate=max_yaw_rate
        self.phase='IDLE';self.move_yaw=None;self.observe_yaw=None
        self.v=0.;self.w=0.;self.integral=0.;self.blocked_phase='ALIGN'

    def begin(self,observe_yaw,has_path):
        self.observe_yaw=observe_yaw;self.phase='ALIGN' if has_path else 'FINAL_ALIGN'
        self.move_yaw=None;self.v=0.;self.w=0.;self.integral=0.

    def stop(self):self.v=0.;self.w=0.

    def step(self,pose,target,rotation_clear,body_speed=0.,dt=.1):
        dt=max(.02,min(.2,dt));x,y,yaw=pose[:3]
        if target is not None:
            self.move_yaw=math.atan2(target[1]-y,target[0]-x)
            error=wrap(self.move_yaw-yaw)
            if self.phase in ('FINAL_ALIGN','LOOK'):self.phase='ALIGN'
            if self.phase=='FOLLOW' and abs(error)>.5:self.phase='ALIGN';self.integral=0.
        else:
            error=wrap(self.observe_yaw-yaw)
            if self.phase in ('ALIGN','FOLLOW'):self.phase='FINAL_ALIGN';self.integral=0.
            if self.phase=='LOOK' and abs(error)>.10:self.phase='FINAL_ALIGN'
        if self.phase=='BLOCKED':
            self.phase=self.blocked_phase
        tolerance=.18 if target is not None else .08
        if self.phase in ('ALIGN','FINAL_ALIGN'):
            self.v=0.
            if abs(error)<=tolerance:
                self.phase='FOLLOW' if target is not None else 'LOOK'
                self.w=0.;self.integral=0.;return 0.,0.
            if not rotation_clear:
                self.blocked_phase=self.phase;self.phase='BLOCKED';self.stop();return 0.,0.
            # Do not combine deceleration drift with a newly requested spin.
            if abs(body_speed)>.07:self.w=0.;return 0.,0.
            if abs(error)<.5:self.integral=max(-1.5,min(1.5,self.integral+dt*error))
            else:self.integral=0.
            desired=max(-self.max_yaw_rate,min(self.max_yaw_rate,1.2*error+.2*self.integral))
            self.w=limited(desired,self.w,.8*dt);return 0.,self.w
        if self.phase=='FOLLOW':
            distance=math.hypot(target[0]-x,target[1]-y)
            desired=min(self.max_speed,max(.22,.5*distance))*max(0.,math.cos(error))
            self.v=limited(desired,self.v,.6*dt)
            self.w=limited(max(-self.max_yaw_rate,min(self.max_yaw_rate,error)),self.w,.8*dt)
            return self.v,self.w
        self.stop();return 0.,0.
