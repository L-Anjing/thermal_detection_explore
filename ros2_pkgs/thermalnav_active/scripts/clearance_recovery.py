"""Bounded rotation out of inflation-only overlap, never out of body collision.

Normal navigation retains its complete inflated rectangle certificate. Recovery
requires a measured-free body plus 2 cm, monotonically decreasing overlap with
all initially conflicting cell squares, and a fully inflated-free destination.
No occupancy, coverage or search-completion data is written.
"""
import math
import numpy as np
from active_core import wrap


def rotation_escape(grid, model, pose, yaw, clearance=.02):
    delta=wrap(yaw-pose[2])
    if not 0<abs(delta)<=math.pi/3 or not model.pose_free(grid,pose,extra=clearance-model.margin):return False
    if not model.pose_free(grid,(*pose[:2],yaw),extra=.01):return False
    radius=model.outer+grid.res
    x0,y0=grid.cell((pose[0]-radius,pose[1]-radius));x1,y1=grid.cell((pose[0]+radius,pose[1]+radius))
    x0=max(0,x0);y0=max(0,y0);x1=min(grid.size-1,x1);y1=min(grid.size-1,y1)
    yy,xx=np.where(~(grid.log[y0:y1+1,x0:x1+1]<=-.8))
    dx=grid.origin+(xx+x0+.5)*grid.res-pose[0];dy=grid.origin+(yy+y0+.5)*grid.res-pose[1]
    def penetration(angle):
        c=math.cos(angle);s=math.sin(angle);h=grid.res/2
        # Four exact separating axes for oriented rectangle vs full cell square.
        gaps=np.maximum.reduce((np.abs(dx)-(model.hx*abs(c)+model.hy*abs(s)+h),
            np.abs(dy)-(model.hx*abs(s)+model.hy*abs(c)+h),
            np.abs(c*dx+s*dy)-(model.hx+h*(abs(c)+abs(s))),
            np.abs(-s*dx+c*dy)-(model.hy+h*(abs(c)+abs(s)))))
        return np.maximum(0.,-gaps)
    previous=penetration(pose[2]);count=max(1,math.ceil(abs(delta)/.005))
    # Extra guard bounds the sweep between samples, including the body corners.
    guard=model.outer*abs(delta)/count+.002
    for i in range(count+1):
        angle=pose[2]+delta*i/count
        if not model.pose_free(grid,(*pose[:2],angle),extra=clearance+guard-model.margin):return False
        depth=penetration(angle)
        if np.any(depth>previous+1e-9):return False
        previous=depth
    return True


def escape_heading(grid,model,pose):
    for angle in np.arange(.08,math.pi/3,.04):
        for sign in (1.,-1.):
            target=pose[2]+sign*float(angle)
            if rotation_escape(grid,model,pose,target):return target
    return None


class ClearanceRecovery:
    def __init__(self):
        self.state='IDLE';self.reason='';self.origin=None;self.target=None;self.started=None;self.attempts=0;self.retry_at=0.

    def step(self,grid,model,pose,speed,omega,now):
        """Return yaw command when owning recovery, None for normal navigation."""
        free=model.pose_free(grid,pose)
        if self.state=='IDLE' and free:
            self.attempts=0;return None
        if self.state in ('BLOCKED','DONE'):
            if free and speed<.03 and abs(omega)<.04:
                self.state='IDLE';self.reason='full inflated clearance restored';return None
            # At startup, Unknown may resolve into measured Free while the
            # inflated corner still overlaps. No motion was attempted yet.
            if self.state=='BLOCKED' and self.attempts==0 and now>=self.retry_at and model.pose_free(grid,pose,extra=.02-model.margin):
                self.state='IDLE'
            else:return 0.
        if not model.pose_free(grid,pose,extra=.02-model.margin):
            self.state='BLOCKED';self.retry_at=now+2.;self.reason='actual body plus 2 cm lacks measured clearance; no automatic escape';return 0.
        if self.state=='IDLE':
            if speed>.025 or abs(omega)>.035:
                self.reason='waiting for measured stop before clearance recovery';return 0.
            self.target=escape_heading(grid,model,pose)
            if self.target is None:
                self.state='BLOCKED';self.retry_at=now+2.;self.reason='no monotonic rotation to full inflated clearance';return 0.
            self.state='ROTATING';self.origin=tuple(pose);self.started=now;self.attempts+=1
        if now-self.started>12. or math.dist(self.origin[:2],pose[:2])>.04 or speed>.06:
            self.state='BLOCKED';self.reason='clearance recovery exceeded bounded time/drift/speed';return 0.
        # Always recertify against this frame's measured map and actual pose.
        if not rotation_escape(grid,model,pose,self.target):
            if model.pose_free(grid,pose,extra=.01):
                self.state='DONE';self.reason='full inflated clearance restored; stopping';return 0.
            self.state='BLOCKED';self.reason='clearance recovery certificate changed';return 0.
        error=wrap(self.target-pose[2])
        if abs(error)<.025 or (free and model.pose_free(grid,pose,extra=.01)):
            self.state='DONE';self.reason='full inflated clearance restored; stopping';return 0.
        # Reaction + braking yaw must fit in the already certified remaining arc.
        accel=.8;reaction=.5;remaining=max(0.,abs(error)-.02)
        limit=max(0.,math.sqrt((accel*reaction)**2+2*accel*remaining)-accel*reaction)
        if abs(omega)*reaction+omega*omega/(2*accel)>abs(error):
            self.reason='braking within certified recovery arc';return 0.
        self.reason='slow rotation away from inflation-only overlap'
        return math.copysign(min(.15,.8*abs(error),limit),error)


def measured_drift_free(grid,model,pose,vx,vy,omega,reaction=.5,extra=.01):
    """Check measured body-frame lateral drift through the stop, not just speed."""
    dt=.025;p=tuple(pose[:3]);speed=math.hypot(vx,vy)
    for i in range(max(1,math.ceil((reaction+speed/.6+abs(omega)/.8)/dt))):
        if i*dt>=reaction:
            scale=max(0.,speed-.6*dt)/speed if speed else 0.
            vx*=scale;vy*=scale;speed=math.hypot(vx,vy)
            omega=math.copysign(max(0.,abs(omega)-.8*dt),omega)
        mid=p[2]+omega*dt/2;c=math.cos(mid);s=math.sin(mid)
        q=(p[0]+(c*vx-s*vy)*dt,p[1]+(s*vx+c*vy)*dt,p[2]+omega*dt)
        guard=speed*dt/2+model.outer*abs(omega)*dt/2+extra
        if not model.pose_free(grid,((p[0]+q[0])/2,(p[1]+q[1])/2,mid),extra=guard):return False
        p=q
    return model.pose_free(grid,p,extra=extra)
