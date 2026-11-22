"""One bounded mission-start LOOK sweep; measured progress, no NBV scoring."""
import math
from execution_observer import PoseStability
from navigation_control import wrap


class InitialScan:
    def __init__(self,cfg,max_yaw_rate=1.5):
        self.cfg=dict(cfg);self.enabled=bool(cfg.get('enabled',False));self.angle=math.radians(float(cfg.get('rotation_angle_deg',360.)))
        self.rate=float(cfg.get('angular_velocity',.5));self.timeout=float(cfg.get('timeout_s',20.));self.once=bool(cfg.get('run_once_per_mission',True))
        if self.enabled and (not all(math.isfinite(v) for v in (self.angle,self.rate,self.timeout)) or self.angle==0 or not 0<self.rate<=max_yaw_rate or self.timeout<=0):raise ValueError('invalid initial_scan angle/rate/timeout')
        self.state='WAITING' if self.enabled else 'DISABLED';self.starts=0;self.progress=0.;self.total_absolute_yaw=0.;self.max_drift=0.;self.max_speed=0.;self.max_angular_speed=0.
        self.started=None;self.wait_started=None;self.wall_started=None;self.last_yaw=None;self.last_stamp=None;self.last_progress=None;self.stop_stamp=None;self.finished_at=None;self.reason='waiting for real odometry, TF, scan and thermal';self.samples=[];self.last_sample=-math.inf;self.first_nbv=None;self.stability=PoseStability();self.coverage_before=0.;self.coverage_after=0.;self.targets_before=[];self.targets_after=[];self.terminal_written=False;self.heading_bins=set();self.thermal_frames=0;self.last_thermal_stamp=-math.inf;self.forward_speed=0.;self.lateral_speed=0.
    @property
    def pending(self):return self.enabled and self.state in ('WAITING','ROTATING','SETTLING')
    @property
    def failed(self):return self.state in ('INITIAL_SCAN_PARTIAL','INITIAL_SCAN_FAILED')
    def begin(self,now,wall,stamp,pose,coverage,targets):
        if self.state!='WAITING' or self.starts:return False
        self.starts+=1;self.started=now;self.wall_started=wall;self.origin=list(pose);self.last_yaw=pose[2];self.last_stamp=stamp;self.initial_odom_stamp=stamp;self.last_pose=list(pose);self.last_progress=(now,0.);self.coverage_before=coverage;self.coverage_after=coverage;self.targets_before=list(targets);self.state='ROTATING';self.reason='continuous measured-yaw LOOK sweep';return True
    def observe(self,stamp,pose,speed,omega,now,coverage,targets):
        if self.state not in ('ROTATING','SETTLING'):return
        if not all(math.isfinite(v) for v in (*pose,speed,omega)):
            self.fail(now,'nonfinite measured velocity/pose');return
        if self.last_stamp is not None:
            dt=stamp-self.last_stamp;delta=wrap(pose[2]-self.last_yaw)
            if dt<0 or (dt>0 and abs(delta)>1.5*dt+.1):self.fail(now,'odometry epoch/angular discontinuity');return
            if dt==0:return
            old=self.last_pose;mid=self.last_yaw+delta/2;vx=(pose[0]-old[0])/dt;vy=(pose[1]-old[1])/dt
            self.forward_speed=math.cos(mid)*vx+math.sin(mid)*vy;self.lateral_speed=-math.sin(mid)*vx+math.cos(mid)*vy
            self.progress+=math.copysign(1.,self.angle)*delta;self.total_absolute_yaw+=abs(delta)
        self.last_stamp=stamp;self.last_yaw=pose[2];self.last_pose=list(pose);self.max_drift=max(self.max_drift,math.dist(pose[:2],self.origin[:2]));self.max_speed=max(self.max_speed,abs(speed));self.max_angular_speed=max(self.max_angular_speed,abs(omega));self.coverage_after=coverage;self.targets_after=list(targets)
        if abs(omega)>self.rate+.25:self.fail(now,'unexpected measured angular speed');return
        if self.last_progress and self.progress-self.last_progress[1]>=.04:self.last_progress=(now,self.progress)
        if self.state=='SETTLING':self.stability.update(stamp,pose)
        if now-self.last_sample>=1.:
            self.samples.append(dict(stamp=stamp,elapsed_s=now-self.started,pose=list(pose),measured_speed_m_s=speed,measured_omega_rad_s=omega,forward_speed_m_s=self.forward_speed,lateral_speed_m_s=self.lateral_speed,yaw_rad=float(pose[2]),cumulative_deg=math.degrees(self.progress),coverage_m2=coverage,targets=len(targets),drift_m=self.max_drift));self.last_sample=now
    def monitor(self,now,wall):
        if not self.pending:return
        if self.wait_started is None:self.wait_started=now;self.wait_wall=wall
        start=self.started if self.started is not None else self.wait_started
        wall_start=self.wall_started if self.wall_started is not None else self.wait_wall
        if now-start>self.timeout:self.fail(now,'timeout while '+self.state.lower())
        elif wall-wall_start>max(30.,self.timeout*3):self.fail(now,'wall watchdog: simulation clock/sensors stalled')
        elif self.state=='ROTATING' and self.last_progress and now-self.last_progress[0]>5.:self.fail(now,'rotation made no measured progress for 5 simulation seconds')
    def observe_thermal(self,stamp,camera_yaw,hfov):
        if self.state not in ('ROTATING','SETTLING') or stamp<self.initial_odom_stamp or stamp<=self.last_thermal_stamp:return
        if not all(math.isfinite(v) for v in (stamp,camera_yaw,hfov)) or not 0<hfov<=2*math.pi:return
        self.last_thermal_stamp=stamp;self.thermal_frames+=1
        for i in range(360):
            if abs(wrap(math.radians(i+.5)-camera_yaw))<=hfov/2:self.heading_bins.add(i)

    def stop_rotation(self,now):
        if self.state=='ROTATING' and self.progress>=abs(self.angle):
            self.state='SETTLING';self.stop_stamp=now;self.stability.reset();self.reason='waiting for measured stop and post-stop committed thermal evidence';return True
        return False
    def complete(self,now,pose,speed,omega,committed_pair,barrier_ready):
        if self.state!='SETTLING' or not self.stability.ready() or not self.stability.anchor:return False
        if len(self.heading_bins)<360:return False
        if abs(speed)>=.03 or abs(omega)>=.04 or committed_pair<=self.stability.anchor[0]+.7 or not barrier_ready:return False
        self.state='DONE';self.finished_at=now;self.end_pose=list(pose);self.reason='measured full sweep, stopped, fresh thermal/map commit';return True
    def skip(self,now,evidence,pose,coverage,targets):
        if self.state!='WAITING':return False
        self.state=evidence['decision'];self.reason=evidence['reason'];self.start_geometry=evidence;self.finished_at=now;self.coverage_before=self.coverage_after=coverage;self.targets_before=self.targets_after=list(targets);self.origin=list(pose);self.last_pose=list(pose);return True
    def fail(self,now,reason):
        if self.state in ('DONE','DISABLED') or self.failed:return
        self.state='INITIAL_SCAN_PARTIAL' if self.progress>.02 else 'INITIAL_SCAN_FAILED';self.reason=reason;self.finished_at=now
    def snapshot(self,now):
        return dict(enabled=self.enabled,state=self.state,starts=self.starts,run_once_per_mission=self.once,requested_deg=math.degrees(self.angle),angular_velocity_rad_s=self.rate,timeout_s=self.timeout,valid_thermal_frames=self.thermal_frames,thermal_heading_coverage_deg=len(self.heading_bins),cumulative_deg=math.degrees(self.progress),absolute_yaw_deg=math.degrees(self.total_absolute_yaw),elapsed_s=max(0.,(self.finished_at if self.finished_at is not None else now)-self.started) if self.started is not None else 0.,rotation_elapsed_s=max(0.,(self.stop_stamp if self.stop_stamp is not None else now)-self.started) if self.started is not None else 0.,start_stamp=self.started,stop_stamp=self.stop_stamp,finish_stamp=self.finished_at,start_pose=getattr(self,'origin',None),end_pose=getattr(self,'end_pose',None),coverage_before_m2=self.coverage_before,coverage_after_m2=self.coverage_after,coverage_gain_m2=max(0.,self.coverage_after-self.coverage_before),targets_before=self.targets_before,targets_after=self.targets_after,max_drift_m=self.max_drift,drift_policy='diagnostic only; ongoing collision/rotation clearance remain mandatory',final_net_drift_m=math.dist(getattr(self,'last_pose',self.origin)[:2],self.origin[:2]) if hasattr(self,'origin') else None,max_linear_speed_m_s=self.max_speed,max_angular_speed_rad_s=self.max_angular_speed,reason=self.reason,samples=list(self.samples),first_nbv=self.first_nbv,start_geometry=getattr(self,'start_geometry',None))


def start_geometry(grid,pose,rotation_radius,robot_length):
    """Skip a positively observed long narrow passage; Unknown is no wall."""
    import numpy as np
    occ=grid.occupancy();here=grid.cell(pose);safe=grid.safe(rotation_radius)
    if not grid.inside(here):return dict(decision='WAIT',reason='pose outside measured map')
    max_width=4*robot_length;reach=3*max_width;step=grid.res*.5
    def cast(origin,angle):
        direction=np.array([math.cos(angle),math.sin(angle)])
        for distance in np.arange(step,reach+step,step):
            c=grid.cell(np.asarray(origin[:2])+distance*direction)
            if not grid.inside(c):return float(distance),-1
            value=int(occ[c[1],c[0]])
            if value!=0:return float(distance),value
        return reach,0
    for normal in (pose[2]+i*math.pi/18 for i in range(18)):
        left,lv=cast(pose,normal);right,rv=cast(pose,normal+math.pi);width=left+right
        if lv!=100 or rv!=100 or width>max_width:continue
        axis=normal+math.pi/2;front,_=cast(pose,axis);back,_=cast(pose,axis+math.pi)
        if front+back<3*width or min(front,back)<rotation_radius:continue
        support=True
        for offset in (-robot_length,robot_length):
            center=np.asarray(pose[:2])+offset*np.array([math.cos(axis),math.sin(axis)])
            a,av=cast(center,normal);b,bv=cast(center,normal+math.pi)
            if av!=100 or bv!=100 or abs(a-left)>2*grid.res or abs(b-right)>2*grid.res:support=False;break
        if support:return dict(decision='SKIPPED_NARROW_CORRIDOR',reason='observed long passage with six occupied-wall supports',width_m=width,known_length_m=front+back,axis_yaw=axis,rotation_clear=bool(safe[here[1],here[0]]))
    if safe[here[1],here[0]]:return dict(decision='SCAN',reason='measured swept rotation footprint is Free')
    x,y=here;r=math.ceil(rotation_radius/grid.res)
    patch=occ[max(0,y-r):min(grid.size,y+r+1),max(0,x-r):min(grid.size,x+r+1)]
    if np.any(patch==100):return dict(decision='SKIPPED_UNSAFE_START',reason='occupied support inside required rotation clearance')
    return dict(decision='WAIT',reason='unknown rotation clearance; wait for measured geometry')
