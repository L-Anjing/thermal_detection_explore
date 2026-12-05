"""Opt-in checked corner rounding and forward lookahead over ONE canonical route.

Coordinates are continuous BEV cell indices: integers are original cell centers.
The original A*, inflated Free mask, forward-only FSM and command limits remain
the baseline. Physical footprint reaction/braking sweeps retain Occupied/Unknown rejection.
"""
import hashlib
import math
import numpy as np
from active_core import line_safe
from navigation_control import ForwardTracker, limited, wrap


def segment_cells(a,b):
    """Exact grid traversal of a continuous segment, with corner supercover."""
    p=np.asarray(a,float)+.5;q=np.asarray(b,float)+.5
    if not np.isfinite(p).all() or not np.isfinite(q).all():return []
    cell=np.floor(p).astype(int);end=np.floor(q).astype(int);delta=q-p
    step=np.sign(delta).astype(int);stride=np.full(2,np.inf);cross=np.full(2,np.inf)
    for axis in range(2):
        if step[axis]:
            stride[axis]=1./abs(delta[axis])
            cross[axis]=((cell[axis]+1-p[axis]) if step[axis]>0 else (p[axis]-cell[axis]))/abs(delta[axis])
    result=[]
    def append(c):
        value=tuple(map(int,c))
        if not result or result[-1]!=value:result.append(value)
        # A segment exactly on a grid line must have Free on both sides.
        for axis in range(2):
            if not step[axis] and abs(p[axis]-round(p[axis]))<1e-10:
                other=list(value);other[axis]-=1;result.append(tuple(other))
    append(cell)
    for _ in range(int(np.abs(end-cell).sum())+4):
        if np.array_equal(cell,end):break
        if abs(cross[0]-cross[1])<1e-10:
            append(cell+np.array([step[0],0]));append(cell+np.array([0,step[1]]))
            cell+=step;cross+=stride
        else:
            axis=int(np.argmin(cross));cell[axis]+=step[axis];cross[axis]+=stride[axis]
        append(cell)
    return result


def segment_safe(a,b,safe):
    cells=segment_cells(a,b)
    if not cells:return False
    h,w=safe.shape
    if any(not (0<=x<w and 0<=y<h and safe[y,x]) for x,y in cells):return False
    # Retain original diagonal-corner restrictions as an additional check.
    aa=tuple(np.floor(np.asarray(a)+.5).astype(int));bb=tuple(np.floor(np.asarray(b)+.5).astype(int))
    return line_safe(aa,bb,safe)


def route_safe(path,safe):
    return bool(path) and all(segment_safe(a,b,safe) for a,b in zip(path,path[1:])) and segment_safe(path[0],path[0],safe)


def route_cells(path):
    return list(dict.fromkeys(c for a,b in zip(path,path[1:]) for c in segment_cells(a,b))) or [tuple(map(int,path[0]))]


def path_signature(path):
    return hashlib.sha256(np.round(np.asarray(path,float),6).tobytes()).hexdigest()[:16]


def smooth_path(grid,path,safe,cfg):
    """C1 quadratic corner fillets, adaptively shrunk; rejected corners stay sharp.

    The sampled piecewise-linear result itself is the executed/observed/rendered
    route. No separately rendered raw or ideal curve is retained.
    """
    native=getattr(grid,'_nbv_native',None)
    if native is not None:return [tuple(c) for c in native.lib.smooth_path(path,safe,grid.res,cfg.get('smooth_sample_spacing_m',.05),cfg.get('smooth_corner_trim_m',.9),cfg.get('smooth_min_trim_m',.08))]
    if len(path)<3:return list(path)
    points=np.asarray(path,float);out=[tuple(points[0])]
    spacing=min(grid.res*.25,cfg.get('smooth_sample_spacing_m',.05))/grid.res
    for i in range(1,len(points)-1):
        a,b,c=points[i-1:i+2];incoming=b-a;outgoing=c-b
        before=float(np.linalg.norm(incoming));after=float(np.linalg.norm(outgoing))
        if min(before,after)<1e-8:continue
        u=incoming/before;v=outgoing/after;angle=math.acos(float(np.clip(u@v,-1.,1.)))
        if angle<.03 or angle>2.8:out.append(tuple(b));continue
        distance=min(cfg.get('smooth_corner_trim_m',.9)/grid.res,.45*before,.45*after)
        accepted=None
        while distance*grid.res>=cfg.get('smooth_min_trim_m',.08):
            left=b-distance*u;right=b+distance*v
            count=max(4,math.ceil(2*distance/spacing))
            t=np.linspace(0.,1.,count+1)[:,None]
            curve=(1-t)**2*left+2*(1-t)*t*b+t*t*right
            trial=[out[-1],*map(tuple,curve)]
            if route_safe(trial,safe):accepted=curve;break
            distance*=.7
        out.extend(map(tuple,accepted)) if accepted is not None else out.append(tuple(b))
    out.append(tuple(points[-1]))
    # Certify the whole route, including joins and unchanged corners.
    return out if route_safe(out,safe) else list(path)


class LookaheadTracker(ForwardTracker):
    """Pure pursuit with original large-angle ALIGN/final LOOK and safety stops."""
    def __init__(self,cfg,max_speed=.35,max_yaw_rate=.4):
        super().__init__(max_speed,max_yaw_rate);self.cfg=cfg
        for key,default in (('smooth_corner_trim_m',.9),('smooth_sample_spacing_m',.05),('lookahead_min_m',.35),('lookahead_max_m',.7)):
            if not math.isfinite(float(cfg.get(key,default))) or cfg.get(key,default)<=0:raise ValueError(key)
        self.progress=0.;self.route_id=None;self.remaining_index=1;self.arrived=False
        self.path_blocked=False;self.diagnostic={};self.safety_stops=0;self.heading_dwell=0.;self.follow_seconds=0.;self.capture_goal=False;self.resume_measured=False

    def begin(self,observe_yaw,has_path):
        preserve=self.cfg.get('efficiency_fix_enabled',False) and getattr(self,'preserve_follow',False) and self.phase=='FOLLOW' and has_path
        self.preserve_follow=False
        super().begin(observe_yaw,has_path)
        if preserve:self.phase='FOLLOW'
        self.resume_measured=preserve
        self.heading_dwell=0.;self.follow_seconds=0.;self.capture_goal=False;self.resume_measured=preserve
        self.progress=0.;self.route_id=None;self.arrived=False;self.path_blocked=False;self.diagnostic={}

    def stop(self):
        super().stop()
        self.resume_measured=True

    @staticmethod
    def _at(points,lengths,cumulative,distance):
        i=min(len(lengths)-1,max(0,int(np.searchsorted(cumulative,distance,side='right')-1)))
        return points[i]+(points[i+1]-points[i])*max(0.,min(1.,(distance-cumulative[i])/max(1e-9,lengths[i])))

    def _preview_speed(self,points,signature,body_speed):
        """Brake before upcoming curvature/yaw-slew changes on this route.

        Local pursuit alone sees a bend only one lookahead away, shorter than
        reaction plus braking travel at cruise speed. This read-only envelope
        uses the existing .6 m/s² and .8 rad/s² limits; rollout remains mandatory.
        """
        if getattr(self,'speed_profile_id',None)!=signature:
            keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-7]
            p=points[keep];delta=np.diff(p,axis=0);length=np.linalg.norm(delta,axis=1)
            stations=np.cumsum(length)[:-1]
            if len(stations):
                heading=np.arctan2(delta[:,1],delta[:,0])
                turn=(np.diff(heading)+math.pi)%(2*math.pi)-math.pi
                span=np.minimum(.5*(length[:-1]+length[1:]),self.cfg.get('lookahead_min_m',.35))
                curvature=turn/span
                padded=np.r_[0.,curvature,0.]
                positions=np.r_[0.,stations,float(length.sum())]
                gradient=np.abs(np.diff(padded))/np.maximum(np.diff(positions),1e-7)
                slew=np.maximum(gradient[:-1],gradient[1:])
                rate=np.divide(self.max_yaw_rate,np.abs(curvature),out=np.full_like(curvature,np.inf),where=np.abs(curvature)>1e-8)
                acceleration=np.sqrt(np.divide(.8,slew,out=np.full_like(slew,np.inf),where=slew>1e-8))
                limits=np.minimum(self.max_speed,np.minimum(rate,acceleration))
            else:limits=np.empty(0)
            self.speed_profile_id=signature;self.speed_profile=(stations,limits)
        stations,limits=self.speed_profile;ahead=stations>=self.progress-.03
        if not ahead.any():return self.max_speed
        available=np.maximum(0.,stations[ahead]-self.progress-max(0.,body_speed)*self.cfg.get('lookahead_reaction_s',.5))
        return min(self.max_speed,float(np.sqrt(limits[ahead]**2+2*.6*available).min()))

    def _rollout_safe(self,grid,pose,v,w,body_speed,measured_w,safe):
        # Check reaction travel plus a braking tail, against the unchanged mask.
        dt=.05;reaction=self.cfg.get('lookahead_reaction_s',.5);decel=.6;angular_decel=.8
        for initial_w in (w,measured_w):
            x,y,yaw=map(float,pose[:3]);speed=max(v,body_speed);omega=float(initial_w)
            remaining=reaction+speed/decel+abs(omega)/angular_decel
            for k in range(max(1,math.ceil(remaining/dt))):
                old=((x-grid.origin)/grid.res-.5,(y-grid.origin)/grid.res-.5)
                if k*dt>=reaction:
                    speed=max(0.,speed-decel*dt);omega=limited(0.,omega,angular_decel*dt)
                mid=yaw+omega*dt*.5
                x+=speed*math.cos(mid)*dt;y+=speed*math.sin(mid)*dt;yaw=wrap(yaw+omega*dt)
                new=((x-grid.origin)/grid.res-.5,(y-grid.origin)/grid.res-.5)
                model=getattr(grid,'footprint',None)
                if model is not None:
                    previous=(grid.origin+(old[0]+.5)*grid.res,grid.origin+(old[1]+.5)*grid.res,yaw-omega*dt)
                    if not model.segment_free(grid,previous,(x,y,yaw)):return False
                elif not segment_safe(old,new,safe):return False
        return True

    @staticmethod
    def _connection_safe(grid,pose,target,safe,turn=True):
        cell=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
        if segment_safe(cell,target,safe):return True
        model=getattr(grid,'footprint',None)
        if model is None:return False
        end=grid.world(target)
        if not turn:return model.segment_free(grid,pose,(*end,pose[2]))
        heading=math.atan2(end[1]-pose[1],end[0]-pose[0])
        return model.turn_free(grid,pose,heading) and model.segment_free(grid,(*pose[:2],heading),(*end,heading))

    def step_route(self,grid,pose,path,safe,rotation_clear,body_speed=0.,measured_w=0.,dt=.1):
        dt=max(0.,min(.2,dt))
        self.path_blocked=False;self.arrived=False
        points=np.array([grid.world(c) for c in path],float)
        if not len(points):return super().step(pose,None,rotation_clear,body_speed,dt)
        efficient=self.cfg.get('efficiency_fix_enabled',False)
        goal_distance=math.dist(pose[:2],points[-1])
        if efficient and (self.capture_goal or goal_distance<.22):
            self.capture_goal=True
            if goal_distance>.35:
                self.capture_goal=False;self.path_blocked=True;self.stop()
                self.diagnostic=dict(reason='arrival_drift_outside_original_window',goal_distance_m=goal_distance)
                return 0.,0.
            if body_speed>=.03:
                self.phase='BRAKE';self.stop()
                self.diagnostic=dict(reason='arrival_wait_measured_stop',goal_distance_m=goal_distance,body_speed=body_speed,route_signature=path_signature(path))
                return 0.,0.
            cell=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
            if not self._connection_safe(grid,pose,path[-1],safe,turn=False):
                self.path_blocked=True;self.stop();return 0.,0.
            self.arrived=True;self.phase='FINAL_ALIGN'
            return super().step(pose,None,rotation_clear,body_speed,dt)
        if goal_distance<.22:
            cell=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
            if self._connection_safe(grid,pose,path[-1],safe,turn=False):
                self.arrived=True;return super().step(pose,None,rotation_clear,body_speed,dt)
        if len(points)<2:self.path_blocked=True;self.stop();return 0.,0.
        delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1);cumulative=np.r_[0.,np.cumsum(length)]
        signature=path_signature(path)
        if signature!=self.route_id:self.progress=0.;self.route_id=signature
        fraction=np.clip(np.sum((np.array(pose[:2])-points[:-1])*delta,axis=1)/np.maximum(length*length,1e-12),0.,1.)
        projected=points[:-1]+fraction[:,None]*delta;arc=cumulative[:-1]+fraction*length
        window=(arc>=self.progress-.15)&(arc<=self.progress+2.)
        distances=np.linalg.norm(projected-np.array(pose[:2]),axis=1);distances[~window]=np.inf
        nearest=int(np.argmin(distances));self.progress=max(self.progress,float(arc[nearest]))
        self.remaining_index=min(len(path)-1,nearest+1)
        if distances[nearest]>self.cfg.get('lookahead_max_cross_track_m',.45):
            self.path_blocked=True;self.diagnostic=dict(reason='cross_track_replan',route_signature=signature,cross_track_error_m=float(distances[nearest]))
            self.stop();return 0.,0.
        cell=((pose[0]-grid.origin)/grid.res-.5,(pose[1]-grid.origin)/grid.res-.5)
        # Validate the reference from its projection, not an unplanned straight
        # chord from the off-track robot to the next (possibly very near) node.
        reference=projected[nearest]
        reference_cell=((reference[0]-grid.origin)/grid.res-.5,(reference[1]-grid.origin)/grid.res-.5)
        tail=[reference_cell,*path[self.remaining_index:]]
        tail_free=route_safe(tail,safe)
        if not tail_free and getattr(grid,'footprint',None) is not None:
            # The inscribed-disc raster is a cell-centre search approximation.
            # The continuous reference can cross a false-blocked raster cell.
            # Require the existing full inflated rectangle/swept-turn proof;
            # never change occupancy or lower the physical clearance margin.
            a,b=grid.world(tail[-2]),grid.world(tail[-1]);heading=math.atan2(b[1]-a[1],b[0]-a[0])
            tangent=math.atan2(delta[nearest,1],delta[nearest,0])
            tail_free=grid.footprint.route_free(grid,tail,(*reference,tangent),heading)
        if not tail_free:
            self.path_blocked=True;self.diagnostic=dict(reason='reference_path_blocked',route_signature=signature)
            self.stop();return 0.,0.
        lookahead=min(self.cfg.get('lookahead_max_m',.7),max(self.cfg.get('lookahead_min_m',.35),.25+1.5*body_speed))
        target=None
        while lookahead>=.08:
            candidate=self._at(points,length,cumulative,min(cumulative[-1],self.progress+lookahead))
            target_cell=((candidate[0]-grid.origin)/grid.res-.5,(candidate[1]-grid.origin)/grid.res-.5)
            # During FOLLOW the executed connection is a pursuit curve, checked
            # below through reaction + braking. ALIGN still needs its complete
            # stationary-turn/straight-connector certificate.
            if ((getattr(grid,'footprint',None) is not None and self.phase=='FOLLOW')
                    or self._connection_safe(grid,pose,target_cell,safe)):
                target=candidate;break
            lookahead*=.7
        if target is None:
            self.path_blocked=True;self.diagnostic=dict(reason='connection_unexecutable',route_signature=signature)
            self.stop();return 0.,0.
        self.move_yaw=math.atan2(target[1]-pose[1],target[0]-pose[0]);error=wrap(self.move_yaw-pose[2])
        efficient=self.cfg.get('efficiency_fix_enabled',False)
        if efficient and self.phase=='FOLLOW':
            self.follow_seconds+=dt
            self.heading_dwell=self.heading_dwell+dt if abs(error)>self.cfg.get('align_reentry_rad',.65) else 0.
            reenter=abs(error)>1.2 or (self.follow_seconds>=.3 and self.heading_dwell>=self.cfg.get('align_reentry_hold_s',.3))
        else:reenter=abs(error)>.5
        if self.phase!='FOLLOW' or reenter:
            model=getattr(grid,'footprint',None)
            if model is not None:rotation_clear=model.turn_free(grid,pose,self.move_yaw)
            if efficient and reenter and self.phase=='FOLLOW':self.phase='ALIGN';self.integral=0.
            self.diagnostic=dict(route_signature=signature,progress_m=self.progress,lookahead_m=lookahead,alignment=True,heading_error_rad=error,alignment_reason='large_heading' if reenter else 'initial_or_required_observation')
            result=super().step(pose,target,rotation_clear,body_speed,dt)
            if self.phase=='FOLLOW':self.follow_seconds=0.;self.heading_dwell=0.
            return result
        distance=max(.05,math.dist(pose[:2],target));curvature=2*math.sin(error)/distance
        remaining=max(0.,cumulative[-1]-self.progress)
        speed_limit=self.max_speed
        if efficient:speed_limit=min(self.max_speed,self.cfg.get('tracking_cruise_speed_m_s',1.2))
        approach_distance=max(remaining,goal_distance) if efficient else remaining
        desired=min(speed_limit,self.max_yaw_rate/max(1e-9,abs(curvature)),math.sqrt(2*.6*approach_distance))
        if efficient and abs(curvature)>1e-6:
            # Regulate translation by achievable yaw response, using the same
            # existing 0.8 rad/s² slew bound; do not change platform limits.
            turn_capacity=max(0.,measured_w*math.copysign(1.,curvature))+.8*.25
            desired=min(desired,turn_capacity/abs(curvature))
        preview_speed=self._preview_speed(points,signature,body_speed) if efficient else self.max_speed
        desired=min(desired,preview_speed)
        if efficient:
            # Solve v*reaction + v²/(2*a) <= remaining. Reserve the original
            # capture window; controller and chassis cannot stop instantaneously.
            decel=.6;reaction=self.cfg.get('lookahead_reaction_s',.5)
            braking_cap=max(0.,math.sqrt((decel*reaction)**2+2*decel*max(0.,max(remaining,goal_distance)-.12))-decel*reaction)
            desired=min(desired,braking_cap)
        desired*=max(0.,math.cos(error))
        if efficient and self.resume_measured:
            # Fresh-data recovery: restart from measured body motion, never a
            # stale requested velocity. All route/rollout checks still apply.
            self.v=min(self.max_speed,max(0.,body_speed))
            self.w=max(-self.max_yaw_rate,min(self.max_yaw_rate,measured_w))
            self.resume_measured=False
        v=limited(desired,self.v,.6*dt)
        w=limited(max(-self.max_yaw_rate,min(self.max_yaw_rate,curvature*v)),self.w,.8*dt)
        if abs(w)>.02 and not rotation_clear:
            self.blocked_phase='ALIGN';self.phase='BLOCKED';self.stop();return 0.,0.
        accepted=False
        for _ in range(5):
            if self._rollout_safe(grid,pose,v,w,body_speed,measured_w,safe):accepted=True;break
            v*=.5;w*=.5
        self.diagnostic=dict(route_signature=signature,progress_m=self.progress,remaining_m=remaining,
            lookahead_m=lookahead,heading_error_rad=error,target_xy=target.tolist(),curvature=curvature,preview_speed_m_s=preview_speed,rollout_safe=accepted,cross_track_error_m=float(distances[nearest]))
        if not accepted:
            self.diagnostic['reason']='command_sweep_blocked'
            self.safety_stops+=1;self.stop();return 0.,0.
        self.v,self.w=v,w
        return v,w
