"""Metric rectangular footprint, including tyres; read-only SE(2) certificates.

The 2-D search mask is only a necessary inscribed-disc test. Every accepted
route and emitted motion must additionally pass the oriented rectangle test.
Unknown and the complete occupied cell square remain obstacles.
"""
import math
import cv2
import numpy as np
from active_core import Grid,wrap

class RectFootprint:
    def __init__(self,robot):
        margin=float(robot.get('footprint_inflation_m',.05))
        if not math.isfinite(margin) or not .05<=margin<=.10:raise ValueError('footprint_inflation_m must be 0.05..0.10 m')
        self.length=max(float(robot['length']),float(robot['wheelbase'])+2*float(robot['wheel_radius']))
        self.width=max(float(robot['width']),float(robot['wheel_separation'])+float(robot['wheel_width']))
        self.margin=margin;self.hx=self.length/2+margin;self.hy=self.width/2+margin
        self.inscribed=min(self.hx,self.hy);self.outer=math.hypot(self.hx,self.hy)
        self._cache={};self._epoch=None

    def __getstate__(self):
        state=self.__dict__.copy();state['_cache']={};state['_epoch']=None;return state

    def diagnostic(self):
        return dict(type='oriented_rectangle_with_tyres',length_m=self.length,width_m=self.width,inflation_m=self.margin,inflated_length_m=2*self.hx,inflated_width_m=2*self.hy,search_mask='necessary_only; full SE2 route and command certificates required')

    def pose_free(self,grid,pose,extra=0.):
        x,y,yaw=map(float,pose[:3]);c=math.cos(yaw);s=math.sin(yaw);hx=self.hx+extra;hy=self.hy+extra
        ex=hx*abs(c)+hy*abs(s);ey=hx*abs(s)+hy*abs(c)
        if x-ex<=grid.origin or y-ey<=grid.origin or x+ex>=grid.origin+grid.size*grid.res or y+ey>=grid.origin+grid.size*grid.res:return False
        x0=max(0,int(math.floor((x-ex-grid.origin)/grid.res)));x1=min(grid.size,int(math.floor((x+ex-grid.origin)/grid.res))+1)
        y0=max(0,int(math.floor((y-ey-grid.origin)/grid.res)));y1=min(grid.size,int(math.floor((y+ey-grid.origin)/grid.res))+1)
        # Exactly the same Free threshold as Grid.occupancy; no map writes.
        yy,xx=np.where(~(grid.log[y0:y1,x0:x1]<=-.8))
        if not len(xx):return True
        dx=grid.origin+(xx+x0+.5)*grid.res-x;dy=grid.origin+(yy+y0+.5)*grid.res-y;h=grid.res/2
        # Separating-axis theorem: world X/Y plus rectangle's two axes.
        hit=(np.abs(dx)<=ex+h+1e-10)&(np.abs(dy)<=ey+h+1e-10)&(np.abs(c*dx+s*dy)<=hx+h*(abs(c)+abs(s))+1e-10)&(np.abs(-s*dx+c*dy)<=hy+h*(abs(c)+abs(s))+1e-10)
        return not bool(hit.any())

    def segment_free(self,grid,a,b):
        # Cheap exact sufficient certificate for wholly measured empty space.
        lo=np.minimum(a[:2],b[:2])-self.outer;hi=np.maximum(a[:2],b[:2])+self.outer
        if np.all(lo>grid.origin) and np.all(hi<grid.origin+grid.size*grid.res):
            ix=np.floor((lo-grid.origin)/grid.res).astype(int);ex=np.floor((hi-grid.origin)/grid.res).astype(int)+1
            if np.all(grid.log[ix[1]:ex[1],ix[0]:ex[0]]<=-.8):return True
        delta=wrap(b[2]-a[2]);distance=math.dist(a[:2],b[:2]);count=max(1,math.ceil(distance/.02),math.ceil(abs(delta)/.02))
        # The bound covers every intermediate footprint point, not only samples.
        guard=distance/(2*count)+self.outer*abs(delta)/(2*count)
        for i in range(count):
            t=(i+.5)/count;p=(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+delta*t)
            if not self.pose_free(grid,p,guard):return False
        return self.pose_free(grid,a) and self.pose_free(grid,b)

    def turn_free(self,grid,pose,yaw):
        return self.segment_free(grid,pose,(*pose[:2],yaw))

    def mask(self,grid,rotation=False):
        radius=self.outer if rotation else self.inscribed
        extent=math.ceil((radius+grid.res/2)/grid.res);yy,xx=np.mgrid[-extent:extent+1,-extent:extent+1]
        # Circle vs complete cell square, in metres; no ceil(radius/res) dilation.
        distance=np.hypot(np.maximum(0.,np.abs(xx)*grid.res-grid.res/2),np.maximum(0.,np.abs(yy)*grid.res-grid.res/2))
        kernel=(distance<=radius+1e-10).astype(np.uint8)
        blocked=(~(grid.log<=-.8)).astype(np.uint8)
        return cv2.dilate(blocked,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=1)==0

    def route_free(self,grid,path,pose,goal_yaw):
        if not path:return False
        points=[grid.world(c) for c in path];points=[p for i,p in enumerate(points) if not i or math.dist(p,points[i-1])>1e-8]
        epoch=(grid.frames,grid.last_scan)
        if epoch!=self._epoch:self._cache.clear();self._epoch=epoch
        key=tuple(points)
        if len(points)==1:return self.turn_free(grid,pose,goal_yaw)
        headings=[math.atan2(b[1]-a[1],b[0]-a[0]) for a,b in zip(points,points[1:])]
        # Actual start can be off-centre within its map cell.
        if not self.turn_free(grid,pose,headings[0]) or not self.segment_free(grid,(*pose[:2],headings[0]),(*points[0],headings[0])):return False
        if key not in self._cache:
            good=True
            for i,(a,b,yaw) in enumerate(zip(points,points[1:],headings)):
                if i and not self.turn_free(grid,(*a,headings[i-1]),yaw):good=False;break
                if not self.segment_free(grid,(*a,yaw),(*b,yaw)):good=False;break
            if len(self._cache)>128:self._cache.clear()
            self._cache[key]=good
        return self._cache[key] and self.turn_free(grid,(*points[-1],headings[-1]),goal_yaw)

    def rollout_free(self,grid,pose,v,w,speed,measured_w,reaction=.5):
        dt=.05
        for omega in (w,measured_w):
            p=tuple(pose[:3]);velocity=max(abs(v),speed);sign=-1 if v<0 else 1
            seconds=reaction+velocity/.6+abs(omega)/.8
            for k in range(max(1,math.ceil(seconds/dt))):
                if k*dt>=reaction:
                    velocity=max(0.,velocity-.6*dt);omega=math.copysign(max(0.,abs(omega)-.8*dt),omega)
                mid=p[2]+omega*dt/2;q=(p[0]+sign*velocity*math.cos(mid)*dt,p[1]+sign*velocity*math.sin(mid)*dt,p[2]+omega*dt)
                if not self.segment_free(grid,p,q):return False
                p=q
        return True

class FootprintGrid(Grid):
    def safe(self,radius=.38):
        model=getattr(self,'footprint',None)
        if model is None:return super().safe(radius)
        rotation=radius>=model.outer-1e-8
        mask=model.mask(self,rotation=rotation)
        pose=getattr(self,'navigation_pose',None)
        # The live robot is not snapped to its cell centre. This is a search
        # mask exception for its physical start only, never a geometry write.
        if not rotation and pose is not None and model.pose_free(self,pose):
            c=self.cell(pose)
            if self.inside(c):mask[c[1],c[0]]=True
        return mask
