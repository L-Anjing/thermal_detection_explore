"""Single-scan ground reference in odom; no simulator truth or accumulated map.

odom need not have a perfectly vertical Z (FAST-LIO starts at IMU attitude).
A constrained robust support plane provides a gravity-aligned local frame.
The calibrated nominal height is only a search prior, never free-space evidence.
"""
import time
import numpy as np


class GroundReference:
    def __init__(self, floor=-.33, method='height_threshold'):
        if method not in ('height_threshold','legacy_height_threshold'):
            raise ValueError('ground method must be height_threshold or legacy_height_threshold')
        self.method=method;self.normal=np.array([0.,0.,1.]);self.offset=float(floor)
        self.ready=method=='legacy_height_threshold';self.imu_up=None;self.residual=None

    def update(self, points, origin):
        if self.method=='legacy_height_threshold':return
        p=np.asarray(points);distance=np.linalg.norm(p[:,:2]-origin[:2],axis=1)
        height=p@self.normal-self.offset
        low=p[(distance>.7)&(distance<5.)&(np.abs(height)<.25)]
        if len(low)<60:return
        # Spatially bounded, deterministic single-frame RANSAC; reject walls/tabletops.
        low=low[::max(1,len(low)//700)];A=np.c_[low[:,:2],np.ones(len(low))]
        rng=np.random.default_rng(17);best=None;count=0
        for _ in range(36):
            idx=rng.choice(len(low),3,replace=False)
            try:coef=np.linalg.solve(A[idx],low[idx,2])
            except np.linalg.LinAlgError:continue
            normal=np.array([-coef[0],-coef[1],1.]);normal/=np.linalg.norm(normal)
            if normal[2]<.985:continue
            if self.imu_up is not None and np.dot(normal,self.imu_up)<np.cos(np.deg2rad(4.)):continue
            inliers=np.abs(A@coef-low[:,2])<.035
            if np.sum(inliers)>count:best=inliers;count=int(np.sum(inliers))
        if best is None or count<max(45,.45*len(low)):return
        # Avoid degenerate narrow strips being accepted as a floor plane.
        if np.linalg.matrix_rank(A[best])<3 or np.linalg.cond(A[best])>60:return
        coef=np.linalg.lstsq(A[best],low[best,2],rcond=None)[0]
        normal=np.array([-coef[0],-coef[1],1.]);scale=np.linalg.norm(normal);normal/=scale
        offset=coef[2]/scale
        if normal[2]<.985 or abs(offset-self.offset)>.15:return
        if self.imu_up is not None and np.dot(normal,self.imu_up)<np.cos(np.deg2rad(4.)):return
        self.normal=normal;self.offset=float(offset);self.ready=True
        self.residual=float(np.sqrt(np.mean((low[best]@normal-offset)**2)))

    def heights(self,points):return np.asarray(points)@self.normal-self.offset

    def ground_z(self,x,y):return (self.offset-self.normal[0]*x-self.normal[1]*y)/self.normal[2]

    def classify(self,points,origin,max_height=1.7,update=True):
        start=time.perf_counter()
        if update:self.update(points,origin)
        h=self.heights(points)
        ground=(np.abs(h)<=.065)&self.ready
        obstacle=(h>=.12)&(h<=max_height)
        # Gap and below-support returns are uncertain; high non-ground
        # returns can verify rays but do not create collision-band occupancy.
        uncertain=~(ground|(h>=.12))
        return ground,obstacle,uncertain,dict(method=self.method,ready=self.ready,
            normal=self.normal.tolist(),offset=self.offset,sensor_height=float(self.heights(origin)),
            plane_rmse=self.residual,segmentation_ms=(time.perf_counter()-start)*1000)
