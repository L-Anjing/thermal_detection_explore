"""Local fastlio_minco LineFit -> persistent local-surface grid -> camera BEV.

White surface support is NOT verified robot clearance. This module never writes
navigation occupancy, visual gain or control. Unmeasured areas outside supported
triangles stay unknown. Original registered-scan timestamps are retained.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
import yaml
from scipy.spatial import Delaunay,QhullError
from active_core import ray


class FitConfig(ctypes.Structure):
    _fields_=[(k,ctypes.c_double) for k in ('sensor_height','max_range','max_dist_to_line','max_slope','max_fit_error','max_start_height','long_threshold','max_long_height','line_search_angle')]+[('n_bins',ctypes.c_int32),('n_segments',ctypes.c_int32)]


@lru_cache(maxsize=1)
def native_library():
    source=Path(__file__).resolve()
    candidates=[source.parent/'libthermalnav_linefit.so',source.parents[3]/'install/thermalnav_active/lib/thermalnav_active/libthermalnav_linefit.so']
    library=next((p for p in candidates if p.is_file()),None)
    if library is None:raise RuntimeError('Build thermalnav_active first: native local LineFit library is required')
    lib=ctypes.CDLL(str(library));lib.thermalnav_linefit.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_int32,ctypes.POINTER(FitConfig),ctypes.POINTER(ctypes.c_int32)];lib.thermalnav_linefit.restype=ctypes.c_int
    return lib


def surface_config():
    source=Path(__file__).resolve()
    candidates=[source.parents[1]/'config/ground_surface.yaml',source.parents[2]/'share/thermalnav_active/config/ground_surface.yaml']
    with open(next(p for p in candidates if p.is_file())) as f:return yaml.safe_load(f)


class SurfaceMap:
    def __init__(self,grid):
        self.height=np.full(grid.log.shape,np.nan,np.float32)
        self.measured=np.zeros(grid.log.shape,bool)
        self.lib=native_library();self.cfg=surface_config();self.labels=np.empty(0,np.int32);self.diagnostic={}

    def update(self,points,origin,grid):
        begin=time.perf_counter();points=np.asarray(points);self.labels=np.full(len(points),-1,np.int32)
        reference=grid.ground
        if not reference.ready:return self.labels
        up=reference.imu_up if reference.imu_up is not None else reference.normal
        up=np.asarray(up)/np.linalg.norm(up)
        axis=np.array([1.,0.,0.]);axis-=up*np.dot(axis,up)
        if np.linalg.norm(axis)<1e-6:axis=np.cross([0.,1.,0.],up)
        axis/=np.linalg.norm(axis);second=np.cross(up,axis)
        local=(points-origin)@np.c_[axis,second,up]
        r=np.linalg.norm(local[:,:2],axis=1)
        valid=np.isfinite(local).all(axis=1)&(r>.25)&(r<self.cfg['max_range'])
        indices=np.flatnonzero(valid)
        if len(indices)<3:return self.labels
        sensor_height=float(reference.heights(origin)/np.dot(reference.normal,up))
        config=FitConfig()
        for key,_ in FitConfig._fields_:setattr(config,key,sensor_height if key=='sensor_height' else self.cfg[key])
        xyz=np.ascontiguousarray(local[indices],dtype=np.float32);labels=np.zeros(len(xyz),np.int32)
        result=self.lib.thermalnav_linefit(xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),len(xyz),ctypes.byref(config),labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        if result:raise RuntimeError(f'local LineFit failed: {result}')
        self.labels[indices]=labels;segmentation_ms=(time.perf_counter()-begin)*1000
        ground=points[self.labels==1]
        self.rasterize(ground,grid)
        self.diagnostic=dict(method='local_fastlio_minco_linefit',sensor_height=sensor_height,alignment='imu' if reference.imu_up is not None else 'support_plane_bootstrap',ground_points=len(ground),nonground_points=int(np.sum(self.labels==0)),segmentation_ms=segmentation_ms,surface_update_ms=(time.perf_counter()-begin)*1000,measured_cells=int(self.measured.sum()),supported_cells=int(np.isfinite(self.height).sum()))
        return self.labels

    def rasterize(self,ground,grid):
        if len(ground)<3:return
        cells=np.floor((ground[:,:2]-grid.origin)/grid.res).astype(int)
        valid=(cells>=0).all(axis=1)&(cells<grid.size).all(axis=1)
        cells=cells[valid];ground=ground[valid]
        if len(ground)<3:return
        # Same local-surface idea as fastlio_minco's PCD grid: cell minimum,
        # with a small robust neighbourhood rather than absolute world Z.
        flat=cells[:,1]*grid.size+cells[:,0];unique,inverse=np.unique(flat,return_inverse=True)
        z=np.full(len(unique),np.inf);np.minimum.at(z,inverse,ground[:,2])
        y=unique//grid.size;x=unique%grid.size
        self.height[y,x]=z;self.measured[y,x]=True
        if len(unique)<3:return
        xy=grid.origin+(np.c_[x,y]+.5)*grid.res
        try:tri=Delaunay(xy)
        except QhullError:return
        vertices=xy[tri.simplices];heights=z[tri.simplices]
        edges=np.linalg.norm(vertices-np.roll(vertices,1,axis=1),axis=2)
        good=(edges.max(axis=1)<=self.cfg['surface_max_edge'])&(np.ptp(heights,axis=1)<=self.cfg['max_slope']*edges.max(axis=1)+.065)
        lo=np.maximum([0,0],np.floor((xy.min(axis=0)-grid.origin)/grid.res).astype(int))
        hi=np.minimum(grid.size-1,np.ceil((xy.max(axis=0)-grid.origin)/grid.res).astype(int))
        xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1));query=grid.origin+(np.c_[xx.ravel(),yy.ravel()]+.5)*grid.res
        simplex=tri.find_simplex(query);inside=simplex>=0;inside[inside]&=good[simplex[inside]]
        positions=np.flatnonzero(inside)
        if not len(positions):return
        index=simplex[positions];transform=tri.transform[index]
        bary=np.einsum('ijk,ik->ij',transform[:,:2],query[positions]-transform[:,2]);weights=np.c_[bary,1.-bary.sum(axis=1)]
        values=np.sum(weights*z[tri.simplices[index]],axis=1);cy=yy.ravel()[positions];cx=xx.ravel()[positions]
        # Never fill an obstacle column. Interpolation is bounded, has three
        # measured supports, and is not fed to Grid.log or footprint safety.
        allowed=grid.occupancy()[cy,cx]!=100
        self.height[cy[allowed],cx[allowed]]=values[allowed]

    def camera_cells(self,grid,origin,R,K,width,height,max_range=7.,near=.15):
        result=np.zeros(grid.log.shape,bool);y,x=np.where(np.isfinite(self.height))
        if not len(x):return result
        xy=grid.origin+(np.c_[x,y]+.5)*grid.res;points=np.c_[xy,self.height[y,x]+.015]
        optical=(points-origin)@R;distance=np.linalg.norm(points-origin,axis=1)
        uv=optical@K.T;uv=uv[:,:2]/np.maximum(optical[:,2,None],1e-9)
        visible=(distance<=max_range)&(optical[:,2]>=near)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        occ=grid.occupancy();start=grid.cell(origin)
        for cx,cy in zip(x[visible],y[visible]):
            cells=list(ray(start,(int(cx),int(cy))))
            if all(grid.inside(c) and occ[c[1],c[0]]!=100 for c in cells[:-1]):result[cy,cx]=True
        return result


def infer_near_field(grid,visible_ground,robot,supported,radius=2.,anchor_range=None,cluster_radius=.12,neighbor_bins=0):
    """Legacy BEV::complete-style bounded inference, never verified Free.

    Only a cluster of >=3 real visible ground returns can anchor an angular
    bin. Defaults preserve the old 12cm / 2m depth-camera rule; sparse LiDAR
    callers may widen the anchor window while keeping the fill radius bounded. Known obstacles stop the ray; absent support stays unknown.
    The caller removes currently/historically observed cells from this layer.
    """
    inferred=np.zeros(grid.log.shape,bool);points=np.asarray(visible_ground)
    if len(points)<3:return inferred
    robot=np.asarray(robot)[:2];delta=points[:,:2]-robot;r=np.linalg.norm(delta,axis=1)
    valid=np.isfinite(points).all(axis=1)&(r>.05)&(r<=(radius if anchor_range is None else anchor_range))
    points=points[valid];delta=delta[valid];r=r[valid]
    if len(points)<3:return inferred
    bins=np.clip(np.floor((np.arctan2(delta[:,1],delta[:,0])+np.pi)/(np.pi/60)).astype(int),0,119)
    occ=grid.occupancy();start=grid.cell(robot)
    for index in np.unique(bins):
        distance=np.minimum((bins-index)%120,(index-bins)%120)
        group=points[distance<=neighbor_bins]
        if len(group)<3:continue
        nearest=group[np.argmin(np.linalg.norm(group[:,:2]-robot,axis=1))]
        if np.sum(np.linalg.norm(group-nearest,axis=1)<=cluster_radius)<3:continue
        for c in ray(start,grid.cell(nearest)):
            if not grid.inside(c) or occ[c[1],c[0]]==100:break
            if supported[c[1],c[0]] and np.linalg.norm(np.asarray(grid.world(c))-robot)<=radius:inferred[c[1],c[0]]=True
    return inferred
