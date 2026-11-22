"""Read-only measured visibility and command-time map evidence.

Disabled baseline retains Grid.visible sampling. The enabled shared model uses
dense calibrated band/frustum rasterization plus analytic near-field bridging.
"""
import math
import numpy as np
from active_core import ray,line_safe


def navigation_outcomes(outcomes):
    """Keep reached goals, productive preemptions and execution failures apart.

    A preempted goal is never counted as completed. Timeouts, unsafe-footprint
    aborts and zero-gain invalidations remain failures even with partial gain.
    """
    moves=[v for v in outcomes if v.get('action')=='MOVE' and not v.get('censored')]
    completed=sum(bool(v.get('success')) for v in moves)
    def information_preemption(v):
        visual=v.get('reason')=='candidate invalidated: expected coverage already observed or occluded' and bool(v.get('effective')) and v.get('transit_gain_m2',0.)>0. and v.get('actual_gain_m2',0.)>=v.get('transit_gain_m2',0.)
        geometry=v.get('reason')=='candidate invalidated: geometric frontier resolved' and v.get('decision_domain')=='geometry_frontier_transfer' and v.get('actual_geometry_boundary_cells',0)>=v.get('predicted_geometry_boundary_cells',0)>=3 and v.get('actual_geometry_gain_m2',0.)>0.
        return not v.get('success') and v.get('kind')=='invalidated' and (visual or geometry)
    preempted=sum(information_preemption(v) for v in moves)
    executed=len(moves)-preempted
    return dict(ended=len(moves),completed=completed,productive_preemptions=preempted,execution_failures=executed-completed,goal_completion_rate=completed/max(1,len(moves)),execution_completion_rate=completed/max(1,executed))


def waypoint_skippable(grid,pose,path,safe,tolerance=.22):
    """Keep an essential A* corner until its following segment is safe.

    Proximity alone can pop a corner still needed by the actual current cell,
    causing repeated safe-replan/pop/zero-command loops at cell boundaries.
    This changes no A*, controller tolerance, or collision check.
    """
    if not path or math.dist(pose[:2],grid.world(path[0]))>=tolerance:return False
    return len(path)==1 or line_safe(grid.cell(pose),path[1],safe)


def scan_idle_budget(processing_seconds,cpu_fraction):
    if not 0.<cpu_fraction<=1.:raise ValueError('scan CPU fraction must be in (0,1]')
    return max(0.,processing_seconds)*(1./cpu_fraction-1.)


class MotionProgress:
    """Upper-level action feasibility, separate from the unchanged safety FSM."""
    def __init__(self,now,pose,patience):
        self.anchor=tuple(pose[:3]);self.last=now;self.now=now;self.phase='IDLE';self.patience=patience

    def observe(self,now,pose,phase):
        yaw=abs(math.atan2(math.sin(pose[2]-self.anchor[2]),math.cos(pose[2]-self.anchor[2])))
        if math.dist(pose[:2],self.anchor[:2])>=.08 or yaw>=.08 or phase=='LOOK':
            self.anchor=tuple(pose[:3]);self.last=now
        self.now=now;self.phase=phase

    def stalled(self):return self.phase in ('ALIGN','FOLLOW','FINAL_ALIGN') and self.now-self.last>self.patience


def measured_visibility(grid,origin,rotation,K,width,height,max_range=7.,body_pose=None):
    from near_field import coverage_components
    occ=grid.occupancy();start=grid.cell(origin)
    if getattr(grid,'near_field_cfg',{}).get('enabled',False):
        model=coverage_components(grid,origin,rotation,K,width,height,body_pose,occ,max_range)
        return model['near']|model['footprint']|model['far']
    near=set()
    if not grid.inside(start):return set()
    r=math.ceil(max_range/grid.res)
    xx,yy=np.meshgrid(np.arange(max(0,start[0]-r),min(grid.size,start[0]+r+1),2),np.arange(max(0,start[1]-r),min(grid.size,start[1]+r+1),2))
    cells=np.c_[xx.ravel(),yy.ravel()];world=grid.origin+(cells+.5)*grid.res
    distance=np.linalg.norm(world-origin[:2],axis=1)
    good=(occ[cells[:,1],cells[:,0]]==0)&(distance>.5)&(distance<=max_range)
    cells=cells[good];world=world[good]
    if not len(cells):return near
    floor=grid.ground.ground_z(world[:,0],world[:,1])
    samples=np.empty((len(cells),3,3));samples[:,:,:2]=world[:,None,:];samples[:,:,2]=floor[:,None]+np.array([.4,.9,1.4])
    optical=(samples-origin)@rotation;uv=optical@K.T
    uv=uv[:,:,:2]/np.maximum(optical[:,:,2,None],1e-9)
    good=np.all((optical[:,:,2]>.1)&(uv[:,:,0]>=0)&(uv[:,:,0]<width)&(uv[:,:,1]>=0)&(uv[:,:,1]<height),axis=1)
    return near|{(int(x),int(y)) for x,y in cells[good] if all(occ[cy,cx]==0 for cx,cy in ray(start,(int(x),int(y))))}


def footprint_window(grid,pose,radius):
    """Small immutable copy sufficient to independently repeat Grid.safe."""
    r=math.ceil(radius/grid.res)+1;x,y=grid.cell(pose)
    out=np.full((2*r+1,2*r+1),-1,np.int8);occ=grid.occupancy()
    x0=max(0,x-r);x1=min(grid.size,x+r+1);y0=max(0,y-r);y1=min(grid.size,y+r+1)
    if x0<x1 and y0<y1:out[y0-y+r:y1-y+r,x0-x+r:x1-x+r]=occ[y0:y1,x0:x1]
    return dict(resolution=grid.res,radius=radius,center=r,occupancy=out.tolist(),cell=[x,y],scan_stamp=grid.last_scan,scan_frames=grid.frames)

def decision_stage(diagnostic):
    """Explain current planning evidence, never infer a stop from sticky fault."""
    state=diagnostic.get('state','');reason=diagnostic.get('reason','')
    if state in ('WAIT_FRESH_MAP','MAP_UPDATE_TIMEOUT'):return 'stale_or_uncommitted_snapshot'
    if 'footprint clearance' in reason:return 'current_footprint_unverified'
    if state=='MAP_INSUFFICIENT':return 'geometry_or_calibration_insufficient'
    if state.startswith(('SELECTED_','EXECUTING_')):return 'eligible_action'
    if state=='COOLDOWN':return 'bounded_viewpoint_cooldown'
    if state=='COMPLETE_LOCAL':return 'measured_local_completion_not_global'
    if diagnostic.get('candidate_filters') and diagnostic.get('evaluated',0)>0:return 'reachable_samples_below_gain_rate_or_score_gates'
    if diagnostic.get('reachable_frontier_clusters',0) and not diagnostic.get('evaluated',0):return 'frontier_exists_without_evaluable_safe_viewpoint'
    return 'insufficient_evidence'
