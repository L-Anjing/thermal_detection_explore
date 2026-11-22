"""Run the unchanged Grid integrator on an isolated geometry snapshot."""
import copy,time
GEOMETRY_FIELDS=('log','clearance','ground_support','obstacle_voxels','ground','last_scan','frames')
def integrate_snapshot(grid,points,origin,stamp,max_range):
    begin=time.perf_counter();work=copy.copy(grid)
    for key in ('log','clearance','ground_support'):setattr(work,key,getattr(grid,key).copy())
    work.obstacle_voxels=grid.obstacle_voxels.copy();work.ground=copy.deepcopy(grid.ground)
    diagnostic=work.integrate(points,origin,stamp,max_range=max_range)
    return work,diagnostic,(time.perf_counter()-begin)*1000.
def commit_geometry(grid,work):
    # Called only by the ROS executor between control callbacks. Camera coverage,
    # observation stamps/counters and all planning state belong to the live grid.
    for key in GEOMETRY_FIELDS:setattr(grid,key,getattr(work,key))
