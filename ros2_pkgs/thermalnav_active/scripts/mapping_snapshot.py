"""Run the unchanged Grid integrator on an isolated geometry snapshot."""
import copy,time
GEOMETRY_FIELDS=('log','clearance','ground_support','obstacle_voxels','ground','last_scan','frames')
def geometry_input(grid):
    """Owned geometry-only payload; the feeder never pickles the live Grid.

    Thermal arrays, footprint caches and ephemeral native planning handles are
    intentionally absent. The unchanged integrator only consumes these fields.
    """
    from active_core import Grid
    work=Grid.__new__(Grid)
    for key in ('res','size','floor','height','origin','last_scan','frames'):setattr(work,key,getattr(grid,key))
    for key in ('log','clearance','ground_support'):
        value=getattr(grid,key).copy();value.flags.writeable=False;setattr(work,key,value)
    work.obstacle_voxels=grid.obstacle_voxels.copy();work.ground=copy.deepcopy(grid.ground)
    return work

def integrate_snapshot(grid,points,origin,stamp,max_range,backend='python'):
    if backend not in ('python','cpp'):raise ValueError('geometry backend must be python or cpp')
    begin=time.perf_counter();work=copy.copy(grid)
    for key in ('log','clearance','ground_support'):setattr(work,key,getattr(grid,key).copy())
    work.obstacle_voxels=grid.obstacle_voxels.copy();work.ground=copy.deepcopy(grid.ground)
    import os
    capture=os.environ.get('THERMALNAV_GEOMETRY_FIXTURES')
    if capture and grid.frames in (0,64,256,2048,4096):
        import pickle
        from pathlib import Path
        folder=Path(capture);folder.mkdir(parents=True,exist_ok=True)
        path=folder/('frame_%06d.pkl'%grid.frames)
        if not path.exists():path.write_bytes(pickle.dumps(dict(grid=grid,points=points,origin=origin,stamp=stamp,max_range=max_range),protocol=pickle.HIGHEST_PROTOCOL))
    if backend=='cpp':
        from native_mapping import integrate
        diagnostic=integrate(work,points,origin,stamp,max_range=max_range)
    else:diagnostic=work.integrate(points,origin,stamp,max_range=max_range)
    diagnostic.setdefault('backend',backend)
    return work,diagnostic,(time.perf_counter()-begin)*1000.
def commit_geometry(grid,work):
    # Called only by the ROS executor between control callbacks. Camera coverage,
    # observation stamps/counters and all planning state belong to the live grid.
    for key in GEOMETRY_FIELDS:setattr(grid,key,getattr(work,key))
