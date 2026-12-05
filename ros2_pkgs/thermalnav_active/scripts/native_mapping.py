"""Existing BEV beam/clearance model in C++; no new map representation."""
import time
import numpy as np

def integrate(grid,points,origin,stamp,max_range=10.,update_ground=True):
    if stamp<=grid.last_scan:return {'rejected':'non-increasing scan stamp'}
    start=grid.cell(origin)
    if not grid.inside(start):return {'rejected':'sensor outside bounded map'}
    begin=time.perf_counter();points=np.asarray(points)
    valid=np.isfinite(points).all(axis=1);lengths=np.linalg.norm(points-origin,axis=1)
    points=points[valid&(lengths>=.25)&(lengths<=100.)]
    ground,obstacle,uncertain,diagnostic=grid.ground.classify(points,origin,grid.height,update_ground)
    heights=grid.ground.heights(points);sensor_height=float(grid.ground.heights(origin))
    ends=[];deltas=[];ray_heights=[];flags=[];bins=[]
    # Preserve NumPy scalar/dtype and clipping arithmetic at the interface.
    # The expensive per-cell/height-bin traversal is entirely native.
    for p,is_ground,is_obstacle,h in zip(points,ground,obstacle,heights):
        if not (is_ground or is_obstacle or h>grid.height):continue
        length=np.linalg.norm(p-origin);within=length<=max_range
        endpoint=p if within else origin+(p-origin)*(max_range/length)
        ray_height=h if within else sensor_height+(h-sensor_height)*(max_range/length)
        end=grid.cell(endpoint)
        if not grid.inside(end):continue
        ends.append(end);deltas.append((endpoint[:2]-origin[:2]).tolist());ray_heights.append(float(ray_height))
        flags.append(int(bool(is_ground and within))|2*int(bool(is_obstacle and within)))
        bins.append(int(h/.1) if is_obstacle and within else 0)
    prepared=(time.perf_counter()-begin)*1000
    from cpp_nbv import library
    native_begin=time.perf_counter()
    log,clearance,support,voxels,counts=library().trace_geometry(grid.log,grid.clearance,grid.ground_support,grid.obstacle_voxels,grid.res,grid.origin,grid.height,start,tuple(origin[:2]),sensor_height,grid.ground.ready,ends,deltas,ray_heights,flags,bins)
    grid.log=log;grid.clearance=clearance;grid.ground_support=support.astype(bool);grid.obstacle_voxels=voxels
    grid.last_scan=stamp;grid.frames+=1
    return dict(counts,ground_returns=int(ground.sum()),uncertain_returns=int(uncertain.sum()),bounded_map_m=grid.size*grid.res,ground_reference=diagnostic,obstacle_voxels=len(voxels),backend='cpp',preparation_ms=prepared,native_trace_ms=(time.perf_counter()-native_begin)*1000)
