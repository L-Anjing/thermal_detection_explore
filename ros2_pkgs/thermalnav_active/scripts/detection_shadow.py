"""Detection opportunity rankings over existing candidates; never chooses a task.

G is a Bernoulli-cell mass proxy, not mutual information or a count of people.
Uses existing C++ frustum/ray code with inferred near/footprint fill disabled.
"""
import copy
import math
import time
import numpy as np
from search_belief import SearchBeliefMap, novel_view
from thermal_centric import adaptive_samples
from cpp_nbv import CppSnapshot


def optical_pose(body_pose, view):
    offset, rotation, K, width, height = view
    yaw = body_pose[2];c,s = math.cos(yaw),math.sin(yaw)
    heading = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    return np.array([body_pose[0],body_pose[1],body_pose[3]])+heading@offset,heading@rotation


def detection_field(grid, cells, origin, model):
    if not cells:return {}
    xy=np.asarray(sorted(cells),dtype=int);x,y=xy.T
    world=grid.origin+(xy+.5)*grid.res
    probability=np.broadcast_to(model.probability(np.linalg.norm(world-origin[:2],axis=1)),(len(xy),))
    return {(int(a),int(b)):float(p) for (a,b),p in zip(xy,probability)}


def cumulative_field(fields):
    """Independent-novel-view approximation; fields are deduplicated beforehand."""
    result={}
    for field in fields:
        for cell,pd in field.items():result[cell]=result.get(cell,0.)+(1-result.get(cell,0.))*pd
    return result


def rank_candidates(planner,grid,pose,views):
    start=time.perf_counter();cpu=time.process_time();cfg=planner.cfg['detection_shadow']
    if not cfg.get('shadow_mode',True):raise ValueError('detection_shadow is shadow-only')
    snapshot=getattr(grid,'detection_search',None)
    if snapshot is None:return dict(enabled=True,state='WAIT_BELIEF_SNAPSHOT')
    if len(views)!=1:return dict(enabled=True,state='UNSUPPORTED_STEREO')
    if tuple(snapshot['geometry'])!=(grid.size,float(grid.origin),float(grid.res)):
        raise ValueError('detection belief and planning geometry do not align')
    belief=snapshot['belief']
    if belief.shape!=(grid.size,grid.size) or not np.isfinite(belief).all() or np.any((belief<0)|(belief>1)):
        raise ValueError('invalid detection belief snapshot')
    model=SearchBeliefMap(planner.cfg.get('search_belief',{}))
    history=snapshot['viewpoints'];positions=np.asarray([o for o,_ in history]).reshape(-1,3)
    # Retain the existing bounded adaptive path sampler; its thermal quality is
    # a coverage discount, not a calibrated detection probability, so not used.
    specifications=[];groups=[]
    for candidate in planner.candidates:
        endpoint=planner.observation_pose(grid,pose,candidate.cell,candidate.yaw)
        samples=[endpoint]
        samples += [planner.observation_pose_xy(grid,pose,*xy,yaw) for xy,yaw,_ in adaptive_samples(grid,candidate.path,planner.cfg)]
        accepted=[];prediction_history=[];endpoint_accepted=False
        # Endpoint first gives nearby correlated transit samples its place;
        # path contains the endpoint field, hence G_path >= G_endpoint.
        for i,sample in enumerate(samples):
            origin,R=optical_pose(sample,views[0])
            near=np.flatnonzero(np.sum((positions-origin)**2,axis=1)<model.translation**2)
            past=[history[int(j)] for j in near]
            if novel_view(origin,R,past+prediction_history,model.translation,model.rotation):
                prediction_history.append((origin,R));accepted.append((sample,origin))
                endpoint_accepted |= i==0
        specifications.append((candidate,accepted,endpoint_accepted,len(samples)))
        groups.append([q for q,_ in accepted])
    strict=copy.copy(grid);strict.near_field_cfg={'enabled':False}
    context=CppSnapshot(strict,views,int(planner.cfg.get('nbv_cpp_threads',4)),planner.room_manager)
    context.cancelled=getattr(planner,'cancelled',None)
    context.prefetch(groups,model.range)
    rows=[]
    for candidate,samples,has_endpoint,total in specifications:
        fields=[detection_field(grid,context.predict(q,model.range)[0],origin,model) for q,origin in samples]
        endpoint=fields[0] if has_endpoint else {}
        path=cumulative_field(fields)
        def gain(field):return float(sum(float(belief[y,x])*pd for (x,y),pd in field.items()))
        end_gain,path_gain=gain(endpoint),gain(path)
        # Diagnostic metadata only: no write to utility/path/cells/route/memory.
        candidate.components['detection_shadow']=dict(endpoint_cell_mass=end_gain,path_cell_mass=path_gain,
            endpoint_area_proxy=end_gain*grid.res**2,path_area_proxy=path_gain*grid.res**2,
            novel_path_views=len(samples),raw_path_views=total)
        row=dict(cell=list(candidate.cell),yaw=float(candidate.yaw),v1b_score=float(candidate.utility),
                 geometric_gain_m2=float(candidate.components.get('unknown_expected_m2',0.)),
                 known_thermal_gain_m2=float(candidate.components.get('thermal_gain_now_m2',candidate.components.get('known_new_m2',0.))),
                 geometry_boundary_cells=int(candidate.components.get('expected_geometry_boundary_cells',len(candidate._visibility[1]) if hasattr(candidate,'_visibility') else 0)),
                 motion_seconds=float(candidate.components.get('time_seconds',0.)),**candidate.components['detection_shadow'])
        rows.append(row)
    top=int(cfg.get('log_top_k',5))
    order=lambda name:sorted(rows,key=lambda r:r[name],reverse=True)
    baseline=order('v1b_score');endpoint=order('endpoint_cell_mass');path=order('path_cell_mass')
    key=lambda row:(row['cell'],row['yaw'])
    return dict(enabled=True,shadow_mode=True,state='READY',semantics='expected_detectable_cell_mass_not_people_or_information_gain',
                candidate_count=len(rows),v1b_top=baseline[:top],endpoint_top=endpoint[:top],path_top=path[:top],
                endpoint_top_changed=bool(rows and key(baseline[0])!=key(endpoint[0])),
                path_top_changed=bool(rows and key(baseline[0])!=key(path[0])),
                path_vs_endpoint_top_changed=bool(rows and key(endpoint[0])!=key(path[0])),
                wall_ms=(time.perf_counter()-start)*1000,cpu_ms=(time.process_time()-cpu)*1000,
                native_visibility_ms=context.stats['visibility_ms'],evaluated_views=context.stats['visibility_miss'],
                executed_history_views=len(history),belief_stamp=snapshot.get('stamp'),forecast_only=True)
