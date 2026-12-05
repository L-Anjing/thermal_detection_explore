"""Read-only 3D rankings on the current NBV candidate set and path samples."""
import math
import time
import numpy as np
from hybrid_world import load_snapshot,query,utility
from detection_shadow import optical_pose
from search_belief import novel_view
from thermal_centric import adaptive_samples


def rank_candidates(planner,grid,pose,views):
    start=time.perf_counter();cfg=planner.cfg['hybrid_world']
    if not cfg.get('shadow_mode',True):raise ValueError('hybrid utility must remain shadow-only')
    ref=getattr(grid,'hybrid_snapshot',None)
    if ref is None:return dict(state='WAIT_3D_SNAPSHOT',shadow_mode=True)
    if len(views)!=1:return dict(state='MONOCULAR_REQUIRED',shadow_mode=True)
    world,belief=load_snapshot(ref,int(cfg.get('threads',4)));hyp,mass=belief['hyp'],belief['mass']
    translation=float(cfg.get('novel_translation_m',.5));rotation=math.radians(float(cfg.get('novel_rotation_deg',15)));history=ref.get('history',[])
    cache={};rows=[];query_ms=[];f=float(cfg.get('false_positive',.01))
    for c in planner.candidates:
        if getattr(planner,'cancelled',None) is not None and planner.cancelled():
            from cpp_nbv import PlanningCancelled
            raise PlanningCancelled('obsolete 3D shadow snapshot')
        endpoint=planner.observation_pose(grid,pose,c.cell,c.yaw)
        poses=[endpoint]+[planner.observation_pose_xy(grid,pose,*xy,yaw) for xy,yaw,_ in adaptive_samples(grid,c.path,planner.cfg)]
        accepted=[];fields=[];end=np.zeros(len(mass));metrics=None
        for index,q in enumerate(poses):
            o,R=optical_pose(q,views[0])
            if not novel_view(o,R,history+accepted,translation,rotation):continue
            accepted.append((o,R));key=tuple(q)
            if key not in cache:
                camera=(o,R,*views[0][2:]);pd,metrics,ms=query(world,hyp,camera,cfg);cache[key]=(pd,metrics);query_ms.append(ms)
            pd,metrics=cache[key];fields.append(pd)
            if index==0:end=pd
        path=1-np.prod(1-np.asarray(fields),axis=0) if fields else np.zeros(len(mass))
        eu=utility(mass,end,f);pu=utility(mass,path,1-(1-f)**len(fields))
        # Candidate utility, selection, path, route and all real maps remain
        # untouched; rows are detached diagnostics in the planning result.
        rows.append(dict(cell=list(c.cell),yaw=float(c.yaw),v1b=float(c.utility),
            geometric_gain_m2=float(c.components.get('unknown_expected_m2',0)),motion_seconds=float(c.components.get('time_seconds',0)),
            detection_2d=c.components.get('detection_shadow',{}).get('path_cell_mass'),
            endpoint_detection=eu['detection_gain'],path_detection=pu['detection_gain'],
            endpoint_ig_nats=eu['information_gain'],path_ig_nats=pu['information_gain'],novel_views=len(fields),raw_views=len(poses)))
    top=int(cfg.get('log_top_k',5));rank=lambda k:sorted(rows,key=lambda r:r[k],reverse=True)[:top]
    return dict(state='READY',shadow_mode=True,forecast_only=True,map_version=ref['version'],candidate_count=len(rows),hypotheses=len(hyp),
        v1b_top=rank('v1b'),endpoint_top=rank('endpoint_detection'),path_top=rank('path_detection'),information_top=rank('path_ig_nats'),
        evaluated_views=len(cache),visibility_p50_ms=float(np.percentile(query_ms,50)) if query_ms else 0.,visibility_p95_ms=float(np.percentile(query_ms,95)) if query_ms else 0.,
        wall_ms=(time.perf_counter()-start)*1000,model=cfg.get('model','geometry'),uncalibrated=True,
        semantics='single_target_expected_detection_and_binary_event_mutual_information_nats')
