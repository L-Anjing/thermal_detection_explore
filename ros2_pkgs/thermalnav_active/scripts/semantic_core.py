"""Optional region semantics: no ROS, network, mapping or motion writes."""
import hashlib
import json
import math
import base64
import zlib
import numpy as np

MODES=('geometry_only','semantic_exploration')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]


def region_id(value):return 'R_'+str(int(value[0]))+'_'+str(int(value[1]))


def region_signature(grid,key,occ=None):
    if occ is None:occ=grid.occupancy()
    x0,y0=grid.cell((key[0]*4.-2.,key[1]*4.-2.));x1,y1=grid.cell((key[0]*4.+2.,key[1]*4.+2.))
    patch=occ[max(0,y0):min(grid.size,y1),max(0,x0):min(grid.size,x1)]
    return hashlib.sha256(patch.tobytes()).hexdigest()[:20]


def candidate_context(grid,candidates,session,stamp,task,max_regions=8,pose=None,trajectory=(),history=None,spatial=None):
    occ=grid.occupancy();groups={}
    for v in candidates:
        key=spatial.topology.at(v.cell) if spatial else tuple(v.components.get('region_id',()))
        if (spatial and not key) or (not spatial and len(key)!=2):continue
        groups.setdefault(key,[]).append(v)
    regions=[]
    ranked=sorted(groups.items(),key=lambda x:(bool(spatial and x[0]==spatial.physical_region),max(v.utility for v in x[1])),reverse=True)
    for key,views in ranked[:max_regions]:
        anchors=[]
        for v in sorted(views,key=lambda v:v.utility,reverse=True)[:8]:
            x,y=grid.world(v.cell)
            anchors.append(dict(x=float(x),y=float(y),z=float(grid.ground.ground_z(x,y)+.9)))
        best=max(views,key=lambda v:v.utility);x,y=grid.world(best.cell)
        dx,dy=(x-pose[0],y-pose[1]) if pose is not None else (0.,0.)
        path=[list(map(float,grid.world(c)))+[float(grid.ground.ground_z(*grid.world(c)))+.12] for c in best.path]
        if spatial:
            lo=spatial.memory[key]['bounds_cells'];bounds=[*grid.world(lo[:2]),*grid.world(lo[2:])]
        else:bounds=[key[0]*4.-2.,key[1]*4.-2.,key[0]*4.+2.,key[1]*4.+2.]
        x0,y0=grid.cell(bounds[:2]);x1,y1=grid.cell(bounds[2:]);sl=np.s_[max(0,y0):min(grid.size,y1),max(0,x0):min(grid.size,x1)]
        covered=float(np.mean(grid.covered[sl])) if grid.covered[sl].size else 0.
        regions.append(dict(id=f'T{key:04d}' if spatial else region_id(key),region=None if spatial else list(key),geometry_signature=spatial.signature(key,grid) if spatial else region_signature(grid,key,occ),geometry_score=float(max(v.components['score'] for v in views)),anchors=anchors,
            candidate_id=digest([best.cell,round(best.yaw,2)]),world=[float(x),float(y),float(grid.ground.ground_z(x,y))],bounds=bounds,path=path,
            distance_m=math.hypot(dx,dy),bearing_rad=math.atan2(math.sin(math.atan2(dy,dx)-(pose[2] if pose is not None else 0.)),math.cos(math.atan2(dy,dx)-(pose[2] if pose is not None else 0.))),
            path_m=float(best.components.get('path_m',sum(math.dist(a[:2],b[:2]) for a,b in zip(path,path[1:])))),predicted_gain_m2=float(best.components.get('expected_gain_m2',0.)),observed_fraction=covered,
            history=(history or {}).get(str(key),{})))
        if spatial:
            r=spatial.memory[key];mask=spatial.topology.labels==key
            regions[-1].update(topology_key=key,kind='geometric_region',state=r['state'],active=key==spatial.physical_region,neighbors=[f'T{k:04d}' for k in r['neighbors']],geometry_confidence=r['geometry_confidence'],remaining_directions=r.get('remaining_directions',[]),observed_fraction=float(np.mean(grid.covered[mask])) if mask.any() else 0.,history={k:r.get(k) for k in ('MOVE','LOOK','failures','valid_observations','actual_new_m2','recent_gain_m2','search_visits','rgb_frame_ids','last_leave_reason','last_reenter_reason','person_search_coverage','person_clues')})
    pack=lambda a:base64.b64encode(zlib.compress(a.tobytes())).decode()
    return dict(session_id=session,stamp=float(stamp),task=task,task_id=digest(task),map_version=hashlib.sha256(occ.tobytes()).hexdigest()[:20],regions=regions,robot_pose=None if pose is None else list(map(float,pose)),trajectory=[list(map(float,p[:2])) for p in list(trajectory)[-256:]],
        search_history=[dict(region_id=k,**{field:v.get(field) for field in ('observations','actual_gain_m2','failures','last_feedback')}) for k,v in list((history or {}).items())[-24:]],
        target_summary='Unique persons are not tracked. Visible persons do not end the all-person search.',grid=dict(size=grid.size,resolution=grid.res,origin=grid.origin,data=pack(occ.astype(np.int8)),covered=pack(grid.covered.astype(np.uint8))))


def _object(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise ValueError('duplicate_json_key')
        out[key]=value
    return out


def validate_response(content,regions):
    """Only existing region IDs and bounded scalar scores; no coordinates."""
    data=json.loads(content,object_pairs_hook=_object,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite_number')))
    if not isinstance(data,dict) or set(data)!={'scene_summary','candidates'}:raise ValueError('response_schema')
    if not isinstance(data['scene_summary'],str) or len(data['scene_summary'])>500:raise ValueError('summary_schema')
    expected={r['id']:r for r in regions};seen=set();scores=data['candidates']
    if len(expected)!=len(regions):raise ValueError('duplicate_input_id')
    if not isinstance(scores,list) or len(scores)!=len(expected):raise ValueError('candidate_count')
    for row in scores:
        if not isinstance(row,dict) or set(row)!={'id','value','confidence','uncertain','evidence','reason'}:raise ValueError('candidate_schema')
        key=row['id']
        if not isinstance(key,str) or key not in expected or key in seen:raise ValueError('candidate_id')
        seen.add(key)
        for name in ('value','confidence'):
            value=row[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0.<=value<=1.:raise ValueError('score_range')
        if not isinstance(row['uncertain'],bool):raise ValueError('uncertainty_schema')
        for name in ('evidence','reason'):
            if not isinstance(row[name],str) or len(row[name])>240:raise ValueError('rationale_schema')
        if not expected[key].get('visible_in_rgb',False) and not row['uncertain']:raise ValueError('unseen_region_claim')
        if row['uncertain'] and row['confidence']>.5:raise ValueError('uncertainty_confidence')
    return data


class SemanticSession:
    """Session/configuration only; region intent is owned by the main planner."""
    def __init__(self,cfg,session):
        self.cfg=cfg;self.session=session;self.packet=None
        self.mode=cfg.get('mode','geometry_only')
        if self.mode not in MODES:raise ValueError('semantic_mode: geometry_only|semantic_exploration')
        self.diagnostic=dict(mode=self.mode,applied=False,reason='disabled' if self.mode=='geometry_only' else 'waiting_region_intent')
