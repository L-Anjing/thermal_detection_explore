"""One read-only multimodal context builder for the existing EventScheduler.

Consumes measured maps/camera frames, stable RoomMap and verified safe candidates.
No simulator interfaces, ground truth, motion generation or observation writes.
"""
import math,hashlib,json
import cv2
import numpy as np
from active_core import astar
from bev_debug import geometry_debug,thermal_debug

def portal_token(p):
    return [p['portal_id'],sorted(p['rooms']),p.get('traversable',False),p.get('tentative',True),p.get('wall_supported',False)]

def verified_portals(manager):
    grid=manager.grid;current=manager.physical_region;safe=grid.safe(manager.cfg.get('room_footprint_radius_m',.38));start=manager.last_presence
    if start is None or not grid.inside(start) or not safe[start[1],start[0]]:return []
    choices=[]
    for portal in manager.topology.portals:
        if current not in portal['rooms'] or not portal.get('wall_supported') or portal.get('tentative',True) or not portal.get('traversable'):continue
        neighbor=next(k for k in portal['rooms'] if k!=current)
        if neighbor not in manager.groups or not manager.groups[neighbor] or manager.memory.get(neighbor,{}).get('status')=='COMPLETED':continue
        goal=tuple(portal['cell']);route=astar(start,goal,safe)
        if not route:continue
        view=max(manager.groups[neighbor],key=lambda v:v.utility)
        choices.append(dict(portal_id=portal['portal_id'],neighbor_region=f'T{neighbor:04d}',path_cost_m=sum(math.dist(a,b) for a,b in zip(route,route[1:]))*grid.res,utility=float(view.utility),cell=list(goal),visited_count=portal.get('passed_count',0),region_status=manager.memory[neighbor].get('status','UNEXPLORED')))
    return sorted(choices,key=lambda p:(-p['utility'],p['path_cost_m'],p['portal_id']))

def build_context(manager,event,portal_choices=()):
    grid=manager.grid;frame=manager.frame;layer=getattr(manager,'thermal_observation',None);now=manager.clock()
    if not frame or not 0<=now-frame['stamp']<=manager.cfg.get('event_frame_max_age_s',3.):raise ValueError('missing_or_stale_thermal_frame')
    if grid.last_scan<0 or abs(grid.last_scan-frame['stamp'])>manager.cfg.get('vlm_context_map_image_delta_s',1.):raise ValueError('geometry_image_time_mismatch')
    if layer is None or layer['frame_id']!='odom' or layer['values'].shape!=grid.log.shape or abs(layer['resolution']-grid.res)>1e-7 or not np.allclose(layer['origin'],[grid.origin,grid.origin]):raise ValueError('missing_or_misaligned_thermal_bev')
    if not 0<=now-layer['stamp']<=manager.cfg.get('vlm_context_observation_age_s',3.):raise ValueError('stale_thermal_bev')
    occ=grid.occupancy().copy();observed=layer['values'].copy();labels=manager.topology.labels.copy();labels[occ!=0]=0
    robot=grid.cell(frame['pose']);radius=max(5,int(manager.cfg.get('vlm_context_radius_m',12.)/grid.res));h,w=occ.shape
    xs=[robot[0]]+[int(c['cell'][0]) for c in portal_choices];ys=[robot[1]]+[int(c['cell'][1]) for c in portal_choices]
    # Bounded local ROI; graph explicitly flags branches extending outside it.
    x0=max(0,robot[0]-radius);x1=min(w,robot[0]+radius+1);y0=max(0,robot[1]-radius);y1=min(h,robot[1]+radius+1)
    local_occ=occ[y0:y1,x0:x1];local_labels=labels[y0:y1,x0:x1];local_observed=observed[y0:y1,x0:x1];offset=np.array([x0,y0]);local_robot=tuple(np.array(robot)-offset)
    portals=[];graph_portals=[]
    for p in manager.topology.portals:
        if manager.physical_region not in p['rooms']:continue
        neighbor=next(k for k in p['rooms'] if k!=manager.physical_region)
        inside=x0<=p['cell'][0]<x1 and y0<=p['cell'][1]<y1
        if inside:portals.append(dict(p,cell=(np.array(p['cell'])-offset).tolist()))
        graph_portals.append(dict(portal_id=p.get('portal_id'),neighbor_region=f'T{neighbor:04d}',status=manager.memory.get(neighbor,{}).get('status','UNKNOWN'),reachable=bool(p.get('traversable')),wall_supported=bool(p.get('wall_supported')),tentative=bool(p.get('tentative',True)),visited_count=p.get('passed_count',0),observed=p.get('observed',False),in_image_roi=inside))
    origin=np.array([grid.origin+x0*grid.res,grid.origin+y0*grid.res]);record=manager.memory.get(manager.physical_region,{})
    paths=getattr(manager,'world_paths',{})
    route=[((x-origin[0])/grid.res-.5,(y-origin[1])/grid.res-.5) for x,y in paths.get('path',[])]
    geometry=geometry_debug(local_occ,local_labels,portals,local_robot,active_region=manager.physical_region)
    targets=list(manager.targets.values());thermal=thermal_debug(local_occ,grid.covered[y0:y1,x0:x1],targets,origin,grid.res,local_robot,camera_observation=local_observed,path=route,trajectory=[((x-origin[0])/grid.res-.5,(y-origin[1])/grid.res-.5) for x,y in paths.get('trajectory',[])])
    graph=dict(current_region=f'T{manager.physical_region:04d}',region_status=record.get('status','UNEXPLORED'),region_version=record.get('region_version',1),region_graph_version=manager.topology.revision,map_timestamp=float(grid.last_scan),image_timestamp=frame['stamp'],thermal_bev_timestamp=layer['stamp'],thermal_coverage=record.get('thermal_coverage'),unresolved_blind_area_m2=max(0,record.get('thermal_required_cells',0)-record.get('thermal_covered_cells',0))*grid.res**2,neighbor_portals=graph_portals,candidate_portals=list(portal_choices),candidate_portal_ids=[p['portal_id'] for p in portal_choices],pending_targets=record.get('pending_targets',[]),recent_region_history=[f'T{manager.topology.canonical(t["room"]):04d}' for t in list(manager.visits)[-8:]],recent_actions=list(manager.events)[-6:],recent_failures=[e for e in list(manager.events)[-12:] if not e.get('success')],last_switch_reason=manager.reason,roi=dict(origin_xy=origin.tolist(),resolution=grid.res,width=x1-x0,height=y1-y0,north='image_up_world_positive_y',robot_xy=list(frame['pose'][:2]),robot_yaw=float(frame['pose'][2]),outside_roi='consult structured graph; unseen portions are not visually observed'),search_completion='UNKNOWN; measured thermal surface history is not whole-person-search completion')
    graph['legend']=dict(geometry='white Free, dark Occupied, gray Unknown; colored stable regions; cyan P=wall-supported bottleneck, magenta L=logical seam',thermal='orange measured observed surface; dark unobserved; no region-color segmentation; green/yellow marks spatial target hypotheses, not human confirmation')
    # Text legend and metric scale use the same crop/scale for both images.
    def decorate(rgb,title):
        max_side=manager.cfg.get('vlm_context_image_size',512);scale=min(4.,float(max_side)/max(rgb.shape[:2]));rgb=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
        canvas=np.full((rgb.shape[0]+44,rgb.shape[1],3),35,np.uint8);canvas[44:]=rgb
        cv2.putText(canvas,title,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(canvas,f'{grid.res/scale:.3f} m/px; +Y up; matched ROI',(5,35),cv2.FONT_HERSHEY_SIMPLEX,.35,(240,240,240),1,cv2.LINE_AA)
        return canvas
    geometry=decorate(geometry,'LiDAR / stable Region IDs / Portal IDs');thermal=decorate(thermal,'Thermal observation history / no Region colors')
    camera=frame['image'].copy()
    if camera.ndim==2:camera=cv2.cvtColor(camera,cv2.COLOR_GRAY2BGR)
    for target in manager.targets.values():
        evidence=target.get('last_evidence',{});box=evidence.get('bbox')
        if not box or len(box)!=4 or abs(target.get('last_seen',-1e9)-frame['stamp'])>.15:continue
        x,y,bw,bh=map(int,box);x0=max(0,x);y0=max(0,y);x1=min(camera.shape[1]-1,x+bw);y1=min(camera.shape[0]-1,y+bh)
        if x1>x0 and y1>y0:
            cv2.rectangle(camera,(x0,y0),(x1,y1),(0,255,255),1);cv2.putText(camera,str(target.get('target_id','')),(x0,max(8,y0-2)),cv2.FONT_HERSHEY_SIMPLEX,.3,(0,255,255),1)
    return dict(images=[('Current monocular thermal frame; colored boxes/IDs are annotations, not temperature or identity',camera),('Thermal Observation BEV; '+graph['legend']['thermal'],cv2.cvtColor(thermal,cv2.COLOR_RGB2BGR)),('LiDAR stable Region BEV; '+graph['legend']['geometry'],cv2.cvtColor(geometry,cv2.COLOR_RGB2BGR))],region_graph=graph,region_version=graph['region_version'],map_timestamp=graph['map_timestamp'],candidate_portal_ids=graph['candidate_portal_ids'],portal_tokens=sorted([portal_token(p) for p in manager.topology.portals if p.get('portal_id') in graph['candidate_portal_ids']],key=lambda t:t[0]),context_digest=hashlib.sha256(json.dumps(graph,sort_keys=True,default=str).encode()).hexdigest()[:16])
