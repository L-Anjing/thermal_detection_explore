"""Bounded, read-only V1 ranking of existing safe canonical NBV routes.

Areas are m²; target uncertainty gain is converted with target_equivalent_m2.
Future is a discounted opportunity proxy, never a coverage-map write.
"""
import math
import numpy as np
from active_core import wrap

MODES=('baseline','v1_a','v1_b')


def motion_time(points, yaw, goal_yaw, vx, wz, cfg, speed=1.2, yaw_rate=1.5, look_seconds=1.4):
    if cfg.get('nbv_backend','python')=='cpp':
        from cpp_nbv import library
        return library().motion_time(np.asarray(points,float).reshape(-1,2).tolist(),yaw,goal_yaw,vx,wz,cfg,speed,yaw_rate,look_seconds)
    points=np.asarray(points,float).reshape(-1,2)
    delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1)
    delta=delta[length>1e-8];length=length[length>1e-8]
    accel=cfg.get('motion_acceleration_m_s2',.6);angular_accel=cfg.get('motion_angular_acceleration_rad_s2',.8)
    if not len(length):
        angle=abs(wrap(goal_yaw-yaw))
        rotate=max(angle/max(.05,yaw_rate),2*math.sqrt(angle/angular_accel))
        return dict(seconds=max(2.,rotate+look_seconds+abs(vx)/accel),translation_s=0.,initial_align_s=0.,initial_turn_rad=0.,final_turn_rad=angle)
    tangent=np.arctan2(delta[:,1],delta[:,0]);first=abs(wrap(tangent[0]-yaw));last=abs(wrap(goal_yaw-tangent[-1]))
    # A new task enters ALIGN until the original .18 rad tolerance; .65 is
    # only the FOLLOW re-entry threshold, not the initial ALIGN threshold.
    # Interior bends are traversed continuously, not charged as pivot turns.
    align=first>.18
    initial=max(first/max(.05,yaw_rate),2*math.sqrt(first/angular_accel))+abs(wz)/angular_accel if align else 0.
    cap=np.full(len(length)+1,max(.05,min(speed,cfg.get('tracking_cruise_speed_m_s',1.2))))
    for i in range(1,len(length)):
        angle=abs(wrap(tangent[i]-tangent[i-1]));curvature=angle/max(.05,(length[i-1]+length[i])*.5)
        cap[i]=min(cap[i],math.sqrt(.6/max(.001,curvature)),yaw_rate/max(.001,curvature))
    if not align and first>.05:cap[0]=min(cap[0],max(.1,(abs(wz)+angular_accel*.25)*.8/max(.05,first)))
    cap[0]=min(cap[0],0. if align else abs(vx));cap[-1]=0.
    for i,d in enumerate(length):cap[i+1]=min(cap[i+1],math.sqrt(cap[i]**2+2*accel*d))
    for i in range(len(length)-1,-1,-1):cap[i]=min(cap[i],math.sqrt(cap[i+1]**2+2*accel*length[i]))
    translation=0.
    for i,d in enumerate(length):
        # Long sparse segments include an acceleration/cruise/deceleration peak.
        peak=min(speed,math.sqrt(accel*d+(cap[i]**2+cap[i+1]**2)/2))
        ramp=max(0.,(2*peak**2-cap[i]**2-cap[i+1]**2)/(2*accel))
        translation+=(2*peak-cap[i]-cap[i+1])/accel+max(0.,d-ramp)/max(.05,peak)
    final=max(last/max(.05,yaw_rate),2*math.sqrt(last/angular_accel))
    return dict(seconds=max(2.,initial+translation+final+look_seconds),translation_s=translation,initial_align_s=initial,initial_turn_rad=first,final_turn_rad=last)


def adaptive_samples(grid,path,cfg):
    p=np.array([grid.world(c) for c in path]);out=[]
    if len(p)<2:return out
    d=np.diff(p,axis=0);length=np.linalg.norm(d,axis=1);keep=length>1e-8;d=d[keep];p=p[:-1][keep];length=length[keep]
    if not len(length):return out
    arc=np.r_[0.,np.cumsum(length)];yaw=np.arctan2(d[:,1],d[:,0]);total=arc[-1]
    distances=list(np.arange(cfg.get('thermal_path_spacing_m',2.),total,cfg.get('thermal_path_spacing_m',2.)))
    distances += [arc[i] for i in range(1,len(yaw)) if abs(wrap(yaw[i]-yaw[i-1]))>.3]
    distances=sorted(set(distances))
    budget=int(cfg.get('thermal_path_max_samples',6))
    if len(distances)>budget:distances=[distances[i] for i in np.linspace(0,len(distances)-1,budget).astype(int)]
    for s in distances:
        i=min(len(length)-1,max(0,int(np.searchsorted(arc,s,side='right')-1)))
        xy=p[i]+d[i]*(s-arc[i])/length[i]
        angle=abs(wrap(yaw[min(i+1,len(yaw)-1)]-yaw[max(0,i-1)]))
        # Existing coverage has no calibrated blur probability. Explicit bounded
        # planning discount only; do not change measured binary coverage.
        quality=cfg.get('thermal_transit_quality',.65)*math.exp(-angle)
        out.append((xy,float(yaw[i]),quality))
    return out


def thermal_union(weights,covered,resolution):
    return sum(q for (x,y),q in weights.items() if not covered[y,x])*resolution**2


def future_value(grid,v,manager,cfg):
    native=getattr(grid,'_nbv_native',None)
    if native is not None:return native.future(v,manager,cfg)
    occ=grid.occupancy();x,y=v.cell;r=max(1,int(2./grid.res))
    # Only observed first-unknown boundaries count, never hidden floor area.
    boundary={(a,b) for a,b in v._visibility[1] if abs(a-x)<=r and abs(b-y)<=r and occ[b,a]<0 and
              any(0<=a+dx<occ.shape[1] and 0<=b+dy<occ.shape[0] and occ[b+dy,a+dx]==0 for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))}
    if not boundary or occ[y,x]!=0:return 0.
    portal=any(p.get('wall_supported',False) and p.get('traversable',False) and not p.get('tentative',True) and math.dist(p['cell'],v.cell)*grid.res<2.
               for p in getattr(getattr(manager,'topology',None),'portals',[]))
    # Evidence-limited area-equivalent potential, recomputed per frozen map.
    return min(cfg.get('future_cap_m2',4.),len(boundary)*grid.res**2*2.)*(.7 if portal else .35)


def rank(planner,v,grid,pose,raw):
    cfg=planner.cfg;old=dict(v.components);mode=cfg.get('thermal_centric_mode','baseline')
    points=[grid.world(c) for c in v.path]
    model=motion_time(points,pose[2],v.yaw,*getattr(planner,'motion_state',(0.,0.)),cfg,planner.speed,planner.yaw_rate,
                      planner.look_time.predict(0.)['expected_seconds'])
    native=getattr(grid,'_nbv_native',None)
    if native is not None:
        result=native.rank(v,grid,raw,old,model,cfg);accepted=result.pop('accepted')
        v.utility=result['score'];result.update(thermal_centric_mode=mode,motion_time=model)
        v.components.update(result);return accepted
    now=thermal_union(getattr(v,'_thermal_weights',{c:1. for c in v._visibility[0]}),grid.covered,grid.res)
    future=future_value(grid,v,planner.room_manager,cfg) if mode=='v1_b' else 0.
    target=cfg.get('target_equivalent_m2',4.)*raw/(1.+raw)
    expected=now+target+cfg.get('future_weight',.7)*future
    # Time is charged only here. Revisit is a bounded history cost; original
    # risk remains diagnostic and all clearance/rollout checks stay hard gates.
    visits=getattr(planner.room_manager,'traversed_cells',None)
    from path_navigation import route_cells
    cells=route_cells(v.path)
    repeated=sum(bool(visits[y,x]) for x,y in cells)/max(1,len(cells)) if visits is not None else 0.
    revisit=cfg.get('thermal_revisit_penalty',.008)*max(old['revisit'],repeated)
    local=getattr(planner.room_manager,'physical_region',0)
    destination=getattr(planner.room_manager,'destination',0)
    region=planner.room_manager.topology.at(v.cell)
    switch=cfg.get('thermal_switch_penalty',.005) if mode=='v1_b' and local and region not in (local,destination) else 0.
    utility=expected/(model['seconds']+cfg.get('utility_time_floor_s',3.))-revisit-switch
    v.utility=utility
    v.components.update(thermal_centric_mode=mode,baseline_score=old['score'],thermal_gain_now_m2=now,
        future_thermal_value_m2_equivalent=future,target_gain_m2_equivalent=target,expected_task_gain=expected,
        expected_gain_m2=now,known_new_m2=now,unknown_expected_m2=0.,time_seconds=model['seconds'],
        motion_time=model,geometry_area_reward=0.,repeated_path_m=old['path_m']*repeated,revisit_cost=revisit,task_switch_cost=switch,score=utility,
        efficiency_m2_per_s=expected/(model['seconds']+cfg.get('utility_time_floor_s',3.)),uses_efficiency_gate=True,
        gain=now/(now+cfg['gain_scale_m2']),coverage_basis='thermal_calibrated_known_free_quality_union')
    portals=getattr(planner.room_manager.topology,'portals',[])
    v.components['new_topology_opportunity']=bool(mode=='v1_b' and future>cfg['min_gain_m2'] and any(p.get('wall_supported',False) and p.get('traversable',False) and not p.get('tentative',True) and p.get('passed_count',0)==0 and local in p.get('rooms',[]) and region in p.get('rooms',[]) and local!=region and any(math.dist(c,p['cell'])*grid.res<=max(grid.res,p.get('width_m',0.)/2) for c in cells) for p in portals))
    move=v.action=='MOVE'
    minimum=max(cfg['min_gain_m2'],cfg.get('min_move_gain_m2',.45) if move else cfg['min_gain_m2'])
    if move:
        minimum+=cfg.get('thermal_move_gain_per_meter_m2',.15)*old['path_m']
        minimum+=cfg.get('thermal_repeated_gain_per_meter_m2',.20)*old['path_m']*repeated
    # An actual localized inspection or observed new topology may justify travel.
    important=(raw>=cfg.get('thermal_important_inspection_gain',.15) or v.components['new_topology_opportunity'])
    direct=now+target
    productive=(direct>=minimum and direct/(model['seconds']+cfg.get('utility_time_floor_s',3.))>=cfg.get('thermal_min_direct_gain_per_second',.025))
    if important:productive=expected>=cfg['min_gain_m2']
    v.components.update(minimum_direct_gain_m2=minimum,direct_gain_m2=direct,
        productive_task=bool(productive),important_task=bool(important),
        productivity_rejection='' if productive else 'insufficient direct gain for travel/time')
    return bool(productive and expected>=cfg['min_gain_m2'] and utility>cfg['min_score'])


def branch_choice(available,local,destination,cfg=None):
    cfg=cfg or {}
    # Important fresh, localized inspection may preempt; history alone cannot.
    best=max(available,key=lambda k:available[k].utility)
    committed=destination if destination in available else local if local in available else None
    if committed is not None and best!=committed:
        urgent=available[best].components.get('inspection_gain',0.)>=.35
        significant=available[best].utility>2*available[committed].utility+.02
        topology=available[best].components.get('new_topology_opportunity',False)
        # Ordinary search can release the branch when another region is clearly
        # more productive; a small difference still retains the current branch.
        better=available[best].utility>cfg.get('thermal_branch_release_ratio',2.)*available[committed].utility+cfg.get('thermal_branch_release_margin',.03)
        if not (((urgent or topology) and significant) or better):return committed
    return best


def exit_lookahead(planner,grid,pose):
    """Bounded second-leg prediction, used as a nonnegative tie bonus.

    Every bonus uses the actual safe candidate->next route. Unexamined
    candidates retain their one-step utility, never an unfair advantage from
    subtracting a second-leg cost only from the top few candidates.
    """
    from nbv_planner import NBVViewpoint
    from path_navigation import path_signature
    pool=sorted(planner.candidates,key=lambda v:v.utility,reverse=True)
    if len(pool)<2:return
    manager=planner.room_manager;committed=getattr(manager,'destination',0) or getattr(manager,'physical_region',0)
    active=[v for v in pool if manager.topology.at(v.cell)==committed]
    shortlist=active[:2]
    for v in pool:
        if all(v is not old for old in shortlist):shortlist.append(v)
        if len(shortlist)>=3:break
    safe=grid.safe(planner.rotation_radius);budget=6;occ=grid.occupancy()
    views=getattr(planner,'original_views',[])
    for v in shortlist:
        options=[];region=manager.topology.at(v.cell);base=v.utility
        ordered=sorted(pool,key=lambda n:manager.topology.at(n.cell)==region)
        for nxt in ordered:
            if budget<=0:break
            if nxt is v:continue
            same=nxt.cell==v.cell
            if same and abs(wrap(nxt.yaw-v.yaw))<.35:continue
            if not same and math.dist(v.cell,nxt.cell)*grid.res<.8:continue
            route=planner.plan_path(grid,v.cell,nxt.cell,safe);budget-=1
            if not route:continue
            second_pose=planner.observation_pose(grid,pose,v.cell,v.yaw)
            model=getattr(grid,'footprint',None)
            if model is not None and not model.route_free(grid,route,second_pose,nxt.yaw):continue
            second=NBVViewpoint(nxt.cell,nxt.yaw,set(),route,'LOOK' if same else 'MOVE')
            second._visibility,_=planner.execution_visibility(grid,second_pose,second,views,occ)
            first_weights=getattr(v,'_thermal_weights',{})
            native=getattr(grid,'_nbv_native',None)
            if native is None:
                weights={c:max(0.,q-first_weights.get(c,0.)) for c,q in second._thermal_weights.items()}
                marginal=thermal_union(weights,grid.covered,grid.res)
            model=motion_time([grid.world(c) for c in route],v.yaw,nxt.yaw,0.,0.,planner.cfg,planner.speed,planner.yaw_rate,planner.look_time.predict(0.)['expected_seconds'])
            seen_ids={t['target_id'] for t in v.components.get('inspection_terms',[])}
            novel_terms=[t.get('gain',0.) for t in nxt.components.get('inspection_terms',[]) if t['target_id'] not in seen_ids]
            if native is None:
                novel_raw=sum(novel_terms);target=planner.cfg.get('target_equivalent_m2',4.)*novel_raw/(1.+novel_raw)
            future=future_value(grid,second,manager,planner.cfg)
            current_unknown=getattr(v,'_visibility',(set(),set()))[1];next_unknown=second._visibility[1]
            if native is not None:marginal,target,novelty,next_gain=native.next_gain(first_weights,second._thermal_weights,current_unknown,next_unknown,novel_terms,planner.cfg.get('target_equivalent_m2',4.),future,planner.cfg.get('future_weight',.7))
            else:
                novelty=1.-len(current_unknown & next_unknown)/max(1,len(next_unknown))
                next_gain=marginal+target+planner.cfg.get('future_weight',.7)*future*novelty
            paired=(v.components['expected_task_gain']+.25*next_gain)/(v.components['time_seconds']+planner.cfg.get('utility_time_floor_s',3.)+.25*model['seconds'])-v.components['revisit_cost']-v.components.get('task_switch_cost',0.)
            bonus=max(0.,min(.25*max(0.,base),paired-base))
            if planner.cfg.get('nbv_backend','python')=='cpp':
                from cpp_nbv import library
                paired,bonus=library().pair_utility(base,v.components['expected_task_gain'],next_gain,v.components['time_seconds'],model['seconds'],v.components['revisit_cost'],v.components.get('task_switch_cost',0.),planner.cfg.get('utility_time_floor_s',3.))
            options.append((bonus,nxt,model,paired,marginal,target,path_signature(route)))
            if len(options)>=2:break
        if options:
            bonus,nxt,model,paired,marginal,target,signature=max(options,key=lambda t:t[0])
            v.utility=base+bonus
            v.components.update(score=v.utility,exit_lookahead=dict(next_cell=list(nxt.cell),next_yaw=nxt.yaw,next_region=manager.topology.at(nxt.cell),safe_route=True,second_route_signature=signature,time_s=model['seconds'],next_thermal_gain_m2=marginal,next_target_gain_m2_equivalent=target,paired_utility=paired,bonus=bonus,forced_entry_portal=False))
