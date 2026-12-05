"""Fixed-map closed loops with bounded actuator lag; CLI prints measured metrics.

THERMALNAV_NAV_SOURCE selects preserved pre-fix modules for the same replay.
These kinematic replays are separate from Gazebo/contact validation.
"""
import json
import math
import os
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[3]
ROBOT=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())['robot']
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
if os.getenv('THERMALNAV_NAV_SOURCE'):sys.path.insert(0,os.environ['THERMALNAV_NAV_SOURCE'])
from footprint_collision import FootprintGrid,RectFootprint
from nbv_planner import NBVPlanner
from path_navigation import LookaheadTracker,path_signature
from active_core import wrap


def config():
    directory=ROOT/'ros2_pkgs/thermalnav_active/config'
    cfg=yaml.safe_load((directory/'nbv.yaml').read_text())
    cfg.update(yaml.safe_load((directory/'target_aware.yaml').read_text()))
    return cfg


def grid(res=.2,size=100):
    g=FootprintGrid(res,size)
    g.footprint=RectFootprint(ROBOT)
    return g


def scene(name):
    cfg=config();g=grid();xx,yy=np.meshgrid(g.origin+(np.arange(g.size)+.5)*g.res,g.origin+(np.arange(g.size)+.5)*g.res)
    pose=(-3.,.03,0.);goal=g.cell((3.1,.1));yaw=0.;path=None
    free=np.abs(yy)<1.4
    if name in ('narrow','near_wall','blocked'):free=np.abs(yy)<.6
    if name=='near_wall':pose=(-3.,-.245,-.05)
    if name=='corner':
        free=((np.abs(yy)<.6)&(xx<.6))|((np.abs(xx)<.6)&(yy>-.6));goal=g.cell((.1,3.1));yaw=math.pi/2
    if name=='blocked':free&=~((xx>.8)&(xx<1.2))
    g.log[:]=np.where(free,-3.,3.)
    if name.startswith('site'):
        with np.load(Path(__file__).parent/'data/narrow_reconnect_real_bev.npz') as f:
            g=grid(float(f['res']),len(f['occ']));g.origin=float(f['origin']);g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.));pose=tuple(f['pose']);goal=tuple(f['goal'])
        if name=='site_reference':
            anchor=((pose[0]-g.origin)/g.res-.5,(pose[1]-g.origin)/g.res-.5)
            path=[anchor,(270,238),goal]
    if name=='historic_bend':
        with np.load(Path(__file__).parent/'data/turn_slew_stall_real_bev.npz') as f:
            g=grid(float(f['res']),len(f['occ']));g.origin=float(f['origin']);g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.));pose=tuple(f['replay_pose']);goal=tuple(f['goal']);yaw=float(f['goal_yaw']);path=f['path'].tolist()
    return g,pose,goal,yaw,path,cfg


def body_clearance(g,pose):
    """Euclidean raw tyre rectangle to full blocked cell squares, in metres."""
    m=g.footprint;x,y,yaw=pose[:3];r=2.;a=g.cell((x-r,y-r));b=g.cell((x+r,y+r))
    y0=max(0,a[1]);y1=min(g.size,b[1]+1);x0=max(0,a[0]);x1=min(g.size,b[0]+1)
    iy,ix=np.where(~(g.log[y0:y1,x0:x1]<=-.8))
    if not len(ix):return None
    centres=np.column_stack((g.origin+(ix+x0+.5)*g.res,g.origin+(iy+y0+.5)*g.res));h=g.res/2
    c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
    corners=np.array([[-m.length/2,-m.width/2],[-m.length/2,m.width/2],[m.length/2,m.width/2],[m.length/2,-m.width/2]])@rotation.T+[x,y]
    corner_to_cell=np.linalg.norm(np.maximum(np.abs(corners[:,None,:]-centres[None,:,:])-h,0.),axis=2).min()
    cell_corners=(centres[:,None,:]+np.array([[-h,-h],[-h,h],[h,h],[h,-h]])).reshape(-1,2)
    local=(cell_corners-[x,y])@rotation
    cell_to_body=np.linalg.norm(np.maximum(np.abs(local)-[m.length/2,m.width/2],0.),axis=1).min()
    return 0. if not m.pose_free(g,pose,extra=-m.margin) else float(min(corner_to_cell,cell_to_body))


def replay(name):
    g,pose,goal,yaw,path,cfg=scene(name);planner=NBVPlanner(cfg);g.navigation_pose=pose
    before=g.log.copy();path=path or planner.plan_path(g,g.cell(pose),goal,g.safe(g.footprint.inscribed))
    m=g.footprint;tracker=LookaheadTracker(cfg,1.2,1.5);tracker.begin(yaw,bool(path))
    body=omega=0.
    if name=='historic_bend':
        with np.load(Path(__file__).parent/'data/turn_slew_stall_real_bev.npz') as f:
            tracker.phase='FOLLOW';tracker.route_id=path_signature(path);tracker.progress=float(f['progress']);tracker.follow_seconds=1.
            tracker.v=float(f['requested_speed']);tracker.w=float(f['requested_w']);body=float(f['body_speed']);omega=float(f['body_w'])
    dt=.05;errors=[];heading_errors=[];clearances=[];reasons=Counter();distance=stopped=moving=0.;collisions=violations=replans=0;success=False;stuck=False;stationary=0.;origin=pose
    if not path:reasons['path_unreachable']+=1
    for step in range(1600 if path else 0):
        g.navigation_pose=pose;safe=g.safe(m.inscribed)
        v,w=tracker.step_route(g,pose,path,safe,True,body,omega,dt=dt)
        diag=tracker.diagnostic
        if tracker.path_blocked:
            reasons[diag.get('reason','unspecified_path_blocked')]+=1;v=w=0.;replans+=1
            new=planner.plan_path(g,g.cell(pose),goal,safe)
            if not new:reasons['path_unreachable']+=1;break
            path=new;tracker.begin(yaw,True)
        if not m.rollout_free(g,pose,v,w,body,omega):
            reasons['command_sweep_blocked']+=1;v=w=0.
        body+=max(-.6*dt,min(.6*dt,(v-body)*dt/.2))
        omega+=max(-.8*dt,min(.8*dt,(w-omega)*dt/.2))
        mid=pose[2]+omega*dt/2;next_pose=(pose[0]+body*math.cos(mid)*dt,pose[1]+body*math.sin(mid)*dt,wrap(pose[2]+omega*dt))
        distance+=math.dist(pose[:2],next_pose[:2]);pose=next_pose
        stationary=stationary+dt if abs(body)<.01 and abs(omega)<.02 else 0.
        stopped+=dt if abs(body)<.02 else 0.;moving+=dt if abs(body)>=.02 else 0.
        collisions+=int(not m.pose_free(g,pose,extra=-m.margin));violations+=int(not m.pose_free(g,pose))
        if 'cross_track_error_m' in diag:errors.append(diag['cross_track_error_m'])
        if tracker.phase=='FOLLOW' and not diag.get('alignment') and 'heading_error_rad' in diag:heading_errors.append(abs(diag['heading_error_rad']))
        if step%4==0:
            gap=body_clearance(g,pose)
            if gap is not None:clearances.append(gap)
        if tracker.phase=='LOOK':success=True;break
        if stationary>=8.:stuck=True;break
    np.testing.assert_array_equal(before,g.log)
    elapsed=(step+1)*dt if path else 0.
    return dict(case=name,success=success,expected_block=name=='blocked',safe_rejection=(not path and name=='blocked'),stuck=int(stuck or (not success and name!='blocked')),path_blocked_count=sum(reasons[k] for k in ('remaining_path_blocked','reference_path_blocked','lookahead_chord_blocked','connection_unexecutable')),path_unreachable_count=reasons['path_unreachable'],replanning_count=replans,stopped_s=stopped,elapsed_s=elapsed,travel_m=distance,average_motion_speed_m_s=distance/moving if moving else 0.,tracking_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,tracking_p95_m=float(np.percentile(errors,95)) if errors else None,heading_p95_rad=float(np.percentile(heading_errors,95)) if heading_errors else None,minimum_body_clearance_m=min(clearances) if clearances else None,collision_samples=collisions,safety_violation_samples=violations,reasons=dict(reasons),final_pose=pose,goal_xy=g.world(goal),map_unchanged=True)


CASES=('straight','narrow','corner','near_wall','site','site_reference','historic_bend','blocked')

def test_fixed_map_navigation_closed_loops():
    for name in CASES:
        result=replay(name)
        assert result['success'] or result['safe_rejection'],result
        assert result['collision_samples']==result['safety_violation_samples']==0,result
        assert result['map_unchanged']


def test_continuous_start_and_connector_extension_preserve_full_margin():
    from unittest.mock import patch
    from active_core import astar
    g,pose,goal,yaw,_,cfg=scene('site');g.navigation_pose=pose;model=g.footprint;safe=g.safe(model.inscribed)
    assert model.pose_free(g,pose)
    assert not model.mask(g)[g.cell(pose)[1],g.cell(pose)[0]]
    before=g.log.copy();planner=NBVPlanner(dict(cfg,navigation_connector_max_m=1.2))
    assert not planner.plan_path(g,g.cell(pose),goal,safe)
    assert planner.path_diagnostic['reason']=='connection_unexecutable'
    with patch.object(model,'route_free',side_effect=AssertionError('identical failed search repeated')):
        assert not planner.plan_path(g,g.cell(pose),goal,safe)
        assert planner.path_diagnostic['cached']
    # Frame churn without Free/non-Free changes keeps the memo valid.
    g.frames+=1
    assert not planner.plan_path(g,g.cell(pose),goal,safe)
    assert planner.path_diagnostic['cached']
    # A failure under a stricter search mask must not poison its fallback.
    restricted=safe.copy();restricted[238,270]=False
    fallback=NBVPlanner(dict(cfg,navigation_connector_max_m=2.))
    assert not fallback.plan_path(g,g.cell(pose),goal,restricted)
    assert fallback.plan_path(g,g.cell(pose),goal,safe)
    planner.cfg['navigation_connector_max_m']=2.
    path=planner.plan_path(g,g.cell(pose),goal,safe)
    assert path and planner.path_diagnostic['reason']=='expanded_connection'
    assert model.margin==.05
    assert model.route_free(g,path,pose,math.atan2(*(np.array(g.world(path[-1]))-g.world(path[-2]))[::-1]))
    np.testing.assert_array_equal(before,g.log)


def test_reference_block_and_cross_track_have_distinct_reasons():
    g,pose,goal,yaw,_,cfg=scene('narrow');g.navigation_pose=pose
    path=NBVPlanner(cfg).plan_path(g,g.cell(pose),goal,g.safe(g.footprint.inscribed))
    tracker=LookaheadTracker(cfg,1.2,1.5);tracker.begin(yaw,True)
    c=g.cell((1.,.1));g.log[c[1],c[0]]=3.;g.frames+=1
    assert tracker.step_route(g,pose,path,g.safe(g.footprint.inscribed),True)==(0.,0.)
    assert tracker.diagnostic['reason']=='reference_path_blocked'
    g,pose,goal,yaw,_,cfg=scene('straight');g.navigation_pose=pose
    path=NBVPlanner(cfg).plan_path(g,g.cell(pose),goal,g.safe(g.footprint.inscribed))
    tracker=LookaheadTracker(cfg,1.2,1.5);tracker.begin(yaw,True)
    off=(pose[0],pose[1]+.6,pose[2])
    assert tracker.step_route(g,off,path,g.safe(g.footprint.inscribed),True)==(0.,0.)
    assert tracker.diagnostic['reason']=='cross_track_replan'


def world_shapes(path):
    """Evaluation-only static collision primitives at chassis height (XY)."""
    import xml.etree.ElementTree as ET
    def pose(element):return np.array(list(map(float,element.findtext('pose','0 0 0 0 0 0').split())))
    def compose(a,b):
        assert not np.any(np.abs(a[3:5])>1e-8) and not np.any(np.abs(b[3:5])>1e-8), 'tilted evaluation obstacle unsupported'
        c,s=math.cos(a[5]),math.sin(a[5]);out=a+b;out[:2]=a[:2]+np.array([[c,-s],[s,c]])@b[:2];return out
    shapes=[]
    for model in ET.parse(path).getroot().findall('./world/model'):
        for link in model.findall('link'):
            base=compose(pose(model),pose(link))
            for collision in link.findall('collision'):
                p=compose(base,pose(collision));geom=collision.find('geometry')
                if geom.find('box') is not None:
                    size=np.array(list(map(float,geom.findtext('box/size').split())))
                    if p[2]+size[2]/2<=.02 or p[2]-size[2]/2>=.35:continue
                    c,s=math.cos(p[5]),math.sin(p[5]);corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*size[:2]/2
                    shapes.append(('box',corners@np.array([[c,s],[-s,c]])+p[:2]))
                elif geom.find('cylinder') is not None:
                    length=float(geom.findtext('cylinder/length'))
                    if p[2]+length/2<=.02 or p[2]-length/2>=.35:continue
                    shapes.append(('circle',(p[:2],float(geom.findtext('cylinder/radius')))))
                else:raise ValueError('unsupported evaluation collision primitive')
    return shapes


def world_body_clearance(pose,shapes):
    import cv2
    x,y,yaw=pose[:3];c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
    model=RectFootprint(ROBOT)
    half=np.array([model.length,model.width])/2
    body=(np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*half)@rotation.T+[x,y]
    contour=body.astype(np.float32);minimum=float('inf')
    for kind,shape in shapes:
        if kind=='circle':
            centre,radius=shape;local=(centre-[x,y])@rotation
            gap=max(0.,float(np.linalg.norm(np.maximum(np.abs(local)-half,0.)))-radius)
        else:
            poly=shape.astype(np.float32)
            if cv2.intersectConvexConvex(contour,poly)[0]>0:gap=0.
            else:
                gap=min(abs(cv2.pointPolygonTest(poly,tuple(map(float,p)),True)) for p in body)
                gap=min(gap,min(abs(cv2.pointPolygonTest(contour,tuple(map(float,p)),True)) for p in shape))
        minimum=min(minimum,gap)
    return minimum


def analyze_simulation(folder):
    """Use actual odometry where available; flag legacy 1 Hz trace estimates."""
    def records(path):
        rows=[];previous=-math.inf
        for line in path.read_text().splitlines() if path.exists() else []:
            row=json.loads(line);stamp=row.get('stamp',row.get('sim_stamp',previous))
            if stamp<previous-2.:rows=[]
            rows.append(row);previous=stamp
        return rows
    traces=records(folder/'actions.execution.jsonl');actions=records(folder/'actions.jsonl')
    moves=[a for a in actions if a['action']=='MOVE' and not a.get('censored')]
    odom_file=folder/'motion_samples.json'
    samples=json.loads(odom_file.read_text()).get('navigation_odom',[]) if odom_file.exists() else []
    sampled_odom=bool(samples)
    if not samples:samples=[dict(stamp=r['stamp'],pose=r['pose'],v=r['linear_speed'],w=r['angular_speed_reported'],phase=r['phase'],action_id=r['id']) for r in traces]
    summary=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else {}
    shapes=world_shapes(ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world') if summary.get('scene')=='teaching_building' else None
    paths={};events=iter(traces);pending=next(events,None);errors=[];headings=[];clearance=[];replans=0;stopped=follow_stopped=moving=distance=0.;collisions=0;last_stamp=None;last_pose=None
    for sample in samples:
        stamp=sample['stamp']
        while pending is not None and pending['stamp']<=stamp:
            if pending.get('path'):paths[pending['id']]=np.asarray(pending['path'],float)*.2-52.+.1
            pending=next(events,None)
        dt=0. if last_stamp is None else max(0.,min(.3 if sampled_odom else 1.5,stamp-last_stamp));last_stamp=stamp
        stopped+=dt if sample['v']<.02 else 0.;moving+=dt if sample['v']>=.02 else 0.
        follow_stopped+=dt if sample['phase']=='FOLLOW' and sample['v']<.02 else 0.
        if last_pose is not None:distance+=math.dist(last_pose[:2],sample['pose'][:2])
        last_pose=sample['pose']
        if shapes is not None:
            gap=world_body_clearance(sample['pose'],shapes);clearance.append(gap);collisions+=int(gap<=1e-6)
        path=paths.get(sample['action_id'])
        if sample['phase']=='FOLLOW' and path is not None and len(path)>1:
            delta=np.diff(path,axis=0);fraction=np.clip(np.sum((np.array(sample['pose'][:2])-path[:-1])*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-12),0.,1.)
            distances=np.linalg.norm(path[:-1]+fraction[:,None]*delta-np.array(sample['pose'][:2]),axis=1);index=int(np.argmin(distances));errors.append(float(distances[index]))
            headings.append(abs(wrap(sample['pose'][2]-math.atan2(delta[index,1],delta[index,0]))))
    reasons=Counter(r.get('tracking',{}).get('reason') for r in traces)
    summary=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else {}
    result=dict(navigation_success=sum(bool(a['success']) for a in moves),ended_navigation=len(moves),stuck_count=sum('blocked' in a.get('reason','') or 'stall' in a.get('reason','') or 'timeout' in a.get('reason','') for a in moves),remaining_path_blocked_count=reasons['remaining_path_blocked'],reference_path_blocked_count=reasons['reference_path_blocked'],path_unreachable_count=sum('replan blocked' in a.get('reason','') or 'unreachable' in a.get('reason','') for a in moves),replanning_count=sum(r['event']=='route_replan' for r in traces),tracking_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,tracking_p95_m=float(np.percentile(errors,95)) if errors else None,minimum_world_body_clearance_xy_m=min(clearance) if clearance else None,world_body_overlap_samples=collisions if shapes is not None else None,stopped_s=stopped,follow_stopped_s=follow_stopped,average_motion_speed_m_s=distance/moving if moving else 0.,odom_samples=len(samples),metric_source='10 Hz actual Gazebo model odometry' if sampled_odom else 'legacy ~1 Hz execution trace; stop/speed estimates',clearance_basis=('actual tyre rectangle XY vs static world collision boxes/cylinders in z=0.02..0.35 m band; not 3D clearance' if shapes is not None else 'NOT TESTED: no complete primitive collision geometry for this scene'),contact_messages=summary.get('counts',{}).get('contact_messages'),contact_samples=summary.get('counts',{}).get('contacts'),vlm_requests=summary.get('event_vlm',{}).get('requests',0))
    result['heading_error_p95_rad']=float(np.percentile(headings,95)) if headings else None
    result['productive_preemptions']=sum(a.get('kind')=='productive_preemption' for a in moves)
    result['censored_moves']=sum(a['action']=='MOVE' and bool(a.get('censored')) for a in actions)
    measured=[r['map_body_clearance_m'] for r in samples if r.get('map_body_clearance_m') is not None and r['phase']=='FOLLOW']
    result['minimum_measured_body_clearance_m']=min(measured) if measured else None
    result['moving_inflated_footprint_violation_samples']=sum(r.get('inflated_footprint_free') is False and r['v']>.02 and r['phase']=='FOLLOW' for r in samples) if measured else None
    return result


if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(analyze_simulation(Path(sys.argv[1])),indent=2))
    else:
        results=[replay(name) for name in CASES]
        print(json.dumps(dict(cases=results),indent=2))
