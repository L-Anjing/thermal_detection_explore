#!/usr/bin/env python3
"""Independent ROS/physics alignment and existing HIMLoco stderr evidence."""
import gzip,json,math,re,sqlite3,xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'log/align_clearance_v352'

def read_text(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt',errors='replace') as f:return f.read()
    if path.exists():return path.read_text(errors='replace')
    with gzip.open(str(path)+'.gz','rt',errors='replace') as f:return f.read()

@lru_cache(maxsize=1)
def joint_limits():
    db=sqlite3.connect(ROOT/'log/footprint_v351/scans.sqlite')
    xml=next(json.loads(x[0])['xml'] for x in db.execute('select meta from frames where stamp is null') if json.loads(x[0]).get('event')=='robot_description');db.close()
    root=ET.fromstring(xml)
    return {j.get('name'):{k:float(j.find('limit').get(k)) for k in ('lower','upper','effort')} for j in root.findall('joint') if j.get('type')=='revolute'}

def integrate(rows,key,start,end,field):
    q=sorted((r['stamp'],field(r['data'])) for r in rows if r['topic']==key and r['stamp'] is not None)
    result=0.
    for (t,v),(u,_) in zip(q,q[1:]):result+=max(0.,min(end,u)-max(start,t))*v
    return result

def rl_lines(path):
    result=[]
    pattern=re.compile(r'hips q/cmd FL ([-\d.]+)/([-\d.]+) FR ([-\d.]+)/([-\d.]+) RL ([-\d.]+)/([-\d.]+) RR ([-\d.]+)/([-\d.]+) thighFL ([-\d.]+)/([-\d.]+) cmd=\(([-\d.]+),([-\d.]+),([-\d.]+)\)')
    for i,line in enumerate(read_text(path).splitlines()):
        match=pattern.search(line)
        if match:
            v=[float(x) for x in match.groups()];result.append(dict(line=i+1,q=v[:10:2],qcmd=v[1:10:2],command=v[10:13]))
    return result

@lru_cache(maxsize=1)
def robot_xml():
    db=sqlite3.connect(ROOT/'log/footprint_v351/scans.sqlite')
    xml=next(json.loads(x[0])['xml'] for x in db.execute('select meta from frames where stamp is null') if json.loads(x[0]).get('event')=='robot_description');db.close();return xml


def envelope(active,world_from_odom):
    from analyze_robot_collision import collision_points
    radii=[];sweep=[];initial=np.array(active[0]['position'])
    # 10Hz subset of the 20Hz physics trace; this is empirical coverage only.
    for row in active[::2]:
        q=(world_from_odom.inv()*Rotation.from_quat(row['quaternion'])).as_quat()
        points,_,_=collision_points(robot_xml(),{j['name']:j['q'] for j in row['joints']},q)
        xy=points[:,:2];shift=world_from_odom.inv().apply(np.array(row['position'])-initial)[:2]
        radii.append(float(np.linalg.norm(xy,axis=1).max()));sweep.append(float(np.linalg.norm(xy+shift,axis=1).max()))
    return dict(samples=len(radii),sampled_current_base_radius_range_m=[min(radii),max(radii)],sampled_sweep_about_start_radius_m=max(sweep),frame='planning odom XY, physical pose/joints; offline fixed SE3 alignment',complete_dynamic_envelope_certified=False)

def case(label):
    result=json.loads((OUT/(label+'_result.json')).read_text());start=result.get('sent');end=result.get('stop_stamp')
    if start is None or end is None:return dict(result=result,classification='NOT_TESTED_no_motion_sent')
    rows=[json.loads(x) for x in read_text(OUT/(label+'_ros.jsonl')).splitlines()];physics=[json.loads(x) for x in read_text(OUT/(label+'_physics.jsonl')).splitlines()];active=[r for r in physics if start<=r['stamp']<=end]
    q=np.array([r['quaternion'] for r in active]);t=np.array([r['stamp'] for r in active]);position=np.array([r['position'] for r in active]);angles=np.unwrap(Rotation.from_quat(q).as_euler('xyz')[:,2]);duration=t[-1]-t[0]
    cmd=integrate(rows,'cmd',start,end,lambda d:d['wz']);bridge=integrate(rows,'bridge',start,end,lambda d:-d['rx'])
    lio=[r for r in rows if r['topic']=='lio' and t[0]<=r['stamp']<=t[-1]]
    phys_t=np.array([r['stamp'] for r in physics]);phys_q=Rotation.from_quat([r['quaternion'] for r in physics]);phys_pos=np.array([r['position'] for r in physics]);ts=np.array([r['stamp'] for r in lio]);pq=Slerp(phys_t,phys_q)(ts);pp=np.stack([np.interp(ts,phys_t,phys_pos[:,i]) for i in range(3)],axis=1);oq=Rotation.from_quat([r['data']['quaternion'] for r in lio]);op=np.array([r['data']['position'] for r in lio]);R=pq[0]*oq[0].inv();T=pp[0]-R.apply(op[0]);pos_error=np.linalg.norm(R.apply(op)+T-pp,axis=1);rot_error=(pq.inv()*(R*oq)).magnitude()
    contacts=set(tuple(c) for r in active for c in r['contacts']);nonfloor=[c for c in contacts if not any('FloorB_01_001' in name for name in c)];bodyfloor=[c for c in contacts if any('FloorB_01_001' in name for name in c) and any('robot0' in name and 'foot_collision' not in name for name in c)]
    limits=joint_limits();pre=[v for r in active for v in r['joints'] if 'pre_torque' in v and v['name'] in limits]
    clipped=sum(abs(v['pre_torque'])>=.99*limits[v['name']]['effort'] for v in pre)
    near_limit=sum(min(v['q']-limits[v['name']]['lower'],limits[v['name']]['upper']-v['q'])<.01 for r in active for v in r['joints'] if v['name'] in limits)
    forces=np.array([[v['torque'] for v in r['joints']] for r in active]);vel=np.array([[v['dq'] for v in r['joints']] for r in active]);fourfeet=sum(len({name.split('::')[1] for pair in r['contacts'] for name in pair if name.startswith('robot0::') and '_foot::' in name})==4 for r in active)/max(1,len(active))
    log=next((OUT/'runtime').glob(label+'_*/Gazebo_RViz.log*'));rl=rl_lines(log);turn=[r for r in rl if abs(r['command'][2])>=.3]
    evidence=[r['data'] for r in rows if r['topic']=='evidence' and start<=r['stamp']<=end];cmd_received=[r for r in rows if r['topic']=='cmd' and start<=r['stamp']<=end];bridge_received=[r for r in rows if r['topic']=='bridge' and start<=r['stamp']<=end]
    odom=[r for r in rows if r['topic']=='odom' and start<=r['stamp']<=end];reported=[r['data']['angular_velocity'][2] for r in odom if 'angular_velocity' in r['data']]
    return dict(empirical_collision_envelope=envelope(active,R),label=label,reason=result['reason'],sent=start,stop=end,rotation_target_reached='target reached' in result['reason'] or 'translation phase' in result['reason'],duration_s=duration,physical_yaw_change_rad=float(angles[-1]-angles[0]),physical_mean_yaw_rate=float((angles[-1]-angles[0])/duration),physical_xy_displacement_m=float(np.linalg.norm(position[-1,:2]-position[0,:2])),physical_max_displacement_m=float(np.linalg.norm(position[:,:2]-position[0,:2],axis=1).max()),physical_base_z_range=[float(position[:,2].min()),float(position[:,2].max())],cmd_yaw_integral_rad=cmd,bridge_yaw_integral_rad=bridge,physical_to_bridge_yaw_ratio=float((angles[-1]-angles[0])/bridge) if abs(bridge)>.01 else None,bridge_parameters=result.get('bridge_parameters'),cmd_high_yaw_fraction=integrate(rows,'cmd',start,end,lambda d:float(abs(d['wz'])>=.3))/(end-start),bridge_high_yaw_fraction=integrate(rows,'bridge',start,end,lambda d:float(abs(d['rx'])>=.3))/(end-start),bridge_max_commanded_linear_mps=max((abs(r['data']['ly'])+abs(r['data']['lx']) for r in bridge_received),default=0.),cmd_samples=len(cmd_received),bridge_samples=len(bridge_received),velocity_publishers=result['velocity_publishers'],pre_torque_near_limit_fraction=None if not pre else clipped/len(pre),joint_position_near_limit_samples=near_limit,physics_joint_velocity_rms=float(np.sqrt(np.mean(vel**2))),post_update_motor_force_command_rms=float(np.sqrt(np.mean(forces**2))),pre_update_motor_force_command_rms=None if 'pre_torque' not in active[0]['joints'][0] else float(np.sqrt(np.mean([[v['pre_torque']**2 for v in r['joints']] for r in active]))),joint_effort_feedback_rms=float(np.sqrt(np.mean([v*v for r in rows if r['topic']=='joints' and start<=r['stamp']<=end for v in r['data']['effort']]))),contact_sensor_components_min=min(r['contact_sensor_components'] for r in active),contacts=[list(c) for c in contacts],nonfloor_contacts=nonfloor,body_floor_contacts=bodyfloor,four_feet_contact_fraction=fourfeet,lio_aligned_position_error_max_m=float(pos_error.max()),lio_aligned_rotation_error_max_rad=float(rot_error.max()),reported_odom_angular_z_mean=None if not reported else float(np.mean(reported)),reported_odom_angular_samples=len(reported),moving_unsafe_samples=sum(not r['verified_safe'] and r['moving'] for r in evidence),rl_internal_turn_samples=len(turn),rl_internal_turn_commands=[r['command'] for r in turn],rl_hip_target_std=None if not turn else np.std([r['qcmd'][:4] for r in turn],axis=0).tolist(),rl_hip_tracking_error_mean=None if not turn else float(np.mean(np.abs(np.array([r['q'][:4] for r in turn])-np.array([r['qcmd'][:4] for r in turn])))),limits=['PostUpdate force-command zero is not zero actuation. Use PreUpdate torque where available and measured joint effort; existing stderr supplies partial policy target joints.','Existing RL stderr has no sim stamp; local tests contain one turn episode and are not given millisecond alignment.','First A1/A2 records lack reported odom twist; LIO quaternion changes and IMU/physical state are retained.'])

def historical():
    f=ROOT/'log/exploration_value_v35';rl=rl_lines(f/'runtime/thermalnav_start.tHJqRQ/Gazebo_RViz.log');commands=[json.loads(x) for x in (f/'optimized_actions.commands.jsonl').read_text().splitlines()];t=np.array([x['stamp'] for x in commands]);v=np.array([[x['vx'],0.,x['wz']] for x in commands]);observed=np.array([x['command'] for x in rl]);offsets=np.arange(20.,36.,.01);cost=[]
    for offset in offsets:
        rt=offset+np.arange(len(rl))*.5;sel=(rt>=t[0])&(rt<=350.);ix=np.clip(np.searchsorted(t,rt[sel],side='right')-1,0,len(t)-1);cost.append(float(np.mean(np.minimum(np.abs(observed[sel]-v[ix]),.4))))
    offset=float(offsets[int(np.argmin(cost))]);episode=[dict(r,inferred_sim_stamp=offset+i*.5) for i,r in enumerate(rl) if 274.024<=offset+i*.5<=286.024];turn=[x for x in episode if abs(x['command'][2])>=.3]
    return dict(source=str(f/'runtime/thermalnav_start.tHJqRQ/Gazebo_RViz.log'),cadence_seconds=.5,cadence_basis='100 run calls at configured controller update_rate=200 Hz',fitted_first_sample_stamp=offset,clipped_command_sequence_error=min(cost),episode=episode,turn_internal_samples=len(turn),hip_target_std=None if not turn else np.std([x['qcmd'][:4] for x in turn],axis=0).tolist(),limits=['Historical RL lines lack timestamps. Cadence/command-sequence alignment is approximate (at least ±0.5s), not exact causal contact evidence. 2Hz partial joint targets may alias gait cycles and do not prove all policy outputs were static.'])

def main():
    data=dict(cases={p.stem.replace('_result',''):case(p.stem.replace('_result','')) for p in OUT.glob('*_result.json')},historical=historical());(OUT/'execution.json').write_text(json.dumps(data))
    for k,d in data['cases'].items():print(k,{x:d.get(x) for x in ('reason','classification','duration_s','physical_yaw_change_rad','physical_xy_displacement_m','cmd_yaw_integral_rad','bridge_yaw_integral_rad','physical_to_bridge_yaw_ratio','nonfloor_contacts','body_floor_contacts','lio_aligned_position_error_max_m','lio_aligned_rotation_error_max_rad')})
    print('Historical fit',data['historical']['fitted_first_sample_stamp'],data['historical']['turn_internal_samples'],data['historical']['hip_target_std'])
if __name__=='__main__':main()
