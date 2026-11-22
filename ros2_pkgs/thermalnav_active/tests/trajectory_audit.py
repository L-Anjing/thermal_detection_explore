"""Read-only historical action/odometry audit; no retired policy implementation."""
import collections,json,math

def audit(folder,name):
    actions=[json.loads(x) for x in (folder/f'{name}_actions.jsonl').read_text().splitlines()]
    commands=[json.loads(x) for x in (folder/f'{name}_actions.commands.jsonl').read_text().splitlines()]
    phase=collections.defaultdict(float)
    for a,b in zip(commands,commands[1:]):phase[a['phase']]+=math.dist(a['pose'][:2],b['pose'][:2])
    decisions=[]
    decision_path=folder/f'{name}_actions.decisions.jsonl'
    if decision_path.exists():decisions=[json.loads(x) for x in decision_path.read_text().splitlines()]
    rows=[];last_travel=0.;last_region=None
    for r in actions:
        delta=r.get('travel_m',last_travel)-last_travel;last_travel=r.get('travel_m',last_travel)
        if r['action']!='MOVE' or 'sim_stamp' not in r:continue
        end=r['sim_stamp'];start=end-r['elapsed'];samples=[c for c in commands if start<=c['stamp']<=end]
        distance=sum(math.dist(a['pose'][:2],b['pose'][:2]) for a,b in zip(samples,samples[1:])) if len(samples)>=2 else None
        origin=samples[0]['pose'] if samples else None;destination=r['timing'].get('actual_pose')
        prior=[c['pose'][:2] for c in commands if c['stamp']<start-10.]
        returned=bool(destination and origin and math.dist(origin[:2],destination[:2])>=2. and prior and min(math.dist(destination[:2],p) for p in prior)<.8)
        row=dict(id=r['id'],start_stamp=start,end_stamp=end,start_pose_sample=origin,end_pose=destination,planned_cell=r.get('planned_cell'),planned_yaw=r.get('planned_yaw'),actual_distance_m=distance,distance_source='command_pose_samples; excludes sub-sample motion',feedback_travel_delta_including_idle_m=delta,room_motion_distance_m=r.get('room_feedback',{}).get('distance_m'),predicted_gain_m2=r['predicted_gain_m2'],predicted_transit_gain_m2=r.get('predicted_transit_gain_m2'),predicted_endpoint_gain_m2=r.get('predicted_endpoint_gain_m2'),actual_gain_m2=r['actual_gain_m2'],actual_transit_gain_m2=r.get('transit_gain_m2'),actual_arrival_gain_m2=r.get('arrival_gain_m2'),gain_per_m=None if distance is None else r['actual_gain_m2']/max(.001,distance),predicted_seconds=r['predicted_time_s'],actual_seconds=r['elapsed'],region_id=r.get('region_id'),geometric_patch_changed=last_region is not None and last_region!=r.get('region_id'),returns_to_previously_sampled_position=returned,return_gained_actual_coverage=returned and r['actual_gain_m2']>=.2,other_eligible_local_candidates=None,necessary_transit='geometry_transfer_objective' if r.get('decision_domain')=='geometry_frontier_transfer' else 'not identifiable from historical logs',reason=r['reason'],timing=r['timing'],decision_domain=r.get('decision_domain','visual_nbv'),success=r.get('success'),failure_kind=r.get('kind'),selection_metrics=r.get('efficiency_selection'))
        matches=[d for d in decisions if abs(d['stamp']-start)<3. and d['planner'].get('selected',{}).get('cell')==r.get('planned_cell')]
        if matches and origin:
            d=min(matches,key=lambda d:abs(d['stamp']-start));local=tuple(int(math.floor((v+2.)/4.)) for v in origin[:2])
            selected=d['planner'].get('selected',{});count=sum(tuple(v.get('region_id',()))==local for v in d['eligible_candidates'])
            row.update(other_eligible_local_candidates=None if d['candidates_truncated'] else count-int(tuple(selected.get('region_id',()))==local),decision_stamp=d['stamp'],decision_start_delta_s=start-d['stamp'],decision_candidates_truncated=d['candidates_truncated'],decision_region_source='actual sampled start pose metric patch; not semantic room')
        rows.append(row);last_region=r.get('region_id')
    low=[r for r in rows if r['gain_per_m'] is not None and r['gain_per_m']<.5 and r['decision_domain']=='visual_nbv']
    return dict(rows=rows,censored_actions=[r for r in actions if 'sim_stamp' not in r],gain_split_definition='transit_gain_m2 includes all non-goal-confirmed frames (translation and alignment); arrival is only confirmed goal frames, not every frame near endpoint',phase_distance_m=dict(phase),low_yield_visual_distance_m=sum(r['actual_distance_m'] for r in low),low_yield_visual_gain_m2=sum(r['actual_gain_m2'] for r in low),low_yield_visual_nonfailure_distance_m=sum(r['actual_distance_m'] for r in low if r['success'] or r['failure_kind']=='invalidated'),low_yield_move_ids=[r['id'] for r in low],missing=['Historical decision-time complete candidate sets and their overlap; cannot prove a better local alternative existed.','Exact action-start cumulative odometry distance; sampled distance and feedback interval delta are separately reported.','Semantic room/door identity and necessity of transit are not established.'])

