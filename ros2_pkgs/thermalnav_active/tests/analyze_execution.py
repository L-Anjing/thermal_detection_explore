#!/usr/bin/env python3
"""Join measured actions, decision-time candidates and sampled execution.
No simulator truth or counterfactual execution benefit is inferred.
"""
import json,math,collections,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from trajectory_audit import audit

def activity(folder,name):
    stages=[json.loads(x) for x in (folder/f'{name}_actions.commands.stages.jsonl').read_text().splitlines()]
    duration=collections.defaultdict(float);anchor=None;area=0.;no_gain=0.
    for a,b in zip(stages,stages[1:]):
        if a['stamp'] is None or b['stamp'] is None:continue
        duration[a['action']]+=max(0.,b['stamp']-a['stamp'])
    for s in stages:
        if s['stamp'] is None:continue
        if anchor is None:anchor=s['stamp'];area=s['coverage_m2']
        no_gain=max(no_gain,s['stamp']-anchor)
        if s['coverage_m2']-area>=.2-1e-7:anchor=s['stamp'];area=s['coverage_m2']
    return dict(sampled_state_seconds=dict(duration),sampled_move_look_seconds=duration['MOVE']+duration['LOOK'],max_without_cumulative_point2_gain_seconds=no_gain,stage_counts=dict(collections.Counter(s['stage'] for s in stages)),last_stage=stages[-1] if stages else None)

def analyze(folder,name):
    acts=[json.loads(x) for x in (folder/f'{name}_actions.jsonl').read_text().splitlines()]
    cmds=[json.loads(x) for x in (folder/f'{name}_actions.commands.jsonl').read_text().splitlines()]
    decisions=[json.loads(x) for x in (folder/f'{name}_actions.decisions.jsonl').read_text().splitlines()]
    evidence=audit(folder,name);rows=[]
    trace_path=folder/f'{name}_actions.execution.jsonl'
    traces=[json.loads(x) for x in trace_path.read_text().splitlines()] if trace_path.exists() else []
    for i,a in enumerate(acts):
        if 'sim_stamp' not in a:continue
        start=a['sim_stamp']-a['elapsed'];matches=[d for d in decisions if abs(d['stamp']-start)<3. and d['planner'].get('selected',{}).get('cell')==a.get('planned_cell')]
        d=min(matches,key=lambda x:abs(x['stamp']-start)) if matches else None
        samples=[x for x in cmds if start<=x['stamp']<=a['sim_stamp']]
        distance=sum(math.dist(x['pose'][:2],y['pose'][:2]) for x,y in zip(samples,samples[1:]))
        phases=collections.defaultdict(float)
        for x,y in zip(samples,samples[1:]):phases[x['phase']]+=max(0.,y['stamp']-x['stamp'])
        nxt=next((b for b in acts[i+1:] if 'planned_cell' in b),None)
        rows.append(dict(id=a['id'],action=a['action'],success=a['success'],reason=a['reason'],start_stamp=start,end_stamp=a['sim_stamp'],decision_pose=None if d is None else d['pose'],planned_path_m=None if d is None else d['planner'].get('selected',{}).get('path_m'),planned_path_cells=None,sampled_actual_distance_m=distance,actual_gain_m2=a['actual_gain_m2'],gain_split=dict(non_goal_confirmed_including_alignment=a.get('transit_gain_m2'),goal_confirmed=a.get('arrival_gain_m2')),predicted_gain_m2=a['predicted_gain_m2'],phase_sampled_seconds=dict(phases),timing=a['timing'],remaining_gain_probe=a.get('remaining_gain_probe'),next_goal=None if nxt is None else dict(id=nxt['id'],action=nxt['action'],cell=nxt['planned_cell'],yaw=nxt.get('planned_yaw')),other_decision_candidates=None if d is None else len(d['eligible_candidates'])-1,candidate_context_is_from_selection_not_cancellation=True,active_replanning_class='measured_information_preemption' if a['action']=='MOVE' and a.get('kind')=='invalidated' and a.get('actual_gain_m2',0)>=.2 else a.get('kind'),cancellation_time_alternatives_known=False))
    for row in rows:
        events=[t for t in traces if t['id']==row['id']]
        begin=next((t for t in events if t['event']=='begin'),None)
        if begin:
            row['planned_path_cells']=begin.get('path')
            row['decision_pose']=begin['pose']
        row['execution_events']=events
    pre=[r for r in rows if r['active_replanning_class']=='measured_information_preemption']
    return dict(actions=rows,information_preemptions=dict(count=len(pre),sampled_distance_m=sum(r['sampled_actual_distance_m'] for r in pre),actual_gain_m2=sum(r['actual_gain_m2'] for r in pre),predicted_gain_m2=sum(r['predicted_gain_m2'] for r in pre),near_arrival_count=sum(r['timing'].get('last_position_error_m',1e9)<=.35 for r in pre)),low_yield=evidence,missing=['Full A* polylines exist only where begin/replan execution events were recorded; historical missing paths are never reconstructed from the final map.','remaining_gain_probe records exact cancellation checks only in new logs; fresh alternative scores at cancellation remain unavailable, so selection-time sets cannot prove premature cancellation.','Non-goal-confirmed coverage includes alignment, not just FOLLOW; semantic necessity of transit is unverified.'])

def main():
    root=Path(__file__).resolve().parents[3];out=root/'log/execution_v341';result={}
    for name in ('optimized','baseline','room'):result[name]=analyze(root/'log/local_efficiency_v34',name)
    if (out/'optimized_actions.jsonl').exists():
        result['v341']=analyze(out,'optimized')
    for key,row in result.items():
        folder=out if key=='v341' else root/'log/local_efficiency_v34'
        name='optimized' if key=='v341' else key
        row['activity']=activity(folder,name)
        lines=(folder/f'{name}_console.log').read_text().splitlines()
        raw=next((x.split(' ',1)[1] for x in reversed(lines) if x.startswith('GAZEBO_RESULT ')),None)
        row['closed_loop_result']=None if raw is None else json.loads(raw)
    (out/'replay.json').write_text(json.dumps(result))
    print('Information preemptions:',result['optimized']['information_preemptions'])
    print('Historical full paths and fresh cancellation alternatives unavailable; new paths retained without inventing counterfactual outcomes.')
if __name__=='__main__':main()
