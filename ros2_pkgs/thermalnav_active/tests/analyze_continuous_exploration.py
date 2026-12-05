#!/usr/bin/env python3
"""Attribute existing execution/solver/command telemetry without changing policy.

Transition = verified MOVE finish -> next MOVE begin, in wall seconds (historical
Prefetch metric). Initial scan, cancelled parents and end-censored idle are
reported separately. Kernel timings overlap solver time and are NOT extra idle.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from test_nbv_prefetch import measure_run


def percentile(values):
    return dict(n=len(values),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),total=float(sum(values))) if values else dict(n=0,p50=None,p95=None,total=0.)


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def union_duration(intervals,lo,hi):
    clipped=sorted((max(lo,a),min(hi,b)) for a,b in intervals if a is not None and b is not None and min(hi,b)>max(lo,a))
    total=0.;end=lo
    for a,b in clipped:
        total+=max(0.,b-max(a,end));end=max(end,b)
    return total


def analyze(folder):
    summary=json.loads((folder/'summary.json').read_text());motion=json.loads((folder/'motion_samples.json').read_text())
    traces=read_lines(folder/'actions.execution.jsonl');actions=read_lines(folder/'actions.jsonl')
    decisions=read_lines(folder/'actions.decisions.jsonl');base=measure_run(folder)
    by_id={a['id']:a for a in actions};begins={r['id']:r for r in traces if r['event']=='begin'}
    ends={r['id']:r for r in traces if r['event'] in ('finish','cancel')}
    commands=motion.get('final_command',[]);rows=[];last=None
    # Start/finish boundaries come from actual controller transactions, not 1Hz status.
    for row in traces:
        if row['event'] in ('finish','cancel'):last=row
        elif row['event']=='begin' and last is not None:
            next_end=ends.get(row['id'],dict(wall=float('inf')))['wall']
            first=next((c for c in commands if row['wall']<=c['wall']<=next_end and (abs(c['v'])>.02 or abs(c['w'])>.02)),None)
            first_translation=next((c for c in commands if row['wall']<=c['wall']<=next_end and c['v']>.02),None)
            rows.append(dict(parent=last['id'],next=row['id'],parent_event=last['event'],parent_action=by_id.get(last['id'],{}).get('action'),
                             next_action=by_id.get(row['id'],{}).get('action'),finish_wall=last['wall'],begin_wall=row['wall'],
                             gap_wall_s=row['wall']-last['wall'],gap_sim_s=row['stamp']-last['stamp'],
                             begin_to_command_wall_s=first['wall']-row['wall'] if first else None,
                             begin_to_translation_wall_s=first_translation['wall']-row['wall'] if first_translation else None))
            last=None
    phase_wall=Counter();phase_sim=Counter();completed_phase_wall=Counter();completed_phase_sim=Counter()
    for a,b in zip(traces,traces[1:]):
        if a['event'] in ('finish','cancel','abort','productive_preemption') or a['id']!=b['id']:continue
        phase=a['phase'];dw=max(0.,b['wall']-a['wall']);ds=max(0.,b['stamp']-a['stamp'])
        phase_wall[phase]+=dw;phase_sim[phase]+=ds
        action=by_id.get(a['id'],{})
        if action.get('success') and not action.get('censored'):
            completed_phase_wall[phase]+=dw;completed_phase_sim[phase]+=ds
    execution_timing=Counter()
    for action in actions:
        if action.get('censored'):continue
        for k,v in action.get('timing',{}).items():
            if k in ('total_s','alignment_s','stable_wait_s','frame_wait_s','translation_s','blocked_s','sensor_wait_s','ready_s','other_s') and isinstance(v,(int,float)):execution_timing[k]+=v
    solver_records={}
    for row in summary['planning_samples']:
        record=row.get('async_result',{})
        if record.get('solver_started_wall') is not None:
            solver_records[record['solver_started_wall']]=record
    stage=defaultdict(list);normal_rejects=Counter();records=list(solver_records.values())
    for record in records:
        for k in ('capture_ms','solver_wall_ms','solver_cpu_ms','response_wall_ms'):
            if record.get(k) is not None:stage[k].append(record[k])
        for k,v in record.get('stage_times',{}).items():
            if k.endswith('_ms') and v is not None:stage[k].append(v)
        if record.get('rejection'):normal_rejects[record['rejection']]+=1
        if record.get('submitted_wall') is not None:
            stage['request_to_solver_start_ms'].append(1000*(record['solver_started_wall']-record['submitted_wall']))
        if record.get('worker_ready_wall') is not None:
            stage['worker_transport_ms'].append(1000*(record['worker_ready_wall']-record['solver_done_wall']))
    worker_intervals=[(r['solver_started_wall'],r.get('solver_done_wall')) for r in records]
    transport_intervals=[(r.get('submitted_wall'),r.get('worker_ready_wall')) for r in records]
    paired=[r for r in rows if r['parent_event']=='finish' and r['parent_action']=='MOVE' and r['next_action']=='MOVE']
    all_wait=sum(r['gap_wall_s'] for r in rows)
    exposed_solver=sum(union_duration(worker_intervals,r['finish_wall'],r['begin_wall']) for r in rows)
    exposed_request=sum(union_duration(transport_intervals,r['finish_wall'],r['begin_wall']) for r in rows)
    for row in rows:
        reqs=[r['submitted_wall'] for r in records if r.get('submitted_wall') is not None and row['finish_wall']<=r['submitted_wall']<=row['begin_wall']]
        row['finish_to_first_recorded_request_s']=min(reqs)-row['finish_wall'] if reqs else None
        row['exposed_solver_s']=union_duration(worker_intervals,row['finish_wall'],row['begin_wall'])
    nav=motion.get('navigation_odom',[]);stopped=Counter();stationary=Counter();sampled_seconds=0.
    for a,b in zip(nav,nav[1:]):
        dt=max(0.,min(.3,b['stamp']-a['stamp']));sampled_seconds+=dt
        phase=a.get('phase') or 'UNRECORDED'
        if a['v']<=.02:stopped[phase]+=dt
        if a['v']<=.02 and abs(a['w'])<=.04:stationary[phase]+=dt
    events=summary.get('prefetch_events',[]);request_rejects=Counter();candidate_rejects=Counter();triggers=Counter()
    for event in events:
        if event['event']=='request':triggers[event.get('phase')]+=1
        if event['event']=='reject':
            if event.get('reason'):request_rejects[event['reason']]+=1
            request_rejects.update(event.get('reasons',{}))
        if event['event']=='candidates':candidate_rejects.update(v['rejected'] for v in event.get('outcomes',[]) if v.get('rejected'))
    overlaps=[r for r in records if r.get('kind')=='prefetch' and r.get('solver_done_wall') is not None and any(r['solver_started_wall']<=c['wall']<=r['solver_done_wall'] and c['v']>.05 for c in commands)]
    period=summary['metrics'].get('latency_percentiles_ms',{}).get('periods_wall',{}).get('control',{})
    guard=Counter(r.get('reason') for r in motion.get('guard_status',[]) if not r.get('valid',True) and r.get('positive_last_command'))
    guard_episodes=[];active_episode=None;guard_phases=Counter();trace_index=0
    for sample in motion.get('guard_status',[]):
        bad=not sample.get('valid',True) and sample.get('positive_last_command')
        if not bad:active_episode=None;continue
        while trace_index+1<len(traces) and traces[trace_index+1]['wall']<=sample['wall']:trace_index+=1
        guard_phases[traces[trace_index]['phase'] if traces else 'UNRECORDED']+=1
        if active_episode is None or sample['wall']-active_episode['last_wall']>.25 or sample.get('reason')!=active_episode['reason']:
            active_episode=dict(first_wall=sample['wall'],last_wall=sample['wall'],reason=sample.get('reason'),samples=0)
            guard_episodes.append(active_episode)
        active_episode['last_wall']=sample['wall'];active_episode['samples']+=1
    retries=[]
    ordered=sorted((r for r in records if r.get('submitted_wall') is not None),key=lambda r:r['submitted_wall'])
    for i,record in enumerate(ordered[:-1]):
        if record.get('rejection'):
            next_request=ordered[i+1]['submitted_wall']
            retries.append(dict(reason=record['rejection'],request_interval_wall_s=next_request-record['submitted_wall'],
                                ready_to_next_request_wall_s=next_request-record['worker_ready_wall'] if record.get('worker_ready_wall') else None))
    first=min((r['wall'] for r in begins.values()),default=None);last_wall=max((r['wall'] for r in traces),default=None)
    phase_plus_wait=sum(phase_wall.values())+all_wait
    return dict(folder=str(folder),historical_metric=base,transitions=rows,move_to_move_wall_s=percentile([r['gap_wall_s'] for r in paired]),
                controller_begin_to_nonzero_wall_s=percentile([r['begin_to_command_wall_s'] for r in rows if r['begin_to_command_wall_s'] is not None]),
                controller_begin_to_translation_wall_s=percentile([r['begin_to_translation_wall_s'] for r in rows if r['begin_to_translation_wall_s'] is not None]),
                phase_wall_s=dict(phase_wall),phase_sim_s=dict(phase_sim),completed_phase_wall_s=dict(completed_phase_wall),completed_phase_sim_s=dict(completed_phase_sim),
                action_timing_sim_s=dict(execution_timing),stage_ms={k:percentile(v) for k,v in stage.items()},
                post_task_wait_wall_s=all_wait,post_task_wait_sim_s=sum(r['gap_sim_s'] for r in rows),
                post_task_wait_fraction_of_observed_task_cycle=all_wait/max(phase_plus_wait,.001),
                exposed_solver_wall_s=exposed_solver,exposed_request_to_ready_wall_s=exposed_request,
                remaining_handoff_wall_s=all_wait-exposed_request,remaining_handoff_scope='dispatch/retry, map/safety gates, revalidation and callback scheduling; not all unnecessary',
                stopped_translation_sim_s=dict(stopped),stationary_sim_s=dict(stationary),odom_sampled_sim_s=sampled_seconds,
                normal_solver_rejections=dict(normal_rejects),prefetch_request_rejections=dict(request_rejects),prefetch_candidate_rejections=dict(candidate_rejects),
                prefetch_trigger_phases=dict(triggers),prefetch_solver_overlaps_translation_command=len(overlaps),recorded_solvers=len(records),
                control_period_wall_ms=period,positive_command_guard_rejections=dict(guard),positive_command_guard_episodes=guard_episodes,guard_rejection_trace_phases=dict(guard_phases),rejected_normal_retry_intervals=retries,
                scopes=dict(stages='candidate_generation includes frontier/position generation and region proposal lookup, excludes yaw enumeration; visibility/utility/inspection/A* are native kernel timers; they overlap full solver duration',
                            phases='control trace transitions; end-censored active tail excluded; completed-only phase sums also supplied',
                            measured_stops='v<=0.02 m/s; stationary additionally |w|<=0.04 rad/s; status phase labels are sampled and may lag',
                            post_task='finish/cancel to next begin; initial scan and final censored idle excluded; cannot call all residual gate time unnecessary',
                            match='same scene/start/config except Prefetch; simulator seed not controlled; paths may diverge'))



def profile_frozen(file):
    """Supplement native timers with inclusive Python call costs, offline only."""
    import cProfile,pstats,time
    from profile_nbv_core import fixture
    planner,grid,pose,views=fixture(file,'cpp',4)
    profile=cProfile.Profile();start=time.perf_counter();profile.enable()
    result=planner.plan(grid,pose,views,radius=grid.footprint.inscribed)
    profile.disable();elapsed=time.perf_counter()-start;stats=pstats.Stats(profile)
    functions=[dict(file=key[0],line=key[1],function=key[2],calls=value[1],self_s=value[2],cumulative_s=value[3]) for key,value in stats.stats.items()]
    functions.sort(key=lambda row:row['cumulative_s'],reverse=True)
    relevant={'score','execution_visibility','plan_path','_yaws','prefetch','transit_visibility','prepare','update','smooth_path','route_free','_plan','plan'}
    return dict(file=str(file),wall_s=elapsed,selected=result.action if result else None,top=functions[:25],
                relevant=[r for r in functions if r['function'] in relevant],
                scope='single captured OFF map, frozen topology, C++4; inclusive costs overlap and are not live A/B latency')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('off',type=Path);parser.add_argument('on',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--profile-frozen',type=Path);args=parser.parse_args()
    result={'off':analyze(args.off),'on':analyze(args.on)}
    if args.profile_frozen:result['frozen_profile']=profile_frozen(args.profile_frozen)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2))
    for k in ('off','on'):
        v=result[k]
        print(k,json.dumps({f:v[f] for f in ('move_to_move_wall_s','post_task_wait_wall_s','post_task_wait_fraction_of_observed_task_cycle','phase_wall_s','stage_ms','prefetch_request_rejections','prefetch_candidate_rejections','prefetch_trigger_phases','prefetch_solver_overlaps_translation_command')},indent=2))
if __name__=='__main__':main()
