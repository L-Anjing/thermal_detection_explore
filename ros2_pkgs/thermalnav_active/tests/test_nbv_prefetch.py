"""Actual planner/worker proposals; measured observations alone may complete LOOK."""
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace as S
from concurrent.futures import Future
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'ros2_pkgs/thermalnav_active/scripts'),str(Path(__file__).parent)]
from profile_nbv_core import fixture
from async_nbv import AsyncNBV,capture,solve
from nbv_prefetch import NextNBVPrefetch,terminal_state,route_context,priority_targets,target_lifecycle


def scenario():
    p,g,pose,views=fixture(ROOT/'log/thermal_centric_v1/nbv_v1_b_final/frame_000.npz','cpp',2)
    v=p.plan(g,pose,views,radius=g.footprint.inscribed)
    assert v is not None
    tracker=S(phase='FOLLOW',remaining_index=1)
    node=S(planner=p,grid=g,current=v,visual_path=v.path,tracker=tracker,action_id=17,autonomous=True,
        pose=lambda:tuple(pose),views={0:views[0]},max_speed=1.2,max_yaw_rate=1.5,settle=None,execution_now=lambda:39.,
        odom=S(twist=S(twist=S(linear=S(x=.3,y=0.),angular=S(z=.1)))),policy='exploration',radius=g.footprint.inscribed)
    return node,pose,views


def prediction(node,now=39.):
    terminal=terminal_state(node,now)
    return dict(terminal=terminal,parent=copy.deepcopy(node.current),actual_pose=tuple(node.pose()),
        context=route_context(node.planner),targets=priority_targets(node.planner),priority_state=target_lifecycle(node.planner),key=('fixture',node.action_id))


def result_at_completion(node,meta):
    before=node.grid.covered.copy();p=node.planner
    envelope=capture(p,node.grid,meta['terminal']['pose'],list(node.views.values()),'exploration',node.radius,39.,meta)
    result=solve(envelope)
    np.testing.assert_array_equal(node.grid.covered,before)
    assert len(result['candidates'])<=3
    assert node.action_id==17 and node.current is not None
    return result


def completion(node,result):
    p=node.planner;pose=tuple(result['pose']);node.pose=lambda:pose;node.grid.navigation_pose=pose
    # A controlled post-LOOK frame, not a prediction write to a live runtime.
    node.grid.covered=node.grid.covered.copy()
    for x,y in result['predicted_cells']:node.grid.covered[y,x]=True
    p.active=None;node.current=None;node.tracker.phase='IDLE'
    node.odom.twist.twist.linear.x=0.;node.odom.twist.twist.angular.z=0.
    p.room_manager.grid=node.grid;p.room_manager.presence(node.grid,pose)


def coordinator(node,result):
    worker=AsyncNBV();prefetch=NextNBVPrefetch(node.planner.cfg,worker);prefetch.parent=17;prefetch.invalidated=False
    prefetch.ready=copy.deepcopy(result);prefetch.completed=(17,40.,time.monotonic());return worker,prefetch


def test_predictive_snapshot_does_not_complete_parent_or_write_real_coverage():
    node,_,_=scenario();meta=prediction(node);result=result_at_completion(node,meta)
    assert meta['terminal']['expected_v']==meta['terminal']['expected_w']==0.
    assert result['prefetch']['terminal']['active_task_id']==17
    assert 'active' not in result and 'route' not in result and 'metric_memory' not in result
    worker,prefetch=coordinator(node,result)
    try:
        prefetch.completed=None
        handled,v=prefetch.take(node,40.)
        assert v is None and node.current is not None
        assert not prefetch.stats['reused']
    finally:worker.close()


def test_real_coverage_revalidation_and_safe_start_reconnection():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));assert result['candidates']
    completion(node,result);worker,prefetch=coordinator(node,result)
    try:
        handled,v=prefetch.take(node,40.)
        assert handled and v is not None,prefetch.diagnostic()
        assert node.grid.footprint.route_free(node.grid,v.path,node.pose(),v.yaw)
        assert 'prefetch' in v.components
        assert node.planner.room_manager.coverage_route.tasks[v.components['coverage_task_id']]['state']!='DONE'
    finally:worker.close()
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    node.grid.covered[:]=True
    worker,prefetch=coordinator(node,result)
    try:
        handled,v=prefetch.take(node,40.)
        assert v is None and not prefetch.stats['reused']
    finally:worker.close()



def test_small_terminal_error_reconnects_without_a_complete_solve():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    exact=node.pose();node.pose=lambda:(exact[0]+.08,*exact[1:])
    worker,prefetch=coordinator(node,result)
    try:
        with patch.object(node.planner,'plan',side_effect=AssertionError('handoff reran full NBV')):
            handled,v=prefetch.take(node,40.)
        assert handled and v is not None,prefetch.diagnostic()
        assert prefetch.stats['reconnected']>0
        assert np.allclose(node.grid.world(v.path[0]),node.pose()[:2])
        assert node.grid.footprint.route_free(node.grid,v.path,node.pose(),v.yaw)
    finally:worker.close()


def test_new_priority_target_route_epoch_and_large_prediction_error_reject():
    for change in ('target','route','pose','parent','tf','age'):
        node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
        worker,prefetch=coordinator(node,result)
        try:
            if change=='target':
                # Detector-shaped localized inspection evidence, through the
                # existing target input API (not a simulated person count).
                camera,targets=node.planner.target_inputs()
                new=copy.deepcopy(targets[0]) if targets else dict(target_id='new',position=[1.,1.,.9],needs_inspection=True)
                new.update(target_id='new-priority',position=[1.,1.,.9],needs_inspection=True,last_seen=node.planner.clock())
                node.planner.target_inputs=lambda:(camera,[*targets,new])
            elif change=='route':node.planner.room_manager.coverage_route.route.append(999)
            elif change=='pose':
                pose=node.pose();node.pose=lambda:(pose[0]+2.,*pose[1:])
            elif change=='parent':prefetch.completed=(99,40.,time.monotonic())
            elif change=='tf':node.views[0]=copy.deepcopy(node.views[0]);node.views[0][2][0,0]+=20.
            handled,v=prefetch.take(node,80. if change=='age' else 40.)
            assert v is None and prefetch.stats['invalidated']==1,(change,prefetch.diagnostic())
        finally:worker.close()


def test_overrunning_worker_is_nonblocking_and_has_one_owned_job():
    node,_,_=scenario();worker=AsyncNBV();prefetch=NextNBVPrefetch(dict(node.planner.cfg,nbv_prefetch_initial_planning_s=100.),worker)
    node.planner.active={'parent':17};node.current.action='MOVE'
    try:
        with patch.object(worker.pool,'submit',return_value=Future()) as submit:
            before=node.grid.covered.copy();prefetch.observe(node,39.);prefetch.observe(node,39.1)
            assert submit.call_count==1 and prefetch.stats['requests']==1
            np.testing.assert_array_equal(before,node.grid.covered)
            prefetch.finish(17,True,40.);node.current=None;node.planner.active=None;node.tracker.phase='IDLE'
            begin=time.perf_counter();handled,v=prefetch.take(node,40.)
            assert handled and v is None and time.perf_counter()-begin<.1
            prefetch.clock_sample=(50.,time.monotonic()-.1)
            prefetch.observe(node,39.2)
            assert prefetch.reasons['simulation epoch reset']==1
            assert prefetch.parent is None
            prefetch.cancel('parent cancelled');assert prefetch.parent is None
            worker.future.cancel()
    finally:worker.close()


def overloaded_solve(envelope):
    """Deliberate CPU overload inside one test job, never a production option."""
    import pickle
    for _ in range(4):result=solve(pickle.loads(pickle.dumps(envelope)))
    return result


def test_actual_cpu_overrun_does_not_commit_a_partial_result():
    node,_,_=scenario();worker=AsyncNBV()
    pref=NextNBVPrefetch(dict(node.planner.cfg,nbv_prefetch_initial_planning_s=100.),worker)
    parent=node.current;node.planner.active={'parent':17}
    try:
        submit=worker.pool.submit
        with patch.object(worker.pool,'submit',side_effect=lambda _,envelope:submit(overloaded_solve,envelope)):
            pref.observe(node,39.)
        assert worker.future is not None and not worker.future.done()
        for _ in range(10):
            begin=time.perf_counter();pref.observe(node,39.1)
            assert time.perf_counter()-begin<.1
            assert node.current is parent and node.planner.active=={'parent':17}
        pref.finish(17,True,39.2);node.current=None;node.planner.active=None;node.tracker.phase='IDLE'
        begin=time.perf_counter();handled,candidate=pref.take(node,39.2)
        assert handled and candidate is None and time.perf_counter()-begin<.1
        deadline=time.monotonic()+25.
        while pref.ready is None and time.monotonic()<deadline:
            pref._collect();time.sleep(.01)
        assert pref.ready is not None
        completion(node,pref.ready)
        handled,candidate=pref.take(node,40.)
        assert handled and candidate is not None,pref.diagnostic()
        assert pref.stats['requests']==pref.stats['reused']==1
    finally:worker.close()


def measure_run(folder):
    traces=[json.loads(line) for line in (folder/'actions.execution.jsonl').read_text().splitlines()]
    actions=[json.loads(line) for line in (folder/'actions.jsonl').read_text().splitlines()]
    summary=json.loads((folder/'summary.json').read_text());motions=json.loads((folder/'motion_samples.json').read_text())
    action_by_id={a['id']:a for a in actions};previous=None;handoffs=[];first_commands=[];move_commands=[];accept=[];all_accept=[]
    for row in traces:
        if row['event'] in ('finish','cancel'):previous=row
        elif row['event']=='begin' and previous is not None:
            task=action_by_id.get(row['id'],{})
            gap=row['wall']-previous['wall'];all_accept.append(dict(parent=previous['id'],next=row['id'],parent_event=previous['event'],wait_wall_s=gap))
            if task.get('action')=='MOVE':
                accept.append(dict(parent=previous['id'],next=row['id'],parent_event=previous['event'],wait_wall_s=gap))
                if previous['event']=='finish' and action_by_id.get(previous['id'],{}).get('action')=='MOVE':handoffs.append(gap)
                first=next((c for c in motions.get('final_command',[]) if c['wall']>=row['wall'] and (abs(c['v'])>.02 or abs(c['w'])>.02)),None)
                if first:
                    first_commands.append(first['wall']-previous['wall'])
                    if previous['event']=='finish' and action_by_id.get(previous['id'],{}).get('action')=='MOVE':move_commands.append(first['wall']-previous['wall'])
            previous=None
    def pct(values):return dict(n=len(values),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95))) if values else None
    planning=[r['async_result']['solver_wall_ms']/1000 for r in summary['planning_samples'] if r.get('async_result',{}).get('solver_wall_ms')]
    records=summary['pipeline_samples'];pref=summary['metrics'].get('nbv_prefetch') or {};nav=motions.get('navigation_odom',[])
    move_s=0.;stopped_s=0.;previous_stamp=None
    for r in nav:
        dt=0. if previous_stamp is None else max(0.,min(.3,r['stamp']-previous_stamp));previous_stamp=r['stamp']
        if r['v']>.02:move_s+=dt
        else:stopped_s+=dt
    checks=summary['checks'];real=[a for a in actions if not a.get('censored')]
    phases={};extra_align=0
    for row in traces:
        previous_phase=phases.get(row['id']);phase=row['phase']
        if phase=='ALIGN' and previous_phase in ('FOLLOW','BRAKE','FINAL_ALIGN','LOOK'):extra_align+=1
        phases[row['id']]=phase
    first_begin=next((r['stamp'] for r in traces if r['event']=='begin'),math.inf)
    execution_nav=[r for r in nav if r['stamp']>=first_begin]
    clearances=[r['map_body_clearance_m'] for r in execution_nav if r.get('map_body_clearance_m') is not None]
    stop_look=[r for r in traces if r['event']=='finish']
    lifecycle=dict(extra_align_transitions=extra_align,
        route_replans=sum(r['event'] in ('route_replan','arrival_drift_replan') for r in traces),
        cancellations=sum(r['event']=='cancel' for r in traces),
        verified_parent_finishes=len(stop_look),
        finishes_with_new_goal_frame=sum(r['goal_frame_stamp']>r['look_entry_stamp']>=0 for r in stop_look),
        minimum_map_body_clearance_m=min(clearances) if clearances else None,
        blocked_inflated_footprint_samples=sum(r.get('inflated_footprint_free') is False for r in execution_nav),
        before_first_task_blocked_samples=sum(r.get('inflated_footprint_free') is False for r in nav if r['stamp']<first_begin))
    lifecycle['final_unfinished_idle_sim_s']=max(0.,summary['pipeline_samples'][-1]['stamp']-previous['stamp']) if previous else 0.
    overlaps={(r.get('nbv_prefetch') or {}).get('last',{}).get('terminal',{}).get('prediction_timestamp') for r in records if r.get('in_flight') and r.get('state')=='MOVE' and (r.get('nbv_prefetch') or {}).get('parent_task_id') is not None}
    requests={}
    for row in records:
        last=(row.get('nbv_prefetch') or {}).get('last',{})
        if last.get('terminal'):requests[last['terminal']['prediction_timestamp']]=last
    solver_records={r['async_result']['stamp']:r['async_result'] for r in summary['planning_samples'] if r.get('async_result',{}).get('kind')=='prefetch'}
    lifecycle['prefetch_trigger_phases']={phase:sum(r.get('trigger_phase','unrecorded')==phase for r in requests.values()) for phase in sorted({r.get('trigger_phase','unrecorded') for r in requests.values()})}
    lifecycle['prefetch_with_nonzero_translation_during_worker']=sum(any(r['request_wall']<=c['wall']<=r['request_wall']+solver_records[stamp]['response_wall_ms']/1000. and c['v']>.05 for c in motions.get('final_command',[])) for stamp,r in requests.items() if stamp in solver_records and 'request_wall' in r)
    decisions=[json.loads(line) for line in (folder/'actions.decisions.jsonl').read_text().splitlines()]
    reused_stamps={d['stamp'] for d in decisions if d.get('planner',{}).get('prefetch')}
    reused_tasks={r['id'] for r in traces if r['event']=='begin' and r['stamp'] in reused_stamps}
    lifecycle['reused_move_handoff_wall_s']=pct([r['wait_wall_s'] for r in accept if r['next'] in reused_tasks and r['parent_event']=='finish'])
    lifecycle['move_to_move_first_nonzero_wall_s']=pct(move_commands)
    return dict(lifecycle=lifecycle,overlapping_prefetch_requests=len(overlaps),backend=summary['nbv_backend'],threads=summary['nbv_cpp_threads'],planning_wall_s=pct(planning),handoff_move_to_move_wall_s=pct(handoffs),all_task_to_move_accept=accept,first_nonzero_final_command_wall_s=pct(first_commands),completed_handoff_wait_wall_s=sum(r['wait_wall_s'] for r in accept),total_planning_wait_wall_s=sum(r['wait_wall_s'] for r in all_accept),planning_wait_scope='completed/cancelled task to accepted next task; initial scan and final censored idle excluded',prefetch=pref,sim_seconds=summary['actual_sim_seconds'],movement_fraction=move_s/max(.001,move_s+stopped_s),stopped_sim_s=stopped_s,move_completed=summary['metrics']['move_completed'],look_completed=summary['metrics']['look_completed'],observations=summary['metrics']['execution_metrics']['verified_observations'],coverage_m2=summary['metrics']['visual_coverage_m2'],coverage_per_sim_min=summary['metrics']['visual_coverage_m2']/max(.001,summary['actual_sim_seconds']/60),region_switches=summary['metrics']['region_switches'],unnecessary_revisits=summary.get('metrics',{}).get('redundant_revisits'),nav_failures=summary['metrics']['nav_failures'],guard_rejected_positive_samples=sum(bool(r.get('positive_last_command')) and not r['valid'] for r in motions.get('guard_status',[])),contact_messages=summary.get('counts',{}).get('contact_messages'),checks=checks,actions=[dict(id=a['id'],action=a['action'],success=a['success'],reason=a['reason']) for a in real])


def test_top_three_falls_through_an_unsafe_first_path_without_full_search():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    assert len(result['candidates'])>=2
    x,y=next((int(x),int(y)) for y,x in np.argwhere(node.grid.log>-.8))
    result['candidates'][0].path=[result['candidates'][0].path[0],(x,y),result['candidates'][0].cell]
    worker,prefetch=coordinator(node,result)
    try:
        with patch.object(node.planner,'plan',side_effect=AssertionError('full search during validation')):
            handled,v=prefetch.take(node,40.)
        assert handled and v is not None,prefetch.diagnostic()
        assert prefetch.reasons['current footprint path unsafe']>=1
    finally:worker.close()


def fixed_sequence(enabled,task_count=4):
    """Controlled fixed-map RPP replay, synthetic calibrated frame observations.

    Actuation is a bounded 0.2 s lag model, not Gazebo or real Thermal evidence.
    Both variants use the identical controller, solver, route and scene input.
    """
    from path_navigation import LookaheadTracker
    from nbv_planner import predict_visibility
    from active_core import wrap
    node,initial,views=scenario();p=node.planner;g=node.grid;now=[39.];pose=[tuple(initial)]
    p.cfg['nbv_cpp_threads']=4
    p.target_packet=None
    p.clock=p.room_manager.clock=p.region_memory.clock=lambda:now[0]
    p.room_manager.coverage_route.clock=lambda:now[0]
    node.pose=lambda:pose[0];node.execution_now=lambda:now[0]
    worker=AsyncNBV();pref=NextNBVPrefetch(p.cfg,worker) if enabled else None
    waits=[];planning=[];completed=[];checks=0;body=omega=0.;dt=.05
    try:
        for task in range(task_count):
            if node.current is None:break
            v=node.current;node.visual_path=v.path;node.action_id=17+task;node.settle=None
            tracker=LookaheadTracker(p.cfg,1.2,1.5);node.tracker=tracker;tracker.begin(v.yaw,len(v.path)>1)
            p.begin(v,g,node.pose());last_frame=-1.;look_entry=None;finished=False
            for step in range(1600):
                started=time.monotonic();g.navigation_pose=node.pose();safe=g.safe(node.radius)
                if pref:pref.observe(node,now[0])
                cmd_v,cmd_w=tracker.step_route(g,node.pose(),v.path,safe,True,body,omega,dt=dt)
                if tracker.path_blocked:raise AssertionError(tracker.diagnostic)
                assert g.footprint.rollout_free(g,node.pose(),cmd_v,cmd_w,body,omega)
                body+=max(-.6*dt,min(.6*dt,(cmd_v-body)*dt/.2));omega+=max(-.8*dt,min(.8*dt,(cmd_w-omega)*dt/.2))
                x,y,yaw,*z=node.pose();mid=yaw+omega*dt/2
                pose[0]=(x+body*math.cos(mid)*dt,y+body*math.sin(mid)*dt,wrap(yaw+omega*dt),*z)
                now[0]+=dt;node.odom.twist.twist.linear.x=body;node.odom.twist.twist.angular.z=omega
                assert g.footprint.pose_free(g,node.pose());checks+=1
                if tracker.phase=='LOOK' and look_entry is None:look_entry=now[0];node.settle=(now[0],g.last_scan)
                new_frame=False
                if now[0]-last_frame>=.2:
                    known,_=predict_visibility(g,node.pose(),views,p.cfg['observation_range'])
                    g.observe(known,0,now[0],np.array([*node.pose()[:2],node.pose()[3]]))
                    g.frames+=1;g.last_scan=now[0];last_frame=now[0];new_frame=True
                stable=look_entry is not None and now[0]-look_entry>.7
                p.observe_execution(tracker.phase,stable,stable and new_frame,math.dist(node.pose()[:2],g.world(v.cell)),wrap(v.yaw-node.pose()[2]),node.pose())
                if stable and new_frame and body<.03 and abs(omega)<.04:
                    p.feedback(v,g,True,'controlled frame after stable LOOK');finished=True;break
                # Pace the replay at <=2x ROS time so the actual worker can run
                # concurrently; only real perf_counter durations are reported.
                time.sleep(max(0.,dt/2-(time.monotonic()-started)))
            assert finished,'controlled parent did not finish'
            completed.append(dict(task=task,action=v.action,look_complete=True,valid_controlled_frame=True))
            node.current=None;tracker.phase='IDLE';start=time.perf_counter()
            if pref:pref.finish(node.action_id,True,now[0])
            requested=False;candidate=None
            while time.perf_counter()-start<20.:
                handled=False
                if pref:handled,candidate=pref.take(node,now[0])
                if candidate is not None:break
                if not handled:
                    ready,candidate=worker.poll(p,g,node.pose(),views,now[0],node.radius)
                    if ready:
                        if candidate is not None:break
                        if requested:break
                    if worker.future is None:
                        worker.request(p,g,node.pose(),views,'exploration',node.radius,now[0]);requested=True
                time.sleep(.01);now[0]+=.02
            waits.append(time.perf_counter()-start)
            if worker.last.get('solver_wall_ms'):planning.append(worker.last['solver_wall_ms']/1000.)
            node.current=candidate
        return dict(enabled=enabled,completed=completed,handoff_wait_wall_s=waits,planning_wall_s=planning,
            prefetch=pref.diagnostic() if pref else None,footprint_samples=checks,
            observation_source='controlled visibility-model frames, not real thermal images')
    finally:worker.close()


if __name__=='__main__':
    if sys.argv[1]=='--fixed-ab':
        result={mode:fixed_sequence(enabled) for mode,enabled in [('baseline',False),('prefetch',True)]}
        destination=ROOT/'log/nbv_prefetch/results.json';destination.parent.mkdir(parents=True,exist_ok=True)
        current=json.loads(destination.read_text()) if destination.exists() else {};current['fixed_sequence']=result
        destination.write_text(json.dumps(current,indent=2));print(json.dumps(result,indent=2))
    else:print(json.dumps(measure_run(Path(sys.argv[1])),indent=2))
