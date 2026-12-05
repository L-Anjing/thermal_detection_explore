"""Frozen proposals and identical evidence events for OFF / original V1 / V2."""
import copy
import json
import math
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_nbv_prefetch import scenario,prediction,result_at_completion,completion
from async_nbv import AsyncNBV,capture,solve
from nbv_prefetch import NextNBVPrefetch
from reference_prefetch_v1 import NextNBVPrefetchV1


def ready(node,result,kind):
    worker=AsyncNBV();pref=kind(node.planner.cfg,worker)
    pref.parent=17;pref.ready=copy.deepcopy(result);pref.completed=(17,40.,time.monotonic())
    pref.invalidated=False
    return worker,pref


def test_packed_ownership_moves_deserialization_out_of_control_without_live_aliases():
    node,pose,views=scenario();g=node.grid;p=node.planner
    packet=capture(p,g,pose,views,'exploration',node.radius,39.,packed=True)
    assert isinstance(packet['packed_snapshot'],bytes)
    import pickle
    previous=pickle.loads(packet['packed_snapshot'])
    g.log[:]=3.;g.covered[:]=True;p.cfg['nbv_cpp_threads']=8;views[0][2][0,0]+=100
    frozen=pickle.loads(packet['packed_snapshot'])
    np.testing.assert_array_equal(frozen['grid'].log,previous['grid'].log)
    np.testing.assert_array_equal(frozen['grid'].covered,previous['grid'].covered)
    assert frozen['cfg']['nbv_cpp_threads']!=p.cfg['nbv_cpp_threads']


def test_unrealized_parent_coverage_is_rescored_per_candidate_instead_of_global_rejection():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    assert result['predicted_cells']
    # A controlled observation update differs from the proposal's forecast.
    # Ground truth stays in this test grid, never in a production prediction.
    for x,y in result['predicted_cells']:node.grid.covered[y,x]=False
    before=node.grid.covered.copy()
    w,v1=ready(node,result,NextNBVPrefetchV1)
    try:
        assert v1.take(node,40.)[1] is None
        assert v1.reasons['predicted observation not realized']==1
    finally:w.close()
    w,v2=ready(node,result,NextNBVPrefetch)
    try:
        with patch.object(node.planner,'plan',side_effect=AssertionError('full NBV inside Top-K validation')):
            handled,candidate=v2.take(node,40.)
        assert handled and candidate is not None,v2.diagnostic()
        json.dumps(v2.diagnostic())
        assert v2.stats['reused']==1
        assert node.grid.footprint.route_free(node.grid,candidate.path,node.pose(),candidate.yaw)
        np.testing.assert_array_equal(before,node.grid.covered)
    finally:w.close()


def test_fast_reuse_preserves_existing_observation_endpoint_safety_gate():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    original=node.grid.safe
    endpoint_safe=original(node.planner.rotation_radius).copy()
    for candidate in result['candidates']:endpoint_safe[candidate.cell[1],candidate.cell[0]]=False
    worker,pref=ready(node,result,NextNBVPrefetch)
    try:
        # Model the executor's endpoint safety result independently of a legal
        # oriented rectangle route. Fast reuse must honor both existing gates.
        with patch.object(node.grid,'safe',side_effect=lambda radius:endpoint_safe if radius==node.planner.rotation_radius else original(radius)):
            assert pref.take(node,40.)[1] is None
        assert any(c.get('rejected')=='current observation endpoint unsafe' for e in pref.events if e['event']=='candidates' for c in e['outcomes'])
    finally:worker.close()


def test_foreign_region_shortlist_cannot_claim_current_region_exhausted_from_prediction():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    m=node.planner.room_manager;m.memory[m.physical_region]['status']='ACTIVE'
    for x,y in result['predicted_cells']:node.grid.covered[y,x]=False
    for candidate in result['candidates']:
        x,y=candidate.cell;m.topology.labels[y,x]=999
    w,pref=ready(node,result,NextNBVPrefetch)
    try:
        assert pref.take(node,40.)[1] is None
        assert any('unrealized local coverage' in c.get('rejected','') for e in pref.events if e['event']=='candidates' for c in e['outcomes'])
        assert m.memory[m.physical_region]['status']=='ACTIVE'
    finally:w.close()


def test_minor_path_and_goal_refinements_keep_one_job_but_material_goal_cancels():
    for kind,kept in ((NextNBVPrefetchV1,False),(NextNBVPrefetch,True)):
        node,_,_=scenario();worker=AsyncNBV();pref=kind(dict(node.planner.cfg,nbv_prefetch_initial_planning_s=100.),worker)
        try:
            with patch.object(worker.pool,'submit',side_effect=lambda *_:Future()):
                pref.observe(node,39.);job=worker.future
                assert job is not None
                x,y=node.current.cell;node.current.cell=(x+1,y)
                node.visual_path=[*node.visual_path[:-1],node.current.cell]
                pref.observe(node,39.1)
                assert (pref.parent is not None)==kept
                if kept:
                    assert worker.future is job and pref.stats['requests']==1
                    assert any('terminal_goal_refinement' in r.get('changes',[]) for r in pref.events)
                    node.current.cell=(x+10,y);pref.observe(node,39.2)
                    assert pref.parent is None
                    assert any('terminal_goal_material' in r.get('changes',[]) for r in pref.events)
            worker.future.cancel()
        finally:worker.close()


def test_final_alignment_forecast_does_not_revisit_the_old_reference_endpoint():
    import pickle
    node,_,_=scenario();worker=AsyncNBV();pref=NextNBVPrefetch(node.planner.cfg,worker);captured=[]
    x,y=node.current.cell;node.current.cell=(x+1,y)
    position=(*node.grid.world(node.current.cell),node.current.yaw,node.pose()[3])
    node.pose=lambda:position;node.tracker.phase='FINAL_ALIGN'
    def submit(_,packet):captured.append(pickle.loads(packet['packed_snapshot']));return Future()
    try:
        with patch.object(worker.pool,'submit',side_effect=submit):pref.observe(node,39.)
        parent=captured[0]['prefetch']['parent']
        assert len(parent.path)==1
        np.testing.assert_allclose(node.grid.world(parent.path[0]),position[:2])
        assert parent.cell!=(x,y)
        worker.future.cancel()
    finally:worker.close()


def test_revision_churn_rebinds_but_changed_next_branch_rejects():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    w,pref=ready(node,result,NextNBVPrefetch)
    try:
        node.planner.room_manager.topology.revision+=1
        node.planner.room_manager.coverage_route.serial+=1
        assert pref.take(node,40.)[1] is not None
    finally:w.close()
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    w,pref=ready(node,result,NextNBVPrefetch)
    try:
        node.planner.room_manager.coverage_route.route.append(999)
        assert pref.take(node,40.)[1] is None
        assert pref.reasons['route branch changed']==1
    finally:w.close()


def test_pruning_visited_route_prefix_does_not_change_the_next_branch():
    from types import SimpleNamespace as S
    from nbv_prefetch import branch_changed
    planner=S(room_manager=S(physical_region=2,topology=S(canonical=lambda key:key)))
    old=((),(1,2,3),())
    assert not branch_changed(old,((),(2,3),()),planner)
    assert branch_changed(old,((),(2,4),()),planner)


def test_reactivated_existing_target_changes_priority_without_dismissing_stale_history():
    from nbv_prefetch import actionable_targets
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    node.planner.clock=lambda:40.
    target=dict(target_id='reactivated',position=[1.,1.,.9],needs_inspection=True,last_seen=9.)
    node.planner.target_inputs=lambda:(None,[target])
    assert actionable_targets(node.planner)==()
    w,pref=ready(node,result,NextNBVPrefetch)
    try:
        target['last_seen']=40.
        assert actionable_targets(node.planner)
        assert pref.take(node,40.)[1] is None
        assert pref.reasons['new priority target']==1
        assert target['needs_inspection']
    finally:w.close()


def test_new_inspection_view_of_existing_target_invalidates_old_task_ranking():
    node,_,_=scenario();p=node.planner;view=node.views[0];stamp=p.clock()
    camera=dict(modality='thermal_monocular_lidar',localization_method='lidar_projection',offset=view[0].tolist(),rotation=view[1].tolist(),K=view[2].tolist(),width=view[3],height=view[4])
    target=dict(target_id='same-target',position=[3.,0.,.9],covariance=(np.eye(3)*.1).tolist(),confidence=.8,last_seen=stamp,last_position_stamp=stamp,inspection_count=1,needs_inspection=True,state='localized_candidate',views=[])
    assert p.accept_targets(dict(frame='odom',stamp=stamp,camera=camera,targets=[target]))
    worker=AsyncNBV();pref=NextNBVPrefetch(dict(p.cfg,nbv_prefetch_initial_planning_s=100.),worker)
    parent=node.current
    try:
        with patch.object(worker.pool,'submit',side_effect=lambda *_:Future()):
            pref.observe(node,39.);assert pref.parent==17
            p.target_packet['targets'][0]['inspection_count']=2
            pref.observe(node,39.1)
            assert pref.parent is None,'same ID/position, but a new actual inspection view changes the next-view ranking'
            assert node.current is parent
            assert pref.reasons['target_task_priority_changed']==1
            worker.future.cancel()
    finally:worker.close()


def test_target_priority_update_after_parent_finish_is_checked_before_commit():
    node,_,_=scenario();result=result_at_completion(node,prediction(node));completion(node,result)
    old_state=result['prefetch']['priority_state']
    assert old_state
    target_id=old_state[0][0]
    for target in node.planner.target_packet['targets']:
        if target['target_id']==target_id:target['inspection_count']=target.get('inspection_count',0)+1
    worker,pref=ready(node,result,NextNBVPrefetch)
    try:
        assert pref.take(node,40.)[1] is None
        assert pref.reasons['target_task_priority_changed']==1
        assert node.current is None
    finally:worker.close()


def target_sequence(mode):
    """Same calibrated synthetic monocular thermal/LiDAR frame event sequence.

    Runs the real detector, localizer, TargetMemory, task refresh and measured
    PoseStability API; this is controlled evidence replay, not Gazebo imagery.
    """
    from lidar_target import localize
    from target_memory import TargetMemory
    from execution_observer import PoseStability
    node,_,_=scenario();p=node.planner;m=p.room_manager;p.target_packet=None
    m.targets={};m.inspection_tasks={};m.latest_target_ids=set()
    now=[39.];p.clock=m.clock=p.region_memory.clock=lambda:now[0]
    m.coverage_route.clock=lambda:now[0]
    result=result_at_completion(node,prediction(node));worker=None;pref=None
    if mode!='off':worker,pref=ready(node,result,NextNBVPrefetchV1 if mode=='v1' else NextNBVPrefetch)
    memory=TargetMemory(p.cfg);frames=looks=0
    R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    K=np.array([[100.,0.,60.],[0.,100.,50.],[0.,0.,1.]])
    camera=dict(modality='thermal_monocular_lidar',localization_method='lidar_projection',offset=[0.,0.,0.],rotation=R.tolist(),K=K.tolist(),width=120,height=100)
    def actual_frame(origin,point,stamp):
        nonlocal frames
        centre=R.T@(np.array(point)-np.array(origin));u=100*centre[0]/centre[2]+60
        image=np.full((100,120),293.,np.float32);left=int(round(u))-15;image[20:80,left:left+30]=307.
        pixels=np.array([(x,y) for x in range(left+3,left+28,3) for y in range(25,76,4)])
        points=np.column_stack(((pixels[:,0]-60)*centre[2]/100,(pixels[:,1]-50)*centre[2]/100,np.full(len(pixels),centre[2])))
        observations=localize(image,points,K,[],{})
        assert observations and observations[0]['position'] is not None
        memory.update(observations,origin,R,stamp);frames+=1
        packet=memory.snapshot(stamp);packet['camera']=camera
        assert p.accept_targets(packet)
        m.set_targets(packet['targets'],True)
    try:
        for index,origin in enumerate(([0.,0.,.9],[0.,1.,.9],[0.,-1.,.9])):
            now[0]=39.2+index*2
            actual_frame(origin,[3.,0.,.9],now[0])
            count=next(iter(memory.tracks.values()))['inspection_count']
            if index==0 and pref:
                pref.completed=None;p.active={'parent':17}
                assert pref.take(node,now[0])[1] is None
                assert next(iter(memory.tracks.values()))['inspection_count']==count==1
            # A required LOOK cannot complete from the cached proposal. Distinct
            # measured stable odometry and a later actual calibrated frame do.
            stable=PoseStability();stable.update(now[0],node.pose());assert not stable.ready()
            now[0]+=.8;stable.update(now[0],node.pose());assert stable.ready()
            actual_frame(origin,[3.,0.,.9],now[0]);looks+=1
            if index==0 and pref:
                pref.finish(17,True,now[0]);node.current=None;p.active=None;node.tracker.phase='IDLE'
                node.odom.twist.twist.linear.x=0.;node.odom.twist.twist.angular.z=0.
                assert pref.take(node,now[0])[1] is None # new target priority wins
            assert next(iter(memory.tracks.values()))['inspection_count']==index+1
        now[0]+=.2;actual_frame([0.,0.,.9],[6.,0.,.9],now[0])
        assert len(memory.tracks)==2
        now[0]+=31.;m.set_targets([],True)
        states=dict(m.task_stats)
        pending=[k for k,t in m.targets.items() if t.get('needs_inspection',True)]
        return dict(mode=mode,detections=len(memory.tracks),inspection_counts=sorted(t['inspection_count'] for t in memory.tracks.values()),look_completed=looks,real_controlled_frames=frames,task_states=states,unfinished_priority_targets=len(pending),source='controlled radiometric+LiDAR frames; not Gazebo',prefetch_invalidations=dict(pref.reasons) if pref else {})
    finally:
        if worker:worker.close()


def test_identical_target_event_sequence_off_v1_v2_preserves_inspection_completion():
    results=[target_sequence(mode) for mode in ('off','v1','v2')]
    keys=('detections','inspection_counts','look_completed','real_controlled_frames','task_states','unfinished_priority_targets')
    assert all({k:r[k] for k in keys}=={k:results[0][k] for k in keys} for r in results)
    assert results[0]['look_completed']==3 and results[0]['task_states']=={'RESOLVED':1,'STALE':1}
    assert results[0]['unfinished_priority_targets']==1
    path=Path(__file__).resolve().parents[3]/'log/nbv_prefetch_v2/results.json'
    current=json.loads(path.read_text()) if path.exists() else {};current['target_event_replay']=results
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(current,indent=2))


def overloaded_motion_solve(envelope):
    from test_nbv_prefetch import overloaded_solve
    for _ in range(3):result=overloaded_solve(envelope)
    return result


def test_overloaded_worker_keeps_actual_rpp_replay_moving_and_finishes_required_look():
    from concurrent.futures import ProcessPoolExecutor
    from test_nbv_prefetch import fixed_sequence
    original=ProcessPoolExecutor.submit
    def submit(pool,_,packet):return original(pool,overloaded_motion_solve,packet)
    with patch.object(ProcessPoolExecutor,'submit',new=submit):
        result=fixed_sequence(True,task_count=1)
    assert len(result['completed'])==1 and result['completed'][0]['look_complete']
    assert result['footprint_samples']>100
    assert result['prefetch']['stats']['requests']==1
    leads=[r['seconds'] for r in result['prefetch']['events'] if r['event']=='lead_time']
    assert leads and min(leads)<0.,'solver must finish after the measured parent STOP_LOOK'
    result['overload']='12 real frozen NBV solves in one existing process job; bounded actuator-lag RPP, not Gazebo'
    destination=Path(__file__).resolve().parents[3]/'log/nbv_prefetch_v2/results.json'
    current=json.loads(destination.read_text());current['overloaded_motion_replay']=result
    destination.write_text(json.dumps(current,indent=2))


def summarize_experiments():
    from test_nbv_prefetch import measure_run
    root=Path(__file__).resolve().parents[3];destination=root/'log/nbv_prefetch_v2/results.json'
    result=json.loads(destination.read_text());runs={}
    for key,path in result['experiments'].items():
        folder=root/path
        if not (folder/'summary.json').exists():continue
        row=measure_run(folder);summary=json.loads((folder/'summary.json').read_text())
        row['inspection_task_states']=summary['inspection_task_states'];row['target_peaks']={k:v for k,v in summary['peaks'].items() if 'target' in k or 'position' in k}
        events=summary.get('prefetch_events',[]);row['lifecycle_events']=events
        def percentiles(values):return dict(n=len(values),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95))) if values else None
        row['lead_time_wall_s']=percentiles([e['seconds'] for e in events if e['event']=='lead_time'])
        row['capture_ms']=percentiles([e['capture_ms'] for e in events if e['event']=='request'])
        row['contact_telemetry']=summary.get('contact_telemetry',dict(verified=False,reason='historical run preceded contact topic fix'))
        expired=[bool(x.get('positive_last_command',False) and not x['valid'] and x['reason']=='command_expired') for x in json.loads((folder/'motion_samples.json').read_text())['guard_status']]
        row['command_expired_positive_samples']=sum(expired)
        row['command_expired_episodes']=sum(flag and (i==0 or not expired[i-1]) for i,flag in enumerate(expired))
        # Only the V1 combined-invalidation reject event owns an attribution;
        # adjacent context/version events are evidence, not additional failures.
        from collections import Counter
        changes=Counter(c for e in events if e['event']=='reject' and e.get('reason')=='active path, route or priority target changed' for c in e.get('changes',[]))
        row['combined_rejection_changes']=dict(changes)
        row['v1_coverage_rejections']=[e for e in events if e['event']=='reject' and 'predicted observation not realized' in e.get('reasons',{})]
        row['source_identity']={k:summary[k] for k in ('control_source_sha256','thermal_centric_source_sha256','robot_config_sha256')}
        runs[key]=row
    result['runs']=runs;groups={}
    for mode,keys in dict(off=('fresh_off_r2','fresh_off_r3'),v1=('fresh_v1_r2','fresh_v1_r3'),v2=tuple(result['v2_primary_runs'])).items():
        valid=[runs[k] for k in keys if k in runs]
        if not valid:continue
        gaps=[];planning=[]
        for key in keys:
            if key not in runs:continue
            row=runs[key];actions={a['id']:a['action'] for a in row['actions']}
            gaps.extend(a['wait_wall_s'] for a in row['all_task_to_move_accept'] if a['parent_event']=='finish' and actions.get(a['parent'])=='MOVE')
            summary=json.loads((root/result['experiments'][key]/'summary.json').read_text())
            planning.extend(a['async_result']['solver_wall_ms']/1000 for a in summary['planning_samples'] if a.get('async_result',{}).get('solver_wall_ms'))
        groups[mode]=dict(runs=len(valid),handoff_wall_s=percentiles(gaps),planning_wall_s=percentiles(planning),prefetch_requests=sum(x['prefetch'].get('stats',{}).get('requests',0) for x in valid),prefetch_reused=sum(x['prefetch'].get('stats',{}).get('reused',0) for x in valid),total_handoff_wait_wall_s=sum(x['total_planning_wait_wall_s'] for x in valid),move_completed=sum(x['move_completed'] for x in valid),look_completed=sum(x['look_completed'] for x in valid),coverage_per_sim_min=sum(x['coverage_m2'] for x in valid)/sum(x['sim_seconds'] for x in valid)*60,nav_failures=sum(x['nav_failures'] for x in valid),command_expired_positive_samples=sum(x['command_expired_positive_samples'] for x in valid),command_expired_episodes=sum(x['command_expired_episodes'] for x in valid),resolved_by_run=[x['inspection_task_states'].get('RESOLVED',0) for x in valid])
    result['groups']=groups;destination.write_text(json.dumps(result,indent=2));print(json.dumps(groups,indent=2))

if __name__=='__main__':summarize_experiments()
