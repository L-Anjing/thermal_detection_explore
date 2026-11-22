"""Region/event invariants plus real planner/feedback and HTTP-adapter checks."""
import copy
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import astar, line_safe
from nbv_planner import NBVViewpoint, frontier_clusters
from region_exploration import RegionExploration, rid
from event_vlm import EventScheduler, MockEventVLM, HTTPEventVLM, validate_event
from target_aware import TargetAwareNBV
from test_room_manager import house
from test_target_aware import config, fixture as target_fixture
from test_frontier_search import fixture


def request(event='EXPLORATION_STALLED', event_id='a'):
    r=dict(event=event,event_id=event_id,region_id='T0001',map_version=1,image_stamp=10.,session_id='test',images=[],response_schema={})
    if event=='REGION_SWITCH':r['candidate_ids']=['T0002','T0003']
    if event=='TARGET_AMBIGUITY':r.update(target_id='TH0001',target_state=['uncertain',1,True])
    return r


def context(r):
    return dict(region_id=r['region_id'],map_version=r['map_version'],candidate_ids=r.get('candidate_ids',[]),
                target_states={r['target_id']:r['target_state']} if 'target_id' in r else {})


def drain(s, ctx):
    deadline=time.monotonic()+1.
    result=None
    while s.pending and time.monotonic()<deadline:
        result=s.poll(ctx)
        if result:return result
        time.sleep(.001)
    return result


def manager(events=False):
    cfg=config();cfg.update(region_by_region_enabled=True,event_vlm_enabled=events,region_logical_radius_m=0.,
        event_vlm_cooldown_s=0.,event_vlm_event_cooldown_s=0.,max_requests_per_run=20)
    now=[10.];g=house();m=RegionExploration(cfg,lambda:now[0]);m.update(g)
    m.presence(g,(*g.world((20,25)),0.,.7));m.set_targets([],True)
    reachable=g.safe(.38);m.update(g,reachable,[])
    return g,m,now,reachable


def candidate(cell,utility):
    v=NBVViewpoint(cell,0.,set(),[cell],'MOVE');v.utility=utility
    v.components.update(expected_gain_m2=2.,inspection_gain=0.)
    return v


class MonocularEventTests(unittest.TestCase):
    def test_monocular_target_ambiguity_does_not_require_stereo_camera(self):
        g,m,now,reachable=manager(True)
        m.set_camera(dict(modality='thermal_monocular_lidar'))
        m.observe_frame(np.zeros((32,32),np.uint8),10.,(*g.world((20,25)),0.),set())
        m.set_targets([dict(target_id='TH0001',state='uncertain',confidence=.6,inspection_count=0,needs_inspection=True,last_seen=10.,last_evidence=dict(bbox=[4,4,12,16]),views=[])],True)
        m.service_events(m.groups,planning=False)
        self.assertEqual(m.scheduler.stats['requests'],1)
        self.assertEqual(m.scheduler.pending['request']['target']['spatial_source'],'calibrated_monocular_thermal_lidar_projection')
        drain(m.scheduler,m.context(m.groups))

class SchedulerTests(unittest.TestCase):
    def test_three_events_deduplicate_and_cache_expire(self):
        now=[0.];s=EventScheduler(dict(event_vlm_cooldown_s=0,event_vlm_event_cooldown_s=0,max_requests_per_run=10),clock=lambda:now[0])
        for event in ('REGION_SWITCH','TARGET_AMBIGUITY','EXPLORATION_STALLED'):
            r=request(event,event);self.assertTrue(s.submit(r));self.assertIsNotNone(drain(s,context(r)))
            self.assertFalse(s.submit(r));self.assertEqual(s.cached(event,context(r))['event'],event)
        self.assertEqual(s.stats['requests'],3)
        now[0]=31.;self.assertIsNone(s.cached('REGION_SWITCH',context(request('REGION_SWITCH'))))

    def test_negative_one_budget_is_unlimited_and_zero_still_disables(self):
        cfg=dict(event_vlm_cooldown_s=0,event_vlm_event_cooldown_s=0,max_requests_per_run=-1)
        s=EventScheduler(cfg)
        for i in range(4):
            r=request(event_id=str(i));self.assertTrue(s.submit(r));self.assertIsNotNone(drain(s,context(r)))
        self.assertEqual(s.stats['requests'],4)
        self.assertFalse(EventScheduler(dict(max_requests_per_run=0)).submit(request()))

    def test_async_timeout_does_not_spawn_unbounded_workers(self):
        release=threading.Event();now=[0.]
        def slow(r):release.wait(1.);return MockEventVLM()(r)
        s=EventScheduler(dict(timeout_seconds=.1),slow,clock=lambda:now[0]);r=request()
        began=time.monotonic();self.assertTrue(s.submit(r));self.assertLess(time.monotonic()-began,.1)
        now[0]=1.;self.assertIsNone(s.poll(context(r)));self.assertFalse(s.submit(request(event_id='b')))
        release.set();self.assertIsNone(drain(s,context(r)));self.assertEqual(s.stats['timeouts'],1);self.assertEqual(s.stats['stale'],1)

    def test_stale_region_target_map_and_candidates(self):
        for change in ('region','target','map','candidates'):
            r=request('TARGET_AMBIGUITY' if change=='target' else 'REGION_SWITCH')
            ctx=context(r)
            if change=='region':ctx['region_id']='T0008'
            if change=='map':ctx['map_version']=8
            if change=='target':ctx['target_states']['TH0001']=['localized_candidate',3,False]
            if change=='candidates':ctx['candidate_ids']=['T0002']
            s=EventScheduler({});s.submit(r);self.assertIsNone(drain(s,ctx));self.assertEqual(s.stats['stale'],1)

    def test_malformed_output_failure_and_cooldown(self):
        s=EventScheduler({},lambda _: '{"event":"invalid"}')
        r=request();s.submit(r);self.assertIsNone(drain(s,context(r)));self.assertEqual(s.stats['failures'],1)
        self.assertFalse(s.submit(request(event_id='b')))
        for raw in ('{"event":"REGION_SWITCH","ranked_regions":["invented"],"reason":"x"}',
                    '{"event":"TARGET_AMBIGUITY","target_id":"TH0001","recommendation":"CONFIRM","confidence":NaN,"reason":"x"}',
                    '{"event":"EXPLORATION_STALLED","event":"EXPLORATION_STALLED","recommendation":"SWITCH_REGION","reason":"x"}'):
            with self.assertRaises(ValueError):validate_event(raw,request())

    def test_real_http_client_adapter_attaches_image_and_validates(self):
        r=request('TARGET_AMBIGUITY');r['images']=[('thermal ROI',np.zeros((12,12),np.uint8))]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,n):return json.dumps(dict(choices=[dict(message=dict(content=MockEventVLM()(r)))])).encode()
        class Opener:
            def open(self,req,timeout):
                body=json.loads(req.data);self_test.assertIn('data:image/jpeg;base64,',json.dumps(body))
                return Response()
        self_test=self
        with patch.dict('os.environ',{'DASHSCOPE_API_KEY':'local-test-only','VLM_BASE_URL':'http://localhost:9999/v1','VLM_API_STYLE':'chat_completions'}),patch('urllib.request.build_opener',return_value=Opener()):
            adapter=HTTPEventVLM(dict(base_url='http://localhost:9999/v1',max_requests_per_run=2))
            self.assertEqual(json.loads(adapter(r))['recommendation'],'INSPECT')
            self.assertEqual(adapter.client.stats['requests'],1)

    def test_completed_fast_request_is_not_mistaken_for_network_timeout(self):
        now=[0.];done=threading.Event()
        def fast(r):
            result=MockEventVLM()(r);done.set();return result
        s=EventScheduler(dict(timeout_seconds=.01),fast,clock=lambda:now[0]);r=request()
        s.submit(r);self.assertTrue(done.wait(1.))
        # Poll later than the network deadline; the worker itself finished on time.
        time.sleep(.005);now[0]=1.
        self.assertIsNotNone(drain(s,context(r)));self.assertEqual(s.stats['timeouts'],0)

    def test_candidate_and_target_ids_and_confidence_are_strict(self):
        switch=request('REGION_SWITCH');target=request('TARGET_AMBIGUITY')
        samples=[(switch,dict(event='REGION_SWITCH',ranked_regions=['invented','T0003'],reason='x')),
                 (switch,dict(event='REGION_SWITCH',ranked_regions=['T0002','T0002'],reason='x')),
                 (target,dict(event='TARGET_AMBIGUITY',target_id='wrong',recommendation='INSPECT',confidence=.5,reason='x')),
                 (target,dict(event='TARGET_AMBIGUITY',target_id='TH0001',recommendation='CONFIRM',confidence=True,reason='x'))]
        for r,d in samples:
            with self.assertRaises(ValueError):validate_event(json.dumps(d),r)


class RegionTests(unittest.TestCase):
    def test_completion_needs_distinct_observations_and_pending_target_blocks(self):
        g,m,now,reached=manager();g.covered[reached]=True
        for _ in range(4):m.update(g,reached,[])
        self.assertFalse(any(r['status']=='COMPLETED' for r in m.memory.values()))
        for _ in range(4):g.frames+=1;g.last_seen[reached]=10.+g.frames;m.update(g,reached,[])
        self.assertTrue(all(r['status']=='COMPLETED' for r in m.memory.values()))
        m.set_targets([dict(target_id='TH1',position=list(g.world((20,25)))+[1.],needs_inspection=True)],True)
        m.update(g,reached,[]);self.assertNotEqual(m.memory[m.physical_region]['status'],'COMPLETED')
        self.assertEqual(m.memory[m.physical_region]['pending_targets'],['TH1'])
        m.set_targets([],False);g.frames+=1;m.update(g,reached,[])
        self.assertNotEqual(m.memory[m.physical_region]['status'],'COMPLETED')

    def test_blocked_frontiers_and_no_candidates_defer(self):
        g,m,now,reached=manager();g.covered[:]=True
        blocked=np.array([[55,25],[56,25],[57,25]])
        reached[:,39:]=False
        for _ in range(4):g.frames+=1;g.last_seen[:]=10.+g.frames;m.update(g,reached,[blocked])
        other=m.topology.at((55,25));self.assertEqual(m.memory[other]['status'],'DEFERRED')
        self.assertEqual(m.memory[other]['unreachable_frontiers'],[0])
        m.prepare([]);now[0]+=16.;m.prepare([])
        self.assertEqual(m.memory[m.physical_region]['status'],'COMPLETED')

    def test_stay_switch_and_bounded_semantic_ranking(self):
        g,m,now,reached=manager();local=m.physical_region;other=m.topology.at((55,25))
        a,b=candidate((20,25),.3),candidate((55,25),1.)
        self.assertIs(m.choose([a,b]),a)
        m.memory[local]['status']='DEFERRED';m.deferred_at[local]=now[0]
        self.assertIs(m.choose([a,b]),b)
        self.assertNotEqual(m.memory[local]['status'],'COMPLETED')
        m.memory[other]['status']='DEFERRED';m.deferred_at[other]=now[0]
        self.assertIsNone(m.choose([a,b]))
        now[0]+=31.;self.assertIsNotNone(m.choose([a,b]))

    def test_geometry_logical_regions_and_portal_stability(self):
        from active_core import Grid
        from room_manager import RoomMap
        g=Grid(.2,100);g.log[:]=3.;g.log[5:95,40:55]=-3.
        m=RoomMap(dict(region_logical_radius_m=4.));m.update(g)
        self.assertGreater(len(m.rooms),1);self.assertTrue(m.portals)
        self.assertTrue(all(p['kind']=='logical_distance_boundary' for p in m.portals))
        self.assertTrue(all(p['tentative'] for p in m.portals))
        ids=m.labels.copy()
        for _ in range(3):g.frames+=1;m.update(g)
        np.testing.assert_array_equal(ids,m.labels);self.assertFalse(any(p['tentative'] for p in m.portals))

    def test_event_conditions_and_actual_inspection_gain(self):
        g,m,now,reached=manager(True)
        # No images, no request, even for deferred regions.
        m.memory[m.physical_region]['status']='DEFERRED';m.service_events(m.memory)
        self.assertEqual(m.scheduler.stats['requests'],0)
        t=dict(target_id='TH0001',state='uncertain',confidence=.6,inspection_count=1,needs_inspection=True,
               position=list(g.world((20,25)))+[1.],last_seen=now[0],last_evidence=dict(bbox=[2,2,12,20]))
        m.set_targets([t],True);image=np.full((36,64),128,np.uint8)
        m.observe_frame(image,now[0],[0.,0.,0.],[(20,25)]);m.service_events(m.memory)
        r=m.scheduler.pending['request'];self.assertEqual(r['event'],'TARGET_AMBIGUITY')
        self.assertEqual(r['target']['temperature_evidence'],{})
        deadline=time.monotonic()+1
        while m.scheduler.stats['valid']<1 and time.monotonic()<deadline:m.service_events(m.memory);time.sleep(.001)
        self.assertEqual(m.inspection_factor(t),1.25)
        self.assertTrue(m.targets[t['target_id']]['needs_inspection'])
        self.assertFalse(m.targets[t['target_id']].get('human_confirmed',False))
        # Stalled event follows; it cannot itself mark completion or issue motion.
        deadline=time.monotonic()+1
        while m.scheduler.stats['EXPLORATION_STALLED']<1 and time.monotonic()<deadline:m.service_events(m.memory);time.sleep(.001)
        self.assertGreaterEqual(m.scheduler.stats['EXPLORATION_STALLED'],1)

    def test_region_event_requires_two_evidenced_destinations_and_prior_changes_choice(self):
        g,m,now,reached=manager(True);local=m.physical_region;other=m.topology.at((55,25))
        m.observe_frame(np.zeros((36,64),np.uint8),10.,[0.,0.,0.],[(20,25),(55,25)])
        m.update(g,reached,[])
        m.memory[local]['status']='DEFERRED';m.service_events([other])
        self.assertNotIn('REGION_SWITCH',m.scheduler.stats)
        # Add a third topology hypothesis solely to exercise competing destination ranking.
        third=99;m.memory[third]=dict(m.memory[other],region_id=rid(third),status='UNEXPLORED')
        m.topology.rooms[third]=dict(m.topology.rooms[other]);m.topology.labels[50:55,50:55]=third
        m.frames[third]=m.frame
        m.scheduler=EventScheduler(dict(event_vlm_cooldown_s=0,event_vlm_event_cooldown_s=0,max_requests_per_run=10))
        m.memory[local]['status']='COMPLETED'
        m.service_events([other,third]);self.assertEqual(m.scheduler.pending['request']['event'],'REGION_SWITCH')
        deadline=time.monotonic()+1
        while not m.priors and time.monotonic()<deadline:m.service_events([other,third]);time.sleep(.001)
        a,b=candidate((55,25),.5),candidate((52,52),.49)
        self.assertIs(m.choose([a,b]),b)
        # Geometric gap larger than the capped prior still wins.
        m.destination=0;a.utility=1.;self.assertIs(m.choose([a,b]),a)

    def test_original_planner_baseline_and_feedback_closed_loop(self):
        g,pose,views,cfg=fixture();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
        p=TargetAwareNBV(cfg,clock=lambda:10.);v=p.plan(g,pose,views)
        self.assertIsNotNone(v);before=(g.log.copy(),g.covered.copy())
        self.assertTrue(astar(g.cell(pose),v.cell,g.safe(.38)))
        self.assertTrue(all(line_safe(a,b,g.safe(.38)) for a,b in zip(v.path,v.path[1:])))
        p.begin(v,g,pose)
        # Commit a measured-proxy execution observation from the original camera model.
        from runtime_evidence import measured_visibility
        from test_target_aware import R,K
        origin=np.array([pose[0],pose[1],pose[3]])
        cells=measured_visibility(g,origin,R,K,320,180)
        g.observe(cells,0,11.,origin);g.frames+=1
        p.feedback(v,g,True)
        self.assertEqual(len(p.room_manager.events),1)
        self.assertGreaterEqual(p.last_result['actual_gain_m2'],0.)
        self.assertIsNotNone(p.plan(g,pose,views))
        np.testing.assert_array_equal(g.log,before[0])

    def test_no_target_baseline_unchanged_when_disabled(self):
        from intent_exploration import ExplorationPlanner
        g,pose,views,cfg=fixture();cfg['region_by_region_enabled']=False
        a,b=TargetAwareNBV(cfg,clock=lambda:10.),ExplorationPlanner(cfg,clock=lambda:10.)
        va,vb=a.plan(g,pose,views),b.plan(g,pose,views)
        self.assertEqual((va.cell,va.yaw,va.path,va.utility),(vb.cell,vb.yaw,vb.path,vb.utility))

    def test_provider_failure_preserves_a_safe_nbv(self):
        g,pose,views,cfg=fixture();cfg.update(region_by_region_enabled=True,event_vlm_enabled=True,region_logical_radius_m=0.)
        p=TargetAwareNBV(cfg,clock=lambda:10.);before=p.plan(g,pose,views);self.assertIsNotNone(before)
        def broken(_):raise RuntimeError('provider unavailable')
        s=EventScheduler({},broken);p.room_manager.scheduler=s;r=request()
        s.submit(r);self.assertIsNone(drain(s,context(r)))
        after=p.plan(g,pose,views);self.assertIsNotNone(after)
        self.assertEqual((before.cell,before.yaw),(after.cell,after.yaw))
        self.assertTrue(astar(g.cell(pose),after.cell,g.safe(.38)))

    def test_vlm_changes_real_inspection_gain_without_confirming_or_deleting(self):
        g,pose,cam,t=target_fixture();cfg=config();cfg['region_by_region_enabled']=True
        p=TargetAwareNBV(cfg,clock=lambda:10.)
        self.assertTrue(p.accept_targets(dict(frame='odom',stamp=10.,camera=cam,targets=[t])))
        cell=g.cell(pose);before,_=p.inspect(g,pose,cell,0.)
        p.room_manager.target_priors[t['target_id']]=(1.25,10.,p.room_manager.target_state(t))
        after,_=p.inspect(g,pose,cell,0.)
        self.assertGreater(before,0.);self.assertAlmostEqual(after,1.25*before)
        p.room_manager.target_priors[t['target_id']]=(.75,10.,p.room_manager.target_state(t))
        reduced,_=p.inspect(g,pose,cell,0.);self.assertGreater(reduced,0.)
        self.assertTrue(p.target_packet['targets'][0]['needs_inspection'])
        self.assertFalse(p.target_packet['targets'][0].get('human_confirmed',False))

    def test_bearing_target_region_anchor_survives_presence_changes(self):
        g,m,now,reached=manager()
        left=m.physical_region;right=m.topology.at((55,25))
        m.set_targets([dict(target_id='bearing',position=None,observer_origin=list(g.world((20,25)))+[1.],needs_inspection=True)],True)
        m.presence(g,(*g.world((55,25)),0.,.7));m.update(g,reached,[])
        self.assertIn('bearing',m.memory[left]['pending_targets'])
        self.assertNotIn('bearing',m.memory[right]['pending_targets'])

    def test_memory_refreshes_during_execution_before_feedback(self):
        g,pose,views,cfg=fixture();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
        p=TargetAwareNBV(cfg,clock=lambda:10.);v=p.plan(g,pose,views);p.begin(v,g,pose)
        from runtime_evidence import measured_visibility
        from test_target_aware import R,K
        origin=np.array([pose[0],pose[1],pose[3]])
        cells=measured_visibility(g,origin,R,K,320,180)
        g.observe(cells,0,11.,origin);g.frames+=1
        p.refresh_region_memory(g,pose)
        self.assertIsNotNone(p.room_manager.current)
        self.assertGreater(sum(r['thermal_covered_cells'] for r in p.room_manager.memory.values()),0)
        self.assertEqual(sum(r['MOVE']+r['LOOK'] for r in p.room_manager.memory.values()),0)
        self.assertEqual(p.room_manager.current['cell'],v.cell)

    def test_logical_region_split_merge_preserves_cell_memory_and_targets(self):
        g,m,now,reached=manager();m.topology.cfg['region_logical_radius_m']=4.
        m.action_cells[25,20]=[2,0,0,0];m.action_cells[25,55]=[3,0,0,0]
        m.set_targets([dict(target_id='pending',position=list(g.world((55,25)))+[1.],needs_inspection=True)],True)
        for wide in (True,False,True):
            g.log[20:55,34:39]=-3.
            if not wide:g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.
            m.update(g,g.safe(.38),[])
            self.assertEqual(sum(r['MOVE'] for r in m.memory.values()),5)
            self.assertEqual(sum('pending' in r['pending_targets'] for r in m.memory.values()),1)

    def test_enabled_segmentation_replays_real_incremental_maps(self):
        from active_core import Grid
        from room_manager import RoomMap
        root=Path(__file__).resolve().parents[3]
        frames=sorted((root/'log/spatial_visual_v32/dataset').glob('frame_*/snapshot.npz'))
        if not frames:self.skipTest('historical measured map dataset unavailable')
        m=RoomMap(dict(region_logical_radius_m=8.));retained=[]
        for frame in frames:
            data=np.load(frame);meta=json.loads((frame.parent/'sensor.json').read_text())
            g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin']
            g.log[data['occ']==0]=-3.;g.log[data['occ']==100]=3.
            old=None if m.labels is None else m.labels.copy();before=g.log.copy();m.update(g)
            np.testing.assert_array_equal(g.log,before)
            if old is not None:
                shared=(old>0)&(m.labels>0)
                if shared.any():retained.append(float(np.mean(old[shared]==m.labels[shared])))
            self.assertFalse(np.any(m.labels[g.occupancy()!=0]))
        self.assertEqual(len(frames),20);self.assertGreater(np.mean(retained),.7)


if __name__=='__main__':unittest.main()
