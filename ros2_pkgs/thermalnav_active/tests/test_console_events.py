"""Console-only behavior: passive status, throttling, relay and VLM telemetry."""
import copy,json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from console_events import ConsoleEvents,ExplorationConsole,safe_text
from vlm_client import VLMClient
from semantic_core import digest


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.now=[0.];self.lines=[];self.events=ConsoleEvents('events',self.lines.append,lambda:self.now[0])
        self.status=dict(policy='intent_nav_nbv',state='MOVE',action_id=1,navigation_phase='ALIGN',move_yaw=1.,observe_yaw=2.,enabled=True,healthy=True,
            active_goal=dict(xy=[1.,2.],position_error=2.,yaw_error=1.,remaining_segments=3),action_outcome={},visual_coverage_m2=3.,travel_m=1.,semantic={'mode':'geometry_only'},
            nbv=dict(state='EXECUTING_MOVE',accepted_candidates=10,selected=dict(expected_gain_m2=4.,path_m=3.,time_seconds=15.),room_memory=dict(physical_region='T0001',selection=dict(intent='CONTINUE_CURRENT_REGION',selected_region_id='T0001',source='hierarchical_geometry',reason='productive local views'))))

    def test_passive_status_dedup_phase_outcomes(self):
        display=ExplorationConsole(self.events);before=copy.deepcopy(self.status)
        for _ in range(100):display.update(self.status,12.)
        self.assertEqual(before,self.status);self.assertEqual(sum('[PLAN]' in s for s in self.lines),1)
        self.assertEqual(sum('[EXEC]' in s for s in self.lines),1)
        self.assertEqual(sum('[PROGRESS]' in s for s in self.lines),1)
        self.status['navigation_phase']='FOLLOW';display.update(self.status,13.)
        self.assertEqual(sum('[EXEC]' in s for s in self.lines),2)
        self.status['action_outcome']=dict(id=1,action='MOVE',success=True,actual_gain_m2=2.,sim_elapsed=10.,reason='verified observation',timing={'valid_new_frame':True})
        display.update(self.status,14.);display.update(self.status,14.)
        self.assertEqual(sum('[RESULT]' in s for s in self.lines),1)
        self.now[0]=11.;display.update(self.status,23.)
        self.assertEqual(sum('[PROGRESS]' in s for s in self.lines),2)

    def test_vlm_return_is_distinct_from_actual_adoption(self):
        d=ExplorationConsole(self.events);d.update(self.status,1.)
        self.assertFalse(any('[APPLY]' in s for s in self.lines))
        self.status['nbv']['room_memory']['selection']['source']='rgb_vlm';d.update(self.status,2.);d.update(self.status,3.)
        self.assertEqual(sum('[APPLY]' in s for s in self.lines),1)

    def test_legacy_fusion_source_is_not_mislabeled_as_v4_adoption(self):
        self.status['nbv']['room_memory']={}
        self.status['semantic']=dict(mode='geometry_semantic_fusion',applied=True,reason='fresh_region_semantics')
        self.status['nbv']['selected'].update(semantic_adjustment=.15,semantic_reason='visible access')
        ExplorationConsole(self.events).update(self.status)
        self.assertTrue(any('来源=geometry_semantic_fusion' in s for s in self.lines))
        self.assertTrue(any('选中候选含语义调整' in s for s in self.lines))
        self.assertFalse(any('[APPLY]' in s for s in self.lines))

    def test_off_verbose_wait_throttle_and_pending_outcome(self):
        silent=[];ExplorationConsole(ConsoleEvents('off',silent.append)).update(self.status)
        self.assertFalse(silent)
        d=ExplorationConsole(self.events);self.status.update(state='IDLE',active_goal=None,navigation_phase='IDLE',action_outcome={'id':2,'action':'MOVE'})
        self.status['nbv'].update(state='WAIT_FRESH_MAP',reason='waiting for committed pair')
        for _ in range(30):d.update(self.status)
        self.assertEqual(sum('[WAIT]' in s for s in self.lines),1);self.assertFalse(any('[RESULT]' in s for s in self.lines))
        self.assertFalse(any('[TRACK]' in s for s in self.lines))
        self.events.mode='verbose';self.status['active_goal']={'position_error':1.};self.now[0]=15.;d.update(self.status)
        self.assertTrue(any('[TRACK]' in s for s in self.lines))

    def test_event_pipeline_results_and_sensor_blocking_are_visible_and_deduplicated(self):
        room=self.status['nbv']['room_memory']
        room['event_vlm']=dict(requests=4,valid=2,failures=1,stale=1,pending=False,provider_error=None)
        room['segmentation_backend']=dict(source='rose2',error='',regions_from_rose2=2,provisional_regions=1,responses=8,failures=1)
        self.status['diagnostic']='BLOCKED: stale monocular thermal pair'
        before=copy.deepcopy(self.status);display=ExplorationConsole(self.events)
        for _ in range(4):display.update(self.status,12.)
        self.assertEqual(sum('[EVENT_VLM]' in s for s in self.lines),1)
        self.assertTrue(any('请求=4 有效=2' in s for s in self.lines))
        self.assertTrue(any('[SEGMENT]' in s and 'ROSE2区=2' in s for s in self.lines))
        self.assertEqual(sum('[BLOCKED]' in s for s in self.lines),1)
        self.assertEqual(before,self.status)
        self.status['diagnostic']='valid paired observations';display.update(self.status,13.)
        self.assertTrue(any('[RECOVERED]' in s for s in self.lines))

    def test_secrets_and_images_never_reach_terminal(self):
        secret='test-private-token'
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':secret}):
            self.events.emit('VLM',secret+' sk-example_secret Bearer hidden-token data:image/jpeg;base64,YWJjZA==\n\x1b[31m')
        text=''.join(self.lines)
        for item in (secret,'sk-example_secret','hidden-token','YWJjZA==','\n','\x1b'):self.assertNotIn(item,text)
        self.assertIn('[redacted]',text);self.assertLessEqual(len(text),800)
        self.assertEqual(len(safe_text('x'*1000,40)),40)

    def test_follow_filters_and_reassembles_partial_records(self):
        script=Path(__file__).resolve().parents[1]/'scripts/console_events.py'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'group.log';path.write_text('raw Gazebo diagnostic\n[ThermalNav][PLAN] half')
            p=subprocess.Popen([sys.executable,str(script),'--follow',str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                time.sleep(.25)
                with path.open('a') as f:f.write(' record\nraw ROS warning\n')
                time.sleep(.35);p.send_signal(signal.SIGINT);out,err=p.communicate(timeout=3)
                self.assertEqual(out,'[ThermalNav][PLAN] half record\n');self.assertFalse(err)
            finally:
                if p.poll() is None:p.kill();p.wait()

    def test_vlm_telemetry_cache_rejection_budget_and_no_extra_calls(self):
        entries=[];cfg=dict(base_url='https://example.invalid/v1',model='mock',max_requests_per_run=2,min_call_interval_seconds=0)
        region=dict(id='T0001',active=True,history={'valid_observations':0},evidence=[dict(valid=True,frame_id='F1',evidence_type='contextual')])
        decision=dict(regions=[region],images=[dict(label='T0001 F1',frame_id='F1',region_id='T0001',rgb=np.zeros((12,12,3),np.uint8))],history=[],target_summary='unknown')
        ctx=dict(session_id='test',task='search',task_id=digest('search'),map_version='map1',active_region='T0001')
        valid=dict(intent='CONTINUE_CURRENT_REGION',selected_region_id='T0001',reason='visible access',evidence_type='contextual',confidence='medium',evidence_frame_ids=['F1'])
        client=VLMClient(cfg,event_sink=lambda e,f:entries.append((e,f)));image=np.zeros((12,12,3),np.uint8)
        def packet(result):return json.dumps(dict(choices=[dict(message=dict(content=json.dumps(result)))],usage={'total_tokens':23})).encode()
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
            response=opener.return_value.open.return_value.__enter__.return_value
            response.read.side_effect=[packet(valid),packet(dict(valid,evidence_frame_ids=['WRONG']))]
            a=client.select(image,image,decision,ctx,1.,force_offline=True,intent=True)
            self.assertEqual(a['status'],'ok');self.assertEqual(client.select(image,image,decision,ctx,1.,force_offline=True,intent=True),a)
            image[:]=20;b=client.select(image,image,decision,ctx,2.,force_offline=True,intent=True)
            self.assertEqual(b['status'],'error');self.assertEqual(b['reason'],'ValueError')
            image[:]=40
            with self.assertRaisesRegex(RuntimeError,'budget'):client.select(image,image,decision,ctx,3.,force_offline=True,intent=True)
            self.assertEqual(opener.return_value.open.call_count,2)
        self.assertEqual([e for e,_ in entries],['request_start','response_valid','cache_hit','request_start','response_error','skipped'])
        rejection=next(f for e,f in entries if e=='response_error')
        self.assertEqual(rejection['validation_reason'],'wrong_region_or_frame_evidence')
        self.assertNotIn('invalid_output_preview',rejection)

    def test_logging_failure_does_not_change_client(self):
        client=VLMClient({},event_sink=lambda *_:(_ for _ in ()).throw(RuntimeError('broken sink')))
        client.note('test');self.assertEqual(client.calls,0)


if __name__=='__main__':unittest.main()
