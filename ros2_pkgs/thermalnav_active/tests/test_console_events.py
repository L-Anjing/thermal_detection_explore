"""Console-only behavior: passive status, throttling, relay and sensitive-text redaction."""
import copy,json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from console_events import ConsoleEvents,ExplorationConsole,safe_text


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
        room['segmentation_backend']=dict(source='rose2',error='',regions_from_rose2=2,provisional_regions=1,responses=8,failures=1)
        self.status['diagnostic']='BLOCKED: stale monocular thermal pair'
        before=copy.deepcopy(self.status);display=ExplorationConsole(self.events)
        for _ in range(4):display.update(self.status,12.)
        self.assertTrue(any('[SEGMENT]' in s and 'ROSE2区=2' in s for s in self.lines))
        self.assertEqual(sum('[BLOCKED]' in s for s in self.lines),1)
        self.assertEqual(before,self.status)
        self.status['diagnostic']='valid paired observations';display.update(self.status,13.)
        self.assertTrue(any('[RECOVERED]' in s for s in self.lines))

    def test_secrets_and_images_never_reach_terminal(self):
        secret='test-private-token'
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':secret}):
            self.events.emit('STATUS',secret+' sk-example_secret Bearer hidden-token data:image/jpeg;base64,YWJjZA==\n\x1b[31m')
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




if __name__=='__main__':unittest.main()
