import copy,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from session_metrics import SessionMetrics,atomic,report

class SessionTests(unittest.TestCase):
    def setUp(self):
        self.now=[0.];self.m=SessionMetrics(clock=lambda:self.now[0]);self.s=dict(state='IDLE',enabled=True,healthy=True,action_id=1,scan_frames=20,valid_pair_stamp=1.,active_goal=None,visual_coverage_m2=10.,travel_m=2.,MOVE=1,LOOK=0,move_completed=0,look_completed=0,nbv={'state':'STALLED','reason':'no useful safe candidate'})
    def test_ten_seconds_and_no_false_completion(self):
        self.assertIsNone(self.m.update(self.s,1.));self.now[0]=9.9;self.assertIsNone(self.m.update(self.s,10.9))
        self.now[0]=10.;r=self.m.update(self.s,11.);self.assertEqual(r['category'],'no_action_limit');self.assertFalse(r['building_search_complete'])
    def test_active_move_and_look_never_count_as_idle(self):
        for phase in ('ALIGN','FOLLOW','FINAL_ALIGN','LOOK','SENSOR_WAIT'):
            self.s.update(state='MOVE',active_goal={'xy':[1,2]},navigation_phase=phase);self.m.update(self.s,1.);self.now[0]+=30
            self.assertIsNone(self.m.update(self.s,31.))
    def test_startup_and_explicit_pause_not_stopped(self):
        self.s.update(action_id=0,scan_frames=0,valid_pair_stamp=-1,nbv={'state':'WAITING_MAP'})
        self.m.update(self.s,0.);self.now[0]=30;self.assertIsNone(self.m.update(self.s,30.))
        self.s.update(action_id=1,enabled=False);self.m.update(self.s,31.);self.now[0]=60;self.assertIsNone(self.m.update(self.s,60.))
    def test_command_resets_idle_and_safety_is_not_completion(self):
        self.m.update(self.s,1.);self.now[0]=9.;self.m.command(0,0,.4);self.assertIsNone(self.m.update(self.s,10.))
        self.now[0]=10;self.m.update(self.s,11.);self.now[0]=20;self.s['nbv']['reason']='no footprint clearance'
        self.assertEqual(self.m.update(self.s,21.)['category'],'safety_or_execution_stop')
    def test_measured_deltas_rates_outcomes_and_unknown_tokens(self):
        self.m.update(copy.deepcopy(self.s),10.);self.now[0]=60.;self.s.update(visual_coverage_m2=16.,travel_m=5.,move_completed=1,action_outcome=dict(id=1,action='MOVE',success=True,actual_gain_m2=6.));self.m.update(self.s,40.)
        self.m.event(dict(event='request_start',request_id='1'));self.m.event(dict(event='request_start',request_id='2'))
        self.m.event(dict(event='response_valid',request_id='1',usage={'total_tokens':10}));self.m.event(dict(event='response_valid',request_id='1',usage={'total_tokens':10}));self.m.event(dict(event='cache_hit',request_id='1'))
        d=self.m.snapshot();self.assertEqual(d['new_observed_proxy_m2'],6.);self.assertEqual(d['travel_m'],3.);self.assertEqual(d['m2_per_m'],2.);self.assertEqual(d['m2_per_sim_min'],12.)
        self.assertEqual(d['vlm_requests'],2);self.assertEqual(d['vlm_tokens_known'],10);self.assertEqual(d['vlm_usage_unknown_requests'],1);self.assertEqual(len(d['outcomes']),1)
    def test_sticky_old_fault_does_not_misclassify_current_idle(self):
        self.s['last_fault']='old alignment abort'
        self.m.update(self.s,1.);self.now[0]=10.
        self.assertEqual(self.m.update(self.s,11.)['category'],'no_action_limit')
        self.s['visual_coverage_m2']=15.
        self.assertEqual(self.m.snapshot()['new_observed_proxy_m2'],5.)

    def test_zero_distance_and_disabled_limit(self):
        self.m.limit=0;self.m.update(self.s,1.);self.now[0]=30;self.assertIsNone(self.m.update(self.s,31.));self.assertIsNone(self.m.snapshot()['m2_per_m'])
    def test_reused_action_log_does_not_count_previous_session(self):
        from contextlib import redirect_stdout
        import io
        self.m.update(self.s,1.)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'session.json';atomic(p,self.m.snapshot());a=Path(folder)/'actions.jsonl'
            previous=json.dumps(dict(id=99,action='MOVE',success=True))+'\n'
            a.write_text(previous+json.dumps(dict(id=1,action='MOVE',success=False,censored=True))+'\n')
            out=io.StringIO()
            with redirect_stdout(out):report(p,'idle',a,len(previous.encode()))
            self.assertIn('已记录结束=0',out.getvalue())

    def test_atomic_report_reads_censored_action_log(self):
        from contextlib import redirect_stdout
        import io
        self.m.update(self.s,1.)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'session.json';atomic(p,self.m.snapshot());a=Path(folder)/'actions.jsonl';a.write_text(json.dumps(dict(id=1,action='MOVE',success=False,censored=True))+'\n')
            out=io.StringIO()
            with redirect_stdout(out):report(p,'user_interrupt',a)
            self.assertIn('已记录结束=0',out.getvalue());self.assertIn('UNKNOWN',out.getvalue())

if __name__=='__main__':unittest.main()
