import sys,unittest,importlib.util
from pathlib import Path
from importlib.machinery import SourceFileLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from execution_observer import PoseStability,execution_time
from navigation_control import ForwardTracker,wrap

class ExecutionTests(unittest.TestCase):
    def test_pause_low_rtf_and_resume_use_physical_time(self):
        self.assertEqual(execution_time('simulation',10.,2.),2.)
        self.assertEqual(execution_time('simulation',110.,2.),2.)
        self.assertEqual(execution_time('simulation',120.,2.1),2.1)
        self.assertEqual(execution_time('wall',120.,2.1),120.)
        elapsed=execution_time('simulation',1000.,30.)-execution_time('simulation',0.,0.)
        self.assertLess(elapsed,45.)  # no timeout caused by a long wall pause

    def test_read_only_stability_distinct_measurements_and_clock_reset(self):
        s=PoseStability();s.update(1.,(0.,0.,0.));s.update(1.,(0.,0.,0.))
        self.assertFalse(s.ready())
        s.update(1.8,(0.,0.,.01));self.assertTrue(s.ready())
        s.update(1.9,(0.,0.,.04));self.assertFalse(s.ready())
        s.update(.1,(0.,0.,0.));self.assertFalse(s.ready())

    def test_original_tracker_default_outputs_identical_on_real_trace(self):
        root=Path(__file__).resolve().parents[3];old=root/'log/execution_v341/navigation_control.py.before'
        if not old.exists():self.skipTest('local pre-change audit absent')
        spec=importlib.util.spec_from_loader('tracker_before_341',SourceFileLoader('tracker_before_341',str(old)));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        a=m.ForwardTracker();b=ForwardTracker();a.begin(2.9,False);b.begin(2.9,False)
        import json
        f=root/'log/local_efficiency_v34/optimized_actions.commands.jsonl'
        if not f.exists():self.skipTest('retained real trace absent')
        for line in f.read_text().splitlines():
            r=json.loads(line);self.assertEqual(a.step(r['pose'],None,r['verified_safe'],r['body_speed']),b.step(r['pose'],None,r['verified_safe'],r['body_speed']))



if __name__=='__main__':unittest.main()
