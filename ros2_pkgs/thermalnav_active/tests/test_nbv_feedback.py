import math,sys,unittest
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from nbv_feedback import ExecutionTiming,LookTimeModel,continuous_gain
from nbv_planner import NBVPlanner,NBVViewpoint
from active_core import Grid


def config(**kwargs):
    with open(Path(__file__).resolve().parents[1]/'config/nbv.yaml') as f:cfg=yaml.safe_load(f)
    cfg.update(kwargs);return cfg


class FeedbackTests(unittest.TestCase):
    def test_planner_invalidations_are_censored_for_execution_time_model(self):
        p=LookTimeModel(config(),.4)
        p.update(1.,dict(total_s=8.,valid_new_frame=False),False,'candidate invalidated: expected coverage already observed or occluded')
        self.assertEqual(len(p.outcomes),0);self.assertEqual(len(p.samples),0)
        p.update(1.,dict(total_s=45.,timed_out=True,valid_new_frame=False),False,'motion timeout')
        self.assertEqual(len(p.outcomes),1);self.assertGreater(p.predict(1.)['failure_probability'],0.)

    def test_continuous_gain_preserves_order_and_legacy_weight_anchor(self):
        values=[0.,.2,3.,6.,6.16,9.48,30.,1e308]
        scores=[continuous_gain(a,6.) for a in values]
        self.assertTrue(all(a<b for a,b in zip(scores,scores[1:])))
        self.assertTrue(all(0.<=g<=1. for g in scores))
        self.assertAlmostEqual(2.*continuous_gain(6.,6.),1.)
        self.assertEqual(continuous_gain(1e308,1e308),.5)
        for area in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):continuous_gain(area,6.)

    def test_successful_time_feedback_and_angle_cost(self):
        m=LookTimeModel(config(),.4);old=m.predict(2.)['success_seconds']
        m.update(2.,dict(total_s=25.,alignment_s=22.,stable_wait_s=.8,frame_wait_s=2.2,valid_new_frame=True),True,'verified')
        self.assertGreater(m.predict(2.)['success_seconds'],old)
        self.assertGreater(m.predict(2.)['success_seconds'],m.predict(.6)['success_seconds'])
        self.assertEqual(m.predict(2.)['success_samples'],1)

    def test_candidate_scores_distinguish_616_and_948_square_metres(self):
        g=Grid(size=70);g.log[:]=-3.;p=NBVPlanner(config())
        positions=[(x,y) for x in range(15,55) for y in range(15,55)]
        candidates=[]
        for n in (154,237):
            v=NBVViewpoint((35,35),1.,set(),[(35,35)],'LOOK');v._visibility=(set(positions[:n]),set())
            self.assertTrue(p.score(v,g,(0.,0.,0.,.3),np.ones(g.log.shape),.38));candidates.append(v)
        a,b=candidates
        self.assertAlmostEqual(a.components['expected_gain_m2'],6.16);self.assertAlmostEqual(b.components['expected_gain_m2'],9.48)
        self.assertLess(a.components['gain'],b.components['gain']);self.assertLess(a.utility,b.utility)

    def test_timeout_is_censored_failure_not_normal_duration(self):
        m=LookTimeModel(config(),.4)
        m.update(2.,dict(total_s=12.,alignment_s=10.,valid_new_frame=True),True,'verified')
        before=m.predict(2.)
        m.update(2.,dict(total_s=45.,alignment_s=45.,valid_new_frame=False,timed_out=True,cause='rotation_alignment_not_reached'),False,'motion timeout')
        after=m.predict(2.)
        self.assertEqual(after['success_samples'],1);self.assertEqual(after['success_seconds'],before['success_seconds'])
        self.assertGreater(after['failure_probability'],0.);self.assertGreater(after['expected_seconds'],after['success_seconds'])
        count=len(m.outcomes)
        m.update(2.,dict(total_s=100.,censored=True),False,'run_ended')
        m.update(2.,dict(total_s=10.,valid_new_frame=False),True,'inconsistent frame record')
        self.assertEqual(len(m.outcomes),count)

    def test_passive_timing_breakdown_and_failure_cause(self):
        t=ExecutionTiming(0.,'LOOK');t.observe(4.,'LOOK',False,False,.1,.05)
        t.observe(5.,'LOOK',True,False,.1,.05)
        t.observe(7.,'LOOK',True,True,.1,.05)
        report=t.snapshot(7.2,True,'verified')
        self.assertEqual(report['alignment_s'],4.);self.assertEqual(report['stable_wait_s'],1.);self.assertEqual(report['frame_wait_s'],2.)
        self.assertAlmostEqual(sum(report[k] for k in t.totals),report['total_s']);self.assertTrue(report['valid_new_frame'])
        t=ExecutionTiming(0.,'LOOK');t.observe(40.,'FINAL_ALIGN',False,False,.1,.8)
        report=t.snapshot(45.,False,'motion timeout')
        self.assertEqual(report['cause'],'rotation_alignment_not_reached');self.assertEqual(report['frame_wait_s'],0.)

    def planner(self,**kwargs):
        self.now=0.;return NBVPlanner(config(**kwargs),clock=lambda:self.now)

    def outcome(self,p,g,v,success,actual_cells=0,predicted=6.):
        v.components=dict(expected_gain_m2=predicted,gain=.5,score=.7,time_seconds=8.,turn_rad=1.)
        p.begin(v,g,(0.,0.,0.,.3));self.now+=10.
        p.observe_execution('LOOK' if success else 'FINAL_ALIGN',True,success,.1,.04 if success else .8,(0.,0.,0.,.3))
        g.visual_new+=actual_cells;p.feedback(v,g,success,'verified' if success else 'motion timeout')

    def test_similar_failures_are_penalized_without_merging_yaw(self):
        g=Grid(size=50);g.log[:]=-3.;p=self.planner()
        a=NBVViewpoint((25,25),0.,set(),[],'LOOK');b=NBVViewpoint((25,25),math.pi/2,set(),[],'LOOK')
        self.outcome(p,g,a,False)
        self.assertGreater(p.revisit(a,g),0.);self.assertEqual(p.revisit(b,g),0.)
        self.assertNotEqual(p.key(a),p.key(b));self.assertTrue(p.is_cooled(a,g));self.assertFalse(p.is_cooled(b,g))
        self.outcome(p,g,b,True,50)
        self.assertEqual(len(p.history),2)
        self.assertNotEqual(p.key(a),p.key(NBVViewpoint(a.cell,.2,set(),[],'LOOK')))

    def test_high_prediction_low_real_gain_is_a_bounded_penalty(self):
        g=Grid(size=50);g.log[:]=-3.;p=self.planner()
        v=NBVViewpoint((25,25),0.,set(),[],'LOOK')
        self.outcome(p,g,v,True,6,predicted=6.) # 0.24m2: valid but only 4% of prediction.
        self.assertTrue(p.last_result['low_yield']);self.assertTrue(p.last_result['timing']['valid_new_frame'])
        self.assertGreater(p.revisit(v,g),.1);self.assertLessEqual(p.revisit(v,g),1.)
        self.assertAlmostEqual(p.history[p.key(v)]['actual_gain_m2'],.24)
        # Modest real gains remain valid exploration. Only this view is
        # discounted; it must not trigger a global no-gain navigation pause.
        self.assertEqual(p.no_gain_streak,0)
        self.now+=p.cfg['history_seconds']+1
        self.assertEqual(p.revisit(v,g),0.);self.assertFalse(p.is_cooled(v,g))

    def test_new_map_evidence_restores_penalty_and_cooldown(self):
        g=Grid(size=50);g.log[:]=-3.;p=self.planner()
        cells={(x,y) for x in range(25,30) for y in range(25,30)}
        v=NBVViewpoint((25,25),0.,cells,[],'LOOK');before=g.log.copy();covered=g.covered.copy()
        self.outcome(p,g,v,False)
        self.assertTrue(p.is_cooled(v,g));penalty=p.revisit(v,g)
        g.frames+=100
        self.assertTrue(p.is_cooled(v,g)) # A new timestamp alone is not new map evidence.
        g.log[25:28,25:30]=3.
        self.assertFalse(p.is_cooled(v,g));self.assertLess(p.revisit(v,g),penalty)
        # History recovery reads the map only; no prediction writes evidence.
        np.testing.assert_array_equal(g.covered,covered)
        self.assertTrue(np.all(g.log[:25]==before[:25]))

    def test_raw_prediction_and_actual_gain_are_retained(self):
        g=Grid(size=50);p=self.planner();v=NBVViewpoint((25,25),.2,set(),[],'LOOK')
        self.outcome(p,g,v,True,100,predicted=9.48)
        r=p.history[p.key(v)]
        self.assertEqual(r['predicted_gain_m2'],9.48);self.assertAlmostEqual(r['actual_gain_m2'],4.)
        self.assertEqual(r['events'][-1]['predicted_gain_m2'],9.48)
        self.assertEqual(p.last_result['normalized_gain'],.5)


if __name__=='__main__':unittest.main()
