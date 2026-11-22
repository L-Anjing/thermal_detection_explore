import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
from active_core import Grid
from runtime_evidence import measured_visibility,footprint_window,scan_idle_budget,MotionProgress
from test_nbv_planner import fixture
from nbv_planner import NBVPlanner,NBVViewpoint,predict_visibility
from test_nbv_feedback import config


class RuntimeEvidenceTests(unittest.TestCase):
    def test_failed_look_reselection_remains_failure_and_is_not_a_move_outcome(self):
        g,pose,views=fixture();now=[0.];p=NBVPlanner(config(hierarchical_enabled=True),clock=lambda:now[0]);v=NBVViewpoint(g.cell(pose),1.,set(),[g.cell(pose)],'LOOK');p.begin(v,g,pose)
        now[0]=13.;p.feedback(v,g,False,'NBV no progress: FINAL_ALIGN action infeasible; reselect safe viewpoint')
        self.assertFalse(p.last_result['success']);self.assertEqual(p.metrics['look_stalls'],1)
        self.assertEqual(p.metrics['move_stalls'],0);self.assertEqual(p.metrics['completed'],0)
        self.assertFalse(p.last_result['timing']['timed_out']);self.assertEqual(p.metrics['failures'],1)
    def test_settled_equivalent_arrival_refines_goal_without_changing_coverage(self):
        g,pose,views=fixture();now=[0.];p=NBVPlanner(config(hierarchical_enabled=True),clock=lambda:now[0]);v=NBVViewpoint(g.cell(pose),1.,set(),[g.cell(pose)],'LOOK')
        known,unknown=predict_visibility(g,(*g.world(v.cell),1.,pose[3]),views);v.cells=known|unknown
        g.last_scan=0.;p.begin(v,g,pose);actual=(*pose[:2],.9,pose[3]);old=g.covered.copy()
        self.assertFalse(p.refine_arrival(g,actual,views,'FINAL_ALIGN',0.))
        now[0]=1.2;self.assertFalse(p.refine_arrival(g,actual,views,'FINAL_ALIGN',0.)) # stale geometry cannot refine
        g.last_scan=1.2;self.assertTrue(p.refine_arrival(g,actual,views,'FINAL_ALIGN',0.))
        self.assertEqual(v.yaw,.9);self.assertEqual(p.active['orientation_refinement']['requested_yaw'],1.)
        np.testing.assert_array_equal(g.covered,old)
        self.assertFalse(p.refine_arrival(g,actual,views,'FINAL_ALIGN',0.)) # at most once

    def test_arrival_refinement_never_accepts_large_heading_error_or_moving_body(self):
        g,pose,views=fixture();g.last_scan=0.;p=NBVPlanner(config(hierarchical_enabled=True),clock=lambda:0.);v=NBVViewpoint(g.cell(pose),1.,{(35,35)},[g.cell(pose)],'LOOK');p.begin(v,g,pose)
        self.assertFalse(p.refine_arrival(g,(*pose[:2],.7,pose[3]),views,'FINAL_ALIGN',0.))
        self.assertFalse(p.refine_arrival(g,(*pose[:2],.9,pose[3]),views,'FINAL_ALIGN',.1))
        self.assertEqual(v.yaw,1.)
    def test_infeasible_motion_stalls_are_failures_not_free_timeout_extension(self):
        p=MotionProgress(0.,(0.,0.,0.),12.)
        p.observe(13.,(.01,0.,.01),'ALIGN');self.assertTrue(p.stalled())
        p.observe(14.,(.01,0.,.15),'ALIGN');self.assertFalse(p.stalled())
        p.observe(40.,(.01,0.,.15),'LOOK');self.assertFalse(p.stalled())
    def test_scan_budget_reserves_callback_time_without_changing_scan_payload(self):
        self.assertAlmostEqual(scan_idle_budget(.4,.5),.4)
        self.assertEqual(scan_idle_budget(.4,1.),0.)
        for invalid in (0.,-1.,1.1):
            with self.assertRaises(ValueError):scan_idle_budget(.2,invalid)
    def test_vectorized_visibility_preserves_real_frame_roll_pitch_occlusion(self):
        g,pose,views=fixture();g.log[:,51]=3.;g.log[12:18,20:45]=0.
        offset,R,K,w,h=views[0];old=g.covered.copy();before=g.log.copy()
        for yaw,pitch,roll in [(0.,0.,0.),(.7,.1,-.05),(-1.,-.12,.08),(2.9,.04,-.15)]:
            rotation=Rotation.from_euler('zyx',[yaw,pitch,roll]).as_matrix()@R
            origin=np.array([.3,-.2,.8])
            expected=g.visible(origin,rotation,K,w,h)
            self.assertEqual(expected,measured_visibility(g,origin,rotation,K,w,h))
        np.testing.assert_array_equal(g.covered,old);np.testing.assert_array_equal(g.log,before)

    def test_command_window_repeats_exact_footprint_rule_including_unknown_border(self):
        g=Grid(.2,30);g.log[:]=-3.;g.log[12,12]=3.;g.log[17,17]=0.
        for c in [(15,15),(12,12),(17,17),(0,0),(29,29)]:
            pose=g.world(c);e=footprint_window(g,pose,.38);w=np.asarray(e['occupancy']);copy=Grid(.2,len(w));copy.log[w==0]=-3.;copy.log[w==100]=3.
            self.assertEqual(bool(copy.safe(.38)[e['center'],e['center']]),bool(g.safe(.38)[c[1],c[0]]))

    def test_goals_keep_extra_execution_room_and_spatial_candidates(self):
        g,pose,views=fixture();g.log[20:45,48]=3.
        p=NBVPlanner(config(hierarchical_enabled=True));v=p.plan(g,pose,views)
        self.assertIsNotNone(v);room=g.safe(.58)
        self.assertTrue(all(room[q.cell[1],q.cell[0]] for q in p.candidates))
        self.assertGreater(len({tuple(q.components['region_id']) for q in p.candidates}),1)

    def test_extra_path_margin_does_not_remove_original_safe_door_route(self):
        g,pose,views=fixture();g.log[:,35]=3.;g.log[33:38,35]=-3.;pose=(-3.,0.,0.,.7)
        p=NBVPlanner(config(hierarchical_enabled=True));p.plan(g,pose,views)
        self.assertTrue(any(v.cell[0]>35 for v in p.candidates))


if __name__=='__main__':unittest.main()
