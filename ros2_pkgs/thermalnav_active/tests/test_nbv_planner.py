import sys,unittest,math
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar
from nbv_planner import NBVPlanner,NBVViewpoint,predict_visibility,frontier_clusters


def fixture():
    g=Grid(.2,70,floor=0.,ground_method='legacy_height_threshold');g.log[4:-4,4:-4]=-3.
    R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
    K=np.array([[200.,0,160],[0,200,90],[0,0,1.]])
    views=[(np.array([.3,0.,.2]),R,K,320,180)]
    return g,(0.,0.,0.,.7),views


class NBVTests(unittest.TestCase):
    def planner(self,**kwargs):
        with open(Path(__file__).resolve().parents[1]/'config/nbv.yaml') as f:cfg=yaml.safe_load(f)
        cfg.update(kwargs);self.now=0.
        return NBVPlanner(cfg,clock=lambda:self.now)

    def test_prediction_matches_existing_known_visibility_and_never_writes(self):
        g,p,views=fixture();before=g.log.copy();coverage=g.covered.copy()
        known,unknown=predict_visibility(g,p,views)
        offset,R,K,w,h=views[0];reference=g.visible(np.array([p[0],p[1],p[3]])+offset,R,K,w,h)
        self.assertEqual(known,reference);self.assertTrue(unknown)
        np.testing.assert_array_equal(g.log,before);np.testing.assert_array_equal(g.covered,coverage)

    def test_observed_cells_have_zero_new_known_gain(self):
        g,pose,views=fixture();g.covered[:]=True;p=self.planner()
        self.assertIsNone(p.plan(g,pose,views));self.assertNotEqual(p.state,'SELECTED_LOOK')

    def test_wall_and_first_unknown_stop_prediction(self):
        g,pose,views=fixture();wall=g.cell((2.,0.))[0];g.log[:,wall]=3.
        known,unknown=predict_visibility(g,pose,views)
        self.assertFalse(any(c[0]>=wall for c in known|unknown))
        g.log[:,wall]=0.;known,unknown=predict_visibility(g,pose,views)
        self.assertTrue(unknown);self.assertFalse(any(c[0]>wall for c in known|unknown))

    def test_yaw_changes_gain(self):
        g,pose,views=fixture();front,_=predict_visibility(g,pose,views)
        for x,y in front:g.covered[y,x]=True
        back,_=predict_visibility(g,(*pose[:2],math.pi,pose[3]),views)
        self.assertGreater(sum(not g.covered[y,x] for x,y in back),sum(not g.covered[y,x] for x,y in front))

    def test_ring_frontier_looks_toward_local_unknown_not_centroid(self):
        g,pose,views=fixture();p=self.planner();clusters=frontier_clusters(g.occupancy())
        self.assertEqual(len(clusters),1)
        yaws=p._yaws(g,(60,35),pose,clusters[0],views,g.occupancy())
        self.assertLess(abs(yaws[len(yaws)//2]),.1)

    def test_candidates_reachable_and_footprint_safe(self):
        g,pose,views=fixture();g.log[:,40:43]=3.;p=self.planner()
        v=p.plan(g,pose,views);self.assertIsNotNone(v)
        for q in p.candidates:
            self.assertLess(q.cell[0],40);self.assertTrue(g.safe(.4)[q.cell[1],q.cell[0]])
            self.assertTrue(astar(g.cell(pose),q.cell,g.safe(.38)))

    def test_unsafe_current_pose_is_not_an_observation_candidate(self):
        g,pose,views=fixture();c=g.cell(pose);g.log[c[1],c[0]]=3.;p=self.planner()
        self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'MAP_INSUFFICIENT')

    def test_look_and_move_use_same_cost_and_score(self):
        g,pose,_=fixture();p=self.planner();start=g.cell(pose);points={(x,y) for x in range(40,50) for y in range(30,40)}
        look=NBVViewpoint(start,.5,set(),[start],'LOOK');move=NBVViewpoint((45,35),.5,set(),[start,(45,35)],'MOVE')
        for v in (look,move):v._visibility=(points,set());p.score(v,g,pose,np.full(g.log.shape,1.),.38)
        self.assertEqual(look.components['gain'],move.components['gain']);self.assertGreater(look.utility,move.utility)
        move._visibility=(points|{(x,y) for x in range(15,30) for y in range(15,30)},set());p.score(move,g,pose,np.full(g.log.shape,1.),.38)
        self.assertGreater(move.utility,look.utility)

    def test_actual_feedback_cooldown_expires_and_history_is_bounded(self):
        g,pose,views=fixture();p=self.planner(max_history=3)
        v=p.plan(g,pose,views);p.begin(v,g,pose);p.feedback(v,g,False,'motion timeout')
        first=p.history[p.key(v)]['until'];self.assertGreater(first,self.now)
        p.plan(g,pose,views);self.assertTrue(all(p.key(q)!=p.key(v) for q in p.candidates))
        self.now=first+1;p.plan(g,pose,views)
        self.assertTrue(any(p.key(q)==p.key(v) for q in p.candidates))
        for i in range(5):
            q=NBVViewpoint((5+5*i,10),0.,set(),[],'MOVE');p.begin(q,g,pose);p.feedback(q,g,False,'motion timeout')
        self.assertLessEqual(len(p.history),3)

    def test_valid_look_is_not_automatically_effective_and_stagnation_is_bounded(self):
        g,pose,views=fixture();p=self.planner(max_no_gain_actions=2);v=p.plan(g,pose,views)
        for _ in range(2):p.begin(v,g,pose);p.feedback(v,g,True)
        self.assertEqual(p.metrics['effective_looks'],0);self.assertEqual(p.metrics['zero_gain_actions'],2)
        self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'STALLED')
        self.now=p.stalled_until+1;p.begin(v,g,pose);g.observe({(35,35),(36,35),(37,35),(38,35),(39,35),(40,35)},0,1.,np.array([0.,0.,.9]));p.feedback(v,g,True)
        self.assertTrue(p.last_result['effective']);self.assertGreater(p.last_result['actual_gain_m2'],0.)

    def test_sensor_timeout_is_classified_separately_from_path_execution(self):
        g,pose,_=fixture();p=self.planner();v=NBVViewpoint(g.cell(pose),0.,set(),[],'MOVE')
        p.begin(v,g,pose);p.feedback(v,g,False,'sensor timeout: stale stereo')
        self.assertEqual(p.last_result['kind'],'sensor_timeout');self.assertEqual(p.metrics['sensor_timeouts'],1)
        self.assertEqual(p.metrics['move_timeouts'],0);self.assertGreater(p.history[p.key(v)]['until'],self.now)

    def test_no_frontier_alone_is_not_completion_and_missing_calibration_waits(self):
        g,pose,views=fixture();g.log[:]=3.;g.log[15:55,15:55]=-3.;p=self.planner(min_gain_m2=999.)
        self.assertEqual(len(frontier_clusters(g.occupancy())),0)
        self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'STALLED')
        self.assertIsNone(p.plan(g,pose,[]));self.assertEqual(p.state,'MAP_INSUFFICIENT')
        g.covered[15:55,15:55]=True
        self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'COMPLETE_LOCAL')
        g.log[:]=-3.;g.covered[:]=True
        self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'MAP_INSUFFICIENT')

    def test_changed_map_or_observation_invalidates_old_goal(self):
        g,pose,views=fixture();p=self.planner();v=p.plan(g,pose,views)
        g.covered[:]=True;self.assertIn('already observed',p.invalidated(v,g,pose,views))
        g.log[v.cell[1],v.cell[0]]=3.;self.assertIn('footprint',p.invalidated(v,g,pose,views))

    def test_thermal_hook_is_zero_and_scores_are_normalized(self):
        g,pose,views=fixture();p=self.planner();v=p.plan(g,pose,views)
        self.assertEqual(p.thermal_target_gain(v),0.)
        for q in p.candidates:
            for k in ('gain','cost','risk','revisit','thermal'):self.assertTrue(0.<=q.components[k]<=1.)


if __name__=='__main__':unittest.main()
