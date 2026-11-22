"""Safe NBV resampling; the frozen ROS fixture contains no simulator truth."""
import sys
import unittest
from pathlib import Path
import numpy as np
import yaml
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar,ray
from nbv_planner import NBVPlanner,NBVViewpoint,ray_visibility
from runtime_evidence import navigation_outcomes,waypoint_skippable


def fixture(filename='frontier_sampling.npz'):
    # Captured during LOOK in Small House. Test-only completion below builds
    # a deterministic exhaustion case, not claimed as replay of live state.
    s=np.load(Path(__file__).parent/'data'/filename)
    g=Grid(float(s['resolution']),len(s['occupancy']),float(s['floor']))
    g.origin=float(s['origin']);g.log[s['occupancy']==0]=-3.;g.log[s['occupancy']==100]=3.
    g.covered[:]=s['covered'];g.ground.normal=s['normal'];g.ground.offset=float(s['offset']);g.ground.ready=True
    views=[(s[f'camera{i}_offset'],s[f'camera{i}_R'],s[f'camera{i}_K'],*s[f'camera{i}_size']) for i in range(2)]
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/nbv.yaml').read_text());cfg['hierarchical_enabled']=True
    return g,s['pose'],views,cfg


class FrontierSearchTests(unittest.TestCase):
    def test_near_corner_cannot_be_popped_while_following_segment_is_unsafe(self):
        from active_core import line_safe
        g=Grid(.2,12);safe=np.ones((12,12),bool);safe[4,3]=False
        start=(3,3);corner=(4,3);goal=(4,6)
        pose=(g.origin+3.99*g.res,g.world(start)[1])
        self.assertTrue(line_safe(start,corner,safe));self.assertTrue(line_safe(corner,goal,safe))
        self.assertFalse(line_safe(start,goal,safe))
        self.assertLess(np.linalg.norm(np.array(pose)-g.world(corner)),.22)
        self.assertFalse(waypoint_skippable(g,pose,[corner,goal],safe))
        self.assertTrue(waypoint_skippable(g,g.world(corner),[corner,goal],safe))
        self.assertTrue(waypoint_skippable(g,g.world(goal),[goal],safe))
    def test_replanning_prediction_uses_actual_remaining_route_without_mutating_goal(self):
        _,_,views,cfg=fixture();g=Grid(.2,100,floor=0.,ground_method='legacy_height_threshold');g.log[:]=-3.;g.covered[:]=True
        for y in range(g.size):
            for x in range(g.size):
                wx,wy=g.world((x,y))
                if -4.8<wx<-3.8 and 5.8<wy<7.2:g.covered[y,x]=False
        pose=(0.,0.,0.,.7);original=[g.cell((-4.,0.)),g.cell((-4.,4.)),g.cell((4.,4.))]
        v=NBVViewpoint(original[-1],3.14159,set(),list(original),'MOVE');p=NBVPlanner(cfg)
        self.assertEqual(p.invalidated(v,g,pose,views),'')
        actual=[g.cell((0.,0.)),g.cell((4.,0.)),g.cell((4.,4.))]
        self.assertIn('already observed',p.invalidated(v,g,pose,views,path=actual))
        self.assertEqual(v.path,original)

    def test_failed_entry_is_shared_across_observe_yaw_but_bounded(self):
        g,pose,views,cfg=fixture();now=[0.];p=NBVPlanner(cfg,clock=lambda:now[0])
        start=g.cell(pose);goal=g.cell((pose[0]+2.,pose[1]));path=[start,goal]
        v=NBVViewpoint(goal,0.,set(),path,'MOVE');p.begin(v,g,pose)
        now[0]=13.;p.feedback(v,g,False,'NBV no progress: ALIGN action infeasible; reselect safe viewpoint')
        self.assertTrue(p.entry_blocked(g,pose,path))
        other=[start,g.cell((pose[0],pose[1]+2.))]
        self.assertFalse(p.entry_blocked(g,pose,other))
        now[0]=60.;self.assertFalse(p.entry_blocked(g,pose,path))
        self.assertEqual(p.metrics['move_stalls'],1)

    def test_productive_preemption_is_separate_from_completion_and_failures(self):
        base=dict(action='MOVE',success=False,kind='invalidated',effective=True,reason='candidate invalidated: expected coverage already observed or occluded',actual_gain_m2=2.,transit_gain_m2=2.)
        events=[dict(action='MOVE',success=True),base,dict(base,kind='move_timeout',reason='motion timeout'),dict(base,effective=False,actual_gain_m2=0.,transit_gain_m2=0.),dict(base,reason='current footprint no longer collision free'),dict(action='MOVE',censored=True)]
        result=navigation_outcomes(events)
        self.assertEqual(result['completed'],1);self.assertEqual(result['productive_preemptions'],1)
        self.assertEqual(result['execution_failures'],3);self.assertEqual(result['ended'],5)
        self.assertEqual(result['goal_completion_rate'],.2);self.assertEqual(result['execution_completion_rate'],.25)

    def test_actual_late_search_map_requires_transit_gain_without_lower_thresholds(self):
        g,pose,views,cfg=fixture('frontier_path_gain.npz');cfg.update(transit_observations=False,frontier_transfer_enabled=False)
        before=g.covered.copy();geometry=g.log.copy();p=NBVPlanner(cfg)
        for _ in range(6):self.assertIsNone(p.plan(g,pose,views))
        cfg['transit_observations']=True;p=NBVPlanner(cfg);v=p.plan(g,pose,views)
        self.assertIsNotNone(v);self.assertEqual(v.action,'MOVE')
        self.assertLess(v.components['endpoint_gain_m2'],cfg['min_move_gain_m2'])
        self.assertGreaterEqual(v.components['expected_gain_m2'],cfg['min_move_gain_m2'])
        self.assertGreater(v.components['transit_gain_m2'],0.);self.assertGreater(v.utility,cfg['min_score'])
        np.testing.assert_array_equal(g.covered,before);np.testing.assert_array_equal(g.log,geometry)

    def test_global_transfer_has_separate_geometry_objective_and_measured_feedback(self):
        from nbv_planner import frontier_clusters
        import cv2
        g,pose,views,cfg=fixture('frontier_path_gain.npz');cfg.update(min_gain_m2=999.,transit_observations=False)
        p=NBVPlanner(cfg);occ=g.occupancy();safe=g.safe(.38);start=g.cell(pose)
        _,labels=cv2.connectedComponents(safe.astype(np.uint8),8);reachable=labels==labels[start[1],start[0]]
        room=g.safe(.4+cfg['goal_margin_m']);probes=p.frontier_probes(g,pose,reachable,room,frontier_clusters(occ),occ)
        geometry=g.log.copy();coverage=g.covered.copy()
        v=p.frontier_transfer(g,pose,views,probes,safe,room,np.full(g.log.shape,1.),occ,.38)
        self.assertIsNotNone(v);self.assertEqual(v.components['decision_domain'],'geometry_frontier_transfer')
        self.assertLess(v.components['expected_gain_m2'],cfg['min_gain_m2'])
        self.assertGreaterEqual(len(v._geometry_targets),cfg['min_cluster_cells'])
        self.assertTrue(all(occ[y,x]<0 for x,y in v._geometry_targets));self.assertTrue(astar(start,v.cell,safe))
        np.testing.assert_array_equal(g.log,geometry);np.testing.assert_array_equal(g.covered,coverage)
        p.begin(v,g,pose)
        for x,y in v._geometry_targets:g.log[y,x]=-3.
        g.frames+=1;p.feedback(v,g,True)
        self.assertEqual(p.last_result['actual_gain_m2'],0.)
        self.assertGreater(p.last_result['actual_geometry_gain_m2'],0.)
        self.assertEqual(p.no_gain_streak,0);self.assertEqual(p.metrics['effective_observations'],0)
        self.assertIsNone(p.frontier_transfer(g,pose,views,[(start,None)],safe,room,np.full(g.log.shape,1.),g.occupancy(),.38))

    def test_transit_uses_remaining_forward_path_and_union_with_endpoint(self):
        g,_,views,cfg=fixture();pose=(3.,0.,0.,.5);p=NBVPlanner(cfg)
        v=NBVViewpoint(g.cell((4.,0.)),3.14,set(),[g.cell((-4.,0.)),g.cell((0.,0.)),g.cell((4.,0.))],'MOVE')
        calls=[]
        def visible(grid,at,*args):calls.append(at);return {(1,1)},{(2,2)}
        with patch('nbv_planner.predict_visibility',side_effect=visible):
            union,endpoint=p.execution_visibility(g,pose,v,views)
        self.assertEqual(union,endpoint);self.assertEqual(len(calls),4)
        self.assertTrue(all(x[0]>pose[0] and abs(x[2])<.01 for x in calls[1:]))
        self.assertEqual(calls[0][2],v.yaw)
        cfg['transit_observations']=False;calls.clear()
        with patch('nbv_planner.predict_visibility',side_effect=visible):NBVPlanner(cfg).execution_visibility(g,pose,v,views)
        self.assertEqual(len(calls),1)

    def test_batched_rays_match_reference_in_all_octants_and_stop_at_unknown(self):
        rng=np.random.default_rng(20261115)
        endpoints=np.array([(x,y) for x in range(17) for y in range(19)])
        for iteration in range(12):
            occ=rng.choice(np.array([-1,0,100],np.int8),(19,17),p=[.12,.8,.08])
            start=(int(rng.integers(17)),int(rng.integers(19)))
            if iteration<10:occ[start[1],start[0]]=0
            before=occ.copy();known,unknown=ray_visibility(occ,start,endpoints)
            for index,point in enumerate(endpoints):
                k=u=False
                for x,y in ray(start,tuple(point)):
                    value=occ[y,x]
                    if value==100:break
                    if value<0:
                        u=(x,y)==tuple(point);break
                    if (x,y)==tuple(point):k=True
                self.assertEqual(bool(known[index]),k)
                self.assertEqual(bool(unknown[index]),u)
            np.testing.assert_array_equal(occ,before)

    def test_new_standoffs_rescue_exhausted_regional_samples_without_lower_gates(self):
        g,pose,views,cfg=fixture();cfg['transit_observations']=False
        baseline=NBVPlanner(dict(cfg,frontier_search_batch_positions=0))
        for _ in range(10):
            v=baseline.plan(g,pose,views)
            if v is None:break
            self.assertEqual(v.action,'LOOK')
            for x,y in v._visibility[0]:g.covered[y,x]=True
        self.assertIsNone(v);self.assertGreater(baseline.details['reachable_frontier_clusters'],0)
        geometry=g.log.copy();coverage=g.covered.copy();p=NBVPlanner(cfg);v=p.plan(g,pose,views)
        self.assertIsNotNone(v);self.assertEqual(v.action,'MOVE')
        self.assertEqual(v.components['candidate_source'],'frontier_search')
        self.assertGreaterEqual(v.components['expected_gain_m2'],cfg['min_move_gain_m2'])
        self.assertGreater(v.utility,cfg['min_score'])
        self.assertGreaterEqual(v.components['expected_gain_m2']/v.components['time_seconds'],cfg['min_gain_per_second'])
        self.assertTrue(g.safe(.4+cfg['goal_margin_m'])[v.cell[1],v.cell[0]])
        self.assertTrue(astar(g.cell(pose),v.cell,g.safe(.38)))
        np.testing.assert_array_equal(g.log,geometry);np.testing.assert_array_equal(g.covered,coverage)

    def test_exhausted_batch_advances_without_bypassing_score_or_inventing_gain(self):
        g,pose,views,cfg=fixture();cfg.update(frontier_search_batch_positions=1,min_gain_m2=999.)
        p=NBVPlanner(cfg);starts=[]
        for _ in range(3):
            self.assertIsNone(p.plan(g,pose,views));d=p.details['frontier_search']
            starts.append(d['start']);self.assertEqual(d['batch_positions'],1)
            self.assertGreater(d['total_positions'],3);self.assertTrue(p.details['candidate_filters'])
        self.assertEqual(starts,[0,1,2])

    def test_future_height_preserves_measured_support_reference(self):
        g,pose,_,cfg=fixture();p=NBVPlanner(cfg)
        cell=g.cell((pose[0]+3.,pose[1]-2.));future=p.observation_pose(g,pose,cell,1.)
        self.assertAlmostEqual(float(g.ground.heights(np.array([pose[0],pose[1],pose[3]]))),float(g.ground.heights(np.array([future[0],future[1],future[3]]))))
        cfg['hierarchical_enabled']=False
        self.assertEqual(NBVPlanner(cfg).observation_pose(g,pose,cell,1.)[3],pose[3])

    def test_unsafe_current_pose_cannot_trigger_frontier_search(self):
        g,pose,views,cfg=fixture();x,y=g.cell(pose);g.log[y,x]=3.
        p=NBVPlanner(cfg);self.assertIsNone(p.plan(g,pose,views));self.assertEqual(p.state,'MAP_INSUFFICIENT')


if __name__=='__main__':unittest.main()
