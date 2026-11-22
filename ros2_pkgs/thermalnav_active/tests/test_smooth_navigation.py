"""Collision/route identity regressions and forward-model navigation closed loops."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar,line_safe
from navigation_control import ForwardTracker,wrap
from path_navigation import segment_cells,segment_safe,route_safe,smooth_path,LookaheadTracker,path_signature
from active_node import ActiveNode
from nbv_planner import NBVPlanner,NBVViewpoint
from test_frontier_search import fixture


def open_grid():
    g=Grid(.1,160);g.log[:]=-3.
    return g


def corner_route(g):
    return [g.cell(x) for x in ((-3.,-2.),(0.,-2.),(0.,2.),(3.,2.))]


class SmoothNavigationTests(unittest.TestCase):
    def test_subcell_supercover_detects_thin_corner_and_gridline_contacts(self):
        safe=np.ones((12,12),bool);safe[3,4]=False
        self.assertFalse(segment_safe((1.,1.),(8.,5.),safe))
        safe[:]=True;safe[2,3]=False
        self.assertFalse(segment_safe((2.,2.),(3.,3.),safe))
        safe[:]=True;safe[3,3]=False
        self.assertFalse(segment_safe((3.5,2.),(3.5,6.),safe))
        self.assertTrue(segment_safe((1.1,1.2),(2.2,2.1),safe))
        self.assertFalse(segment_safe((-1.,1.),(2.,2.),safe))

    def test_safe_rounding_preserves_endpoints_and_never_mutates_map(self):
        g=open_grid();safe=g.safe(.38);path=corner_route(g);before=g.log.copy()
        smooth=smooth_path(g,path,safe,{})
        self.assertEqual(smooth[0],path[0]);self.assertEqual(smooth[-1],path[-1])
        self.assertGreater(len(smooth),len(path));self.assertTrue(route_safe(smooth,safe))
        self.assertTrue(any(float(x)!=int(x) for c in smooth for x in c))
        raw=sum(math.dist(a,b) for a,b in zip(path,path[1:]))
        actual=sum(math.dist(a,b) for a,b in zip(smooth,smooth[1:]))
        self.assertLess(actual,raw);np.testing.assert_array_equal(g.log,before)

    def test_rounding_cannot_cut_unknown_or_inflated_obstacle(self):
        g=open_grid();safe=np.ones(g.log.shape,bool);path=corner_route(g)
        # Block the inside of the first turn: fillet must shrink or fall back.
        safe[61:79,62:80]=False
        self.assertTrue(all(line_safe(a,b,safe) for a,b in zip(path,path[1:])))
        smooth=smooth_path(g,path,safe,{})
        self.assertTrue(route_safe(smooth,safe));self.assertEqual(smooth[0],path[0]);self.assertEqual(smooth[-1],path[-1])

    def test_large_initial_heading_and_rotation_footprint_keep_baseline_stops(self):
        g=open_grid();path=corner_route(g);safe=g.safe(.38);t=LookaheadTracker({})
        t.begin(0.,True);pose=(*g.world(path[0]),math.pi)
        v,w=t.step_route(g,pose,path,safe,False)
        self.assertEqual((v,w),(0.,0.));self.assertEqual(t.phase,'BLOCKED')
        v,w=t.step_route(g,pose,path,safe,True,body_speed=.2)
        self.assertEqual((v,w),(0.,0.));self.assertEqual(t.phase,'ALIGN')

    def test_new_obstacle_invalidates_remaining_route_before_motion(self):
        g=open_grid();path=smooth_path(g,corner_route(g),g.safe(.38),{});t=LookaheadTracker({});t.begin(0.,True)
        safe=g.safe(.38);goal=path[-1];safe[int(goal[1]),int(goal[0])]=False
        self.assertEqual(t.step_route(g,(*g.world(path[0]),0.),path,safe,True),(0.,0.))
        self.assertTrue(t.path_blocked)

    def test_braking_rollout_stops_for_unavoidable_short_approach(self):
        g=open_grid();t=LookaheadTracker({});safe=g.safe(.38)
        cell=g.cell((0.,0.));safe[cell[1],cell[0]+2]=False
        self.assertFalse(t._rollout_safe(g,(0.,0.,0.),.35,0.,.35,0.,safe))

    def test_baseline_dispatch_is_identical_and_new_candidates_score_their_rounded_path(self):
        g,pose,views,cfg=fixture();start=g.cell(pose);safe=g.safe(.38)
        baseline=NBVPlanner(cfg);goal=next((int(x),int(y)) for y,x in np.argwhere(safe) if math.dist((x,y),start)>8)
        self.assertEqual(baseline.plan_path(g,start,goal,safe),astar(start,goal,safe))
        cfg['smooth_navigation_enabled']=True;p=NBVPlanner(cfg)
        v=p.plan(g,pose,views);self.assertIsNotNone(v)
        self.assertEqual(v.components['route_signature'],path_signature(v.path));self.assertTrue(route_safe(v.path,safe))
        called=[]
        original=p.transit_visibility
        def visibility(grid,at,path,*args):called.append(path);return original(grid,at,path,*args)
        with patch.object(p,'transit_visibility',side_effect=visibility):p.execution_visibility(g,pose,v,views)
        self.assertIs(called[0],v.path)
        node=SimpleNamespace(smooth_navigation=True,current=v)
        ActiveNode.install_navigation_path(node,v.path)
        self.assertIs(node.visual_path,v.path);self.assertIs(node.current.path,node.visual_path)

    def test_forward_closed_loop_reaches_goal_with_fewer_midroute_stops(self):
        g=open_grid();safe=g.safe(.38);raw=corner_route(g);smooth=smooth_path(g,raw,safe,{})
        def run(enabled):
            path=smooth if enabled else raw;t=LookaheadTracker({}) if enabled else ForwardTracker()
            t.begin(0.,True);pose=[*g.world(path[0]),0.];body=0.;index=1;stops=0;steps=0
            for _ in range(1800):
                before=pose.copy()
                if enabled:
                    v,w=t.step_route(g,pose,path,safe,True,body)
                    self.assertFalse(t.path_blocked)
                else:
                    if index<len(path) and math.dist(pose[:2],g.world(path[index]))<.22:
                        index+=1
                    target=g.world(path[index]) if index<len(path) else None
                    v,w=t.step(pose,target,True,body)
                self.assertGreaterEqual(v,0.);self.assertLessEqual(v,.35+1e-8);self.assertLessEqual(abs(w),.4+1e-8)
                if math.dist(pose[:2],g.world(path[0]))>.5 and math.dist(pose[:2],g.world(path[-1]))>.5:stops+=int(v<.02)
                mid=pose[2]+w*.05;pose[0]+=v*math.cos(mid)*.1;pose[1]+=v*math.sin(mid)*.1;pose[2]=wrap(pose[2]+w*.1)
                a=((before[0]-g.origin)/g.res-.5,(before[1]-g.origin)/g.res-.5)
                b=((pose[0]-g.origin)/g.res-.5,(pose[1]-g.origin)/g.res-.5)
                self.assertTrue(segment_safe(a,b,safe));body=v;steps+=1
                if t.phase=='LOOK':break
            self.assertEqual(t.phase,'LOOK');self.assertLess(math.dist(pose[:2],g.world(path[-1])),.23)
            self.assertLess(abs(wrap(pose[2])),.09)
            return stops,steps
        baseline=run(False);smoothed=run(True)
        self.assertLess(smoothed[0],baseline[0]);self.assertLess(smoothed[1],baseline[1])

    def test_arrival_correction_keeps_original_window_safety_and_fixed_observation_points(self):
        g,pose,views,cfg=fixture();cfg.update(smooth_navigation_enabled=True)
        p=NBVPlanner(cfg,clock=lambda:10.);g.last_scan=10.;found=False
        for dx in range(-10,11):
            old=g.cell((pose[0]+dx*.2,pose[1]));q=(*g.world(old),pose[2],pose[3])
            v=NBVViewpoint(old,pose[2],set(),[g.cell(pose),old],'MOVE');p.begin(v,g,q)
            actual=(q[0]+.3,q[1],q[2],q[3])
            if p.refine_arrival_position(g,actual,views,0.):
                self.assertLessEqual(math.dist(g.world(old),g.world(v.cell)),.35)
                self.assertLess(math.dist(actual[:2],g.world(v.cell)),.22)
                self.assertEqual(v.path[-1],v.cell);self.assertGreaterEqual(p.active['position_refinement']['predicted_overlap'],.85)
                self.assertFalse(p.refine_arrival_position(g,actual,views,0.));found=True;break
        self.assertTrue(found)

    def test_arrival_correction_cannot_drop_a_target_or_extend_arrival_tolerance(self):
        g,pose,views,cfg=fixture();cfg.update(smooth_navigation_enabled=True)
        p=NBVPlanner(cfg,clock=lambda:10.);g.last_scan=10.;old=(287,257);q=(*g.world(old),pose[2],pose[3])
        v=NBVViewpoint(old,pose[2],set(),[g.cell(pose),old],'MOVE');p.begin(v,g,q)
        p.inspect=lambda grid,pose,cell,yaw:(0.,[dict(target_id='keep',gain=1. if cell==old else 0.)])
        self.assertFalse(p.refine_arrival_position(g,(q[0]+.3,q[1],q[2],q[3]),views,0.))
        self.assertFalse(p.refine_arrival_position(g,(q[0]+.36,q[1],q[2],q[3]),views,0.))
        self.assertEqual(v.cell,old)


if __name__=='__main__':unittest.main()
