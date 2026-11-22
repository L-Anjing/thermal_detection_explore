import math,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exploration_memory import RegionMemory,ObservationBarrier
from active_core import Grid,Regions
from nbv_planner import NBVPlanner,NBVViewpoint
from test_nbv_planner import fixture
from test_nbv_feedback import config


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.now=0.;self.grid=Grid(.2,70);self.grid.log[:]=-3.
        self.memory=RegionMemory(Regions(),config(),lambda:self.now)

    def view(self,xy,score=1.,cells=None):
        c=self.grid.cell(xy);v=NBVViewpoint(c,0.,set(cells or {(35,35)}),[c],'MOVE')
        v.utility=score;v._visibility=(set(v.cells),set());v.components={};return v

    def prepare(self,views):
        self.memory.prepare(self.grid,self.grid.safe(.38),[],views)

    def result(self,gain=2.,success=True):
        return dict(success=success,actual_gain_m2=gain,predicted_gain_m2=6.,elapsed=10.,action='LOOK',low_yield=gain<1.5,timing=dict(timed_out=not success,cause='completed' if success else 'rotation_alignment_not_reached',valid_new_frame=success))

    def test_small_score_fluctuation_keeps_active_region_and_no_overlap_sum(self):
        a=self.view((0.,0.),1.);b=self.view((4.,0.),1.05)
        self.memory.begin(a,self.grid,(0.,0.,0.,.3));self.memory.entry_actions=3
        self.prepare([a,b,self.view((.4,0.),.9)])
        self.assertEqual(self.memory.record((0,0))['candidate_union_gain_m2'],self.grid.res**2)
        from test_room_manager import house
        from intent_exploration import IntentRegionMemory
        g=house();m=IntentRegionMemory(config(),lambda:self.now);m.update(g);m.grid=g
        m.presence(g,(*g.world((20,25)),0.,.3))
        a=NBVViewpoint((20,25),0.,set(),[(20,25)],'LOOK');a.utility=1.;a.components={}
        b=NBVViewpoint((55,25),0.,set(),[(20,25),(55,25)],'MOVE');b.utility=1.05;b.components={}
        self.assertIs(m.choose([a,b]),a)

    def test_material_improvement_lease_and_exhaustion_release(self):
        # The maintained region selector intentionally has no time/action lease.
        # Verify continuity, material improvement and exhaustion on measured
        # topology rather than require the retired metric-patch selector.
        from test_room_manager import house
        from intent_exploration import IntentRegionMemory
        g=house();m=IntentRegionMemory(config(),lambda:self.now);m.update(g);m.grid=g
        m.presence(g,(*g.world((20,25)),0.,.3))
        a=NBVViewpoint((20,25),0.,set(),[(20,25)],'LOOK');a.utility=1.;a.components={}
        b=NBVViewpoint((55,25),0.,set(),[(20,25),(55,25)],'MOVE');b.utility=1.1;b.components={}
        self.assertIs(m.choose([a,b]),a)
        self.now=121.;self.assertIs(m.choose([a,b]),a)
        b.utility=2.;self.assertIs(m.choose([a,b]),b)
        self.assertIs(m.choose([b]),b)
        self.now=1.;b.utility=.3
        for _ in range(2):m.events.append(dict(cell=[20,25],time=1.,success=False,valid_frame=False,gain_m2=0.,elapsed_s=10.,known_area_m2=m.memory[m.active]['area_m2']))
        self.assertIs(m.choose([a,b]),a)  # local LOOK is still eligible; no fake completion
        self.assertIs(m.choose([b]),b)  # no lock when local safe actions are absent

    def test_progress_is_actual_and_directional_views_do_not_sum(self):
        a=self.view((0.,0.));self.prepare([a]);self.memory.begin(a,self.grid,(0.,0.,0.,.3))
        before=self.grid.covered.copy();r=self.result(1.);self.memory.feedback(r)
        record=self.memory.record((0,0));self.assertEqual(record['actual_gain_m2'],1.)
        self.assertEqual(record['observations'],1);self.assertAlmostEqual(record['marginal_gain_m2_per_second'],.1)
        np.testing.assert_array_equal(before,self.grid.covered)

    def test_new_reachable_region_initializes_frontier_membership(self):
        self.memory.prepare(self.grid,self.grid.safe(.38),[np.array([[35,35],[36,35]])],[self.view((0.,0.))])
        self.assertEqual(self.memory.record((0,0))['frontier_ids'],[0])
        self.assertGreater(self.memory.record((0,0))['reachable_cells'],0)
        self.assertEqual(self.memory.record((0,0))['candidate_count'],1)

    def test_return_distance_is_actual_motion_on_return_to_prior_region(self):
        a=self.view((0.,0.));b=self.view((4.,0.))
        self.memory.begin(a,self.grid,(0.,0.,0.,.3));self.memory.feedback(self.result())
        self.memory.begin(b,self.grid,(0.,0.,0.,.3));self.memory.motion((4.,0.,0.,.3));self.memory.feedback(self.result())
        self.memory.begin(a,self.grid,(4.,0.,0.,.3));self.memory.motion((1.,0.,0.,.3));self.memory.feedback(self.result())
        self.assertEqual(self.memory.switches,2);self.assertEqual(self.memory.transfer_m,7.);self.assertEqual(self.memory.backtrack_m,3.)

    def test_move_duration_learns_only_success_and_excludes_timeouts(self):
        v=self.view((0.,0.));self.memory.begin(v,self.grid,(0.,0.,0.,.3))
        r=self.result();r.update(action='MOVE',predicted_time_s=5.,elapsed=20.,move_time_factor=1.)
        self.memory.feedback(r);factor=self.memory.move_factor();self.assertGreater(factor,1.)
        r.update(success=False,elapsed=90.);self.memory.feedback(r);self.assertEqual(self.memory.move_factor(),factor)

    def test_sensor_failure_is_recorded_without_blame_on_region_utility(self):
        v=self.view((0.,0.));self.memory.begin(v,self.grid,(0.,0.,0.,.3))
        r=self.result(0.,False);r['kind']='sensor_timeout'
        self.memory.feedback(r);self.memory.feedback(r)
        record=self.memory.record((0,0));self.assertEqual(record['failures'],2)
        self.assertEqual(record['failure_streak'],0);self.assertEqual(record['low_yield_streak'],0)

    def test_keeps_safe_paths_read_only_maps_and_zero_thermal_hook(self):
        g,pose,views=fixture();old=g.covered.copy();log=g.log.copy()
        p=NBVPlanner(config(hierarchical_enabled=True));v=p.plan(g,pose,views)
        self.assertIsNotNone(v);self.assertEqual(p.thermal_target_gain(v),0.)
        self.assertIn('region_id',v.components)
        self.assertGreaterEqual(v.components['transit_gain_m2'],0.)
        self.assertAlmostEqual(v.components['endpoint_gain_m2']+v.components['transit_gain_m2'],v.components['expected_gain_m2'])
        for q in p.candidates:
            self.assertTrue(all(g.safe(.38)[y,x] for x,y in q.path))
        np.testing.assert_array_equal(g.covered,old);np.testing.assert_array_equal(g.log,log)


class BarrierTests(unittest.TestCase):
    def test_completion_requires_committed_recent_synchronized_epoch(self):
        b=ObservationBarrier();self.assertFalse(b.ready(10.,10.,0.))
        b.commit(10.,9.,10.);self.assertFalse(b.ready(10.,10.,0.)) # no sync
        b.commit(10.,10.,9.);self.assertFalse(b.ready(10.,10.,0.)) # no map publication
        b.commit(10.,10.,10.);b.arm(10.,0.,False)
        self.assertTrue(b.ready(10.1,10.,1.));self.assertFalse(b.ready(13.,13.,2.))

    def test_timeout_waits_new_epoch_no_sleep_and_recovers_after_real_update(self):
        b=ObservationBarrier(timeout=5.);b.commit(10.,10.,10.);b.arm(10.2,0.,True)
        self.assertFalse(b.ready(10.3,10.3,1.));b.commit(10.,10.,10.)
        self.assertFalse(b.ready(10.4,10.4,6.));self.assertEqual(b.timeouts,1)
        self.assertEqual(b.diagnostic()['state'],'MAP_UPDATE_TIMEOUT')
        b.commit(10.5,10.5,10.5);self.assertTrue(b.ready(10.6,10.5,7.))
        self.assertEqual(b.diagnostic()['state'],'READY');self.assertEqual(b.timeouts,1)


if __name__=='__main__':unittest.main()
