"""Region intentions, strict grounded output, and existing safety contracts."""
import copy,json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from intent_exploration import IntentNBV,IntentRegionMemory
from nbv_planner import NBVViewpoint
from test_room_manager import house
from test_frontier_search import fixture
from active_core import line_safe
from intent_exploration import digest


def view(cell,utility=.7,action='MOVE'):
    v=NBVViewpoint(cell,0.,set(),[cell],action);v.utility=utility
    v.components=dict(expected_gain_m2=2.,score=utility,time_seconds=5.,path_m=1.,region_id=[0,0]);return v


def evidence_region(active=True):
    return dict(id='T0001',active=active,history={'valid_observations':0},evidence=[dict(valid=True,frame_id='F_1',evidence_type='contextual')])


def response(**changes):
    d=dict(intent='CONTINUE_CURRENT_REGION',selected_region_id='T0001',reason='Visible access context',evidence_type='contextual',confidence='medium',evidence_frame_ids=['F_1']);d.update(changes);return json.dumps(d)


class IntentTests(unittest.TestCase):
    def memory(self):
        g=house();clock=[1.];m=IntentRegionMemory({'min_actual_gain_m2':.2},lambda:clock[0]);m.update(g);m.grid=g;m.presence(g,(*g.world((20,25)),0.,.5));return g,m,clock

    def test_stay_without_fixed_action_or_time_lease(self):
        g,m,t=self.memory();a=view((20,25));b=view((55,25),.8)
        self.assertIs(m.choose([a,b]),a);t[0]=10000.;self.assertIs(m.choose([a,b]),a)
        self.assertEqual(m.selection['intent'],'CONTINUE_CURRENT_REGION')
        b.utility=1.4;self.assertIs(m.choose([a,b]),b)

    def test_entry_observation_is_gain_filtered_not_spin_schedule(self):
        g,m,_=self.memory();a=view((20,25),.69,'LOOK');b=view((23,25),.7)
        self.assertIs(m.choose([a,b]),a);self.assertEqual(m.selection['intent'],'OBSERVE_CURRENT')
        self.assertIs(m.choose([b]),b)

    def test_target_selection_is_not_actual_region_entry(self):
        g,m,_=self.memory();old=m.active;b=view((55,25));m.choose([b]);m.begin(b,g,(*g.world((20,25)),0.,.5))
        self.assertEqual(m.active,old);self.assertEqual(m.physical_region,old);self.assertEqual(len(m.transitions),0)

    def test_valid_new_frames_needed_for_visit(self):
        g,m,_=self.memory();b=view((55,25));m.choose([b]);m.begin(b,g,(*g.world((20,25)),0.,.5))
        m.feedback(g,dict(success=False,actual_gain_m2=0.,timing={'valid_new_frame':True,'actual_pose':[*g.world((20,25)),0.]}))
        self.assertEqual(int(m.cell_visits.sum()),0);self.assertEqual(len(m.transitions),0)

    def test_no_candidates_no_searched_and_new_gain_reactivates(self):
        g,m,t=self.memory();k=m.active
        for i in range(2):m.events.append(dict(cell=[20,25],time=1.,success=True,valid_frame=True,gain_m2=.01,elapsed_s=2.,known_area_m2=m.memory[k]['area_m2']))
        m.prepare([]);self.assertEqual(m.memory[k]['state'],'SATURATED')
        m.prepare([view((20,25))]);self.assertEqual(m.memory[k]['state'],'EXPLORING')
        self.assertTrue(all(r['state']!='SEARCHED' for r in m.memory.values()))

    def test_split_merge_preserves_counts_not_copies(self):
        g,m,_=self.memory();m.cell_visits[25,20]=3;m.cell_visits[25,55]=2
        m.action_cells[25,20]=[1,2,0,3];m.action_cells[25,55]=[2,1,0,3]
        for wide in (True,False,True):
            g.log[20:55,34:39]=-3.
            if not wide:g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.
            m.update(g)
            self.assertEqual(sum(r['search_visits'] for r in m.memory.values()),5)
            self.assertEqual(sum(r['valid_observations'] for r in m.memory.values()),6)







    def test_original_executor_and_safety_sources_frozen(self):
        from test_mainline import MainlineTests
        audit=MainlineTests()
        audit.test_all_sensor_mapping_and_motion_sources_unchanged()
        audit.test_active_configuration_values_preserved()
        audit.test_all_real_frozen_choices_paths_gains_and_candidates_identical()

    def test_real_fixture_reuses_nbvs_astar_and_maps_unchanged(self):
        g,pose,views,cfg=fixture();p=IntentNBV(cfg);before=(g.log.copy(),g.covered.copy());v=p.plan(g,pose,views)
        self.assertIsNotNone(v);self.assertIn('region_intent',v.components)
        self.assertTrue(all(line_safe(a,b,g.safe(.38)) for a,b in zip(v.path,v.path[1:])))
        self.assertTrue(g.safe(.4+cfg['goal_margin_m'])[v.cell[1],v.cell[0]])
        self.assertTrue(np.array_equal(g.log,before[0]));self.assertTrue(np.array_equal(g.covered,before[1]))


if __name__=='__main__':unittest.main()
