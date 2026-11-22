"""Region intentions, strict grounded output, and existing safety contracts."""
import copy,json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from intent_exploration import IntentNBV,IntentRegionMemory,validate_intent,intent_prompt
from nbv_planner import NBVViewpoint
from test_room_manager import house
from test_frontier_search import fixture
from active_core import line_safe
from semantic_core import digest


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

    def test_strict_intent_and_frame_region_validation(self):
        self.assertEqual(validate_intent(response(),[evidence_region()])['intent'],'CONTINUE_CURRENT_REGION')
        for changes in ({'selected_region_id':'X'},{'evidence_frame_ids':['F_wrong']},{'evidence_type':'direct'},{'intent':'STOP'},{'intent':'EXPLORE_NEW_REGION'},{'intent':'GEOMETRY_FALLBACK'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):validate_intent(response(**changes),[evidence_region()])
        with self.assertRaises(ValueError):validate_intent(response(),[evidence_region(False)])
        d=json.loads(response());d['vx']=1.
        with self.assertRaises(ValueError):validate_intent(json.dumps(d),[evidence_region()])
        with self.assertRaises(ValueError):validate_intent(response().replace('"intent":','"intent":"OBSERVE_CURRENT","intent":'),[evidence_region()])

    def test_uncertain_fallback(self):
        d=validate_intent(response(intent='GEOMETRY_FALLBACK',selected_region_id=None,evidence_type='unavailable',confidence='low',evidence_frame_ids=[]),[])
        self.assertIsNone(d['selected_region_id'])

    def test_semantic_age_geometry_and_actual_region_gate(self):
        g,m,t=self.memory();a=view((20,25));b=view((55,25),.8);m.semantic_mode='semantic_exploration';m.choose([a,b]);k=m.topology.at(b.cell)
        ref=dict(id=f'T{k:04d}',topology_key=k,geometry_signature=m.signature(k,g))
        m.semantic_packet=dict(image_stamp=1.,active_region=f'T{m.physical_region:04d}',regions=[ref],result=dict(selected_region_id=ref['id'],intent='EXPLORE_NEW_REGION',reason='visible clue'))
        self.assertIs(m.choose([a,b]),b);self.assertEqual(m.selection['source'],'rgb_vlm')
        t[0]=40.;self.assertIs(m.choose([a,b]),a)
        t[0]=2.;ref['geometry_signature']='wrong';self.assertIs(m.choose([a,b]),a)

    def test_only_actually_sent_frames_can_support_intent(self):
        from vlm_client import VLMClient
        from unittest.mock import patch
        image=np.zeros((40,40,3),np.uint8);r=evidence_region()
        r['evidence']+=[dict(valid=True,frame_id='F_hidden',evidence_type='contextual')]
        d=dict(regions=[r],images=[dict(region_id='T0001',frame_id='F_1',label='T0001 F_1',rgb=image)],history=[],target_summary='unknown')
        c=dict(session_id='test',task='search',task_id=digest('search'),map_version='x',active_region='T0001')
        client=VLMClient(dict(base_url='https://example.com',min_call_interval_seconds=0))
        with patch.object(client,'_request',return_value={}) as request:
            client.select(image,image,d,c,1.,intent=True)
            refs=request.call_args.args[3][0]['evidence']
            self.assertEqual([e['frame_id'] for e in refs],['F_1'])
            with self.assertRaises(ValueError):validate_intent(response(evidence_frame_ids=['F_hidden']),request.call_args.args[3])

    def test_malformed_packet_cannot_enter_runtime_selection(self):
        g,pose,views,cfg=fixture();p=IntentNBV(cfg);p.plan(g,pose,views)
        r=evidence_region();r.update(topology_key=1,geometry_signature='bad')
        packet=dict(status='ok',protocol='region_intent_v4',session_id='x',task_id=digest('search'),image_stamp=1.,regions=[r],result=json.loads(response()))
        self.assertFalse(p.accept_intent(packet,'x','search'))
        self.assertIsNone(p.room_manager.semantic_packet)
        packet['image_stamp']=True;r['geometry_signature']='a'*20
        self.assertFalse(p.accept_intent(packet,'x','search'))

    def test_recorded_invalid_model_decisions_are_rejected(self):
        root=Path(__file__).resolve().parents[3]/'log/intent_exploration_v4/offline_30s'
        if not (root/'replay.json').exists():self.skipTest('actual API logs unavailable')
        count=0
        for row in json.loads((root/'replay.json').read_text())['api']:
            if not row.get('invalid_output_preview'):continue
            source=json.loads((root/(row['sample']+'_input.json')).read_text())
            with self.assertRaises(ValueError):validate_intent(row['invalid_output_preview'],source['decision']['regions'])
            count+=1
        self.assertEqual(count,2)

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
        c=p.semantic_context(g,p.candidates,'test',1.,'search',pose=pose)
        self.assertTrue(all(r['id'].startswith('T') and r['kind']=='geometric_region' for r in c['regions']))
        self.assertIn(c['active_region'],[r['id'] for r in c['regions']])
        self.assertTrue(all(r['history']['person_search_coverage']=='UNKNOWN' for r in c['regions']))
        self.assertFalse(p.accept_intent(dict(status='ok'), 'test','search'))


if __name__=='__main__':unittest.main()
