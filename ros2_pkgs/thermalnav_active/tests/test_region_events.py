"""Region/event invariants plus real planner/feedback and HTTP-adapter checks."""
import copy
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import astar, line_safe
from nbv_planner import NBVViewpoint, frontier_clusters
from region_exploration import RegionExploration, rid
from target_aware import TargetAwareNBV
from test_room_manager import house
from test_target_aware import config, fixture as target_fixture
from test_frontier_search import fixture

def test_frontier_reachability_dilation_matches_cluster_masks_at_map_edges():
    import cv2
    from region_exploration import reachable_frontier_ids
    rng=np.random.default_rng(1124)
    for radius in (0,1,4,9):
        reachable=rng.random((45,51))<.02
        reachable[0,0]=reachable[-1,-1]=True
        clusters=[rng.integers([0,0],[51,45],size=(12,2)) for _ in range(25)]
        clusters += [np.array([[0,0]]),np.array([[50,44]])]
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        expected=set()
        for i,cluster in enumerate(clusters):
            mask=np.zeros(reachable.shape,np.uint8);mask[cluster[:,1],cluster[:,0]]=1
            if np.any(reachable&(cv2.dilate(mask,kernel)>0)):expected.add(i)
        assert reachable_frontier_ids(reachable,clusters,kernel)==expected








def manager():
    cfg=config();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
    now=[10.];g=house();m=RegionExploration(cfg,lambda:now[0]);m.update(g)
    m.presence(g,(*g.world((20,25)),0.,.7));m.set_targets([],True)
    reachable=g.safe(.38);m.update(g,reachable,[])
    return g,m,now,reachable


def candidate(cell,utility):
    v=NBVViewpoint(cell,0.,set(),[cell],'MOVE');v.utility=utility
    v.components.update(expected_gain_m2=2.,inspection_gain=0.)
    return v





class RegionTests(unittest.TestCase):
    def test_completion_needs_distinct_observations_and_pending_target_blocks(self):
        g,m,now,reached=manager();g.covered[reached]=True
        for _ in range(4):m.update(g,reached,[])
        self.assertFalse(any(r['status']=='COMPLETED' for r in m.memory.values()))
        for _ in range(4):g.frames+=1;g.last_seen[reached]=10.+g.frames;m.update(g,reached,[])
        self.assertTrue(all(r['status']=='COMPLETED' for r in m.memory.values()))
        m.set_targets([dict(target_id='TH1',position=list(g.world((20,25)))+[1.],needs_inspection=True)],True)
        m.update(g,reached,[]);self.assertNotEqual(m.memory[m.physical_region]['status'],'COMPLETED')
        self.assertEqual(m.memory[m.physical_region]['pending_targets'],['TH1'])
        m.set_targets([],False);g.frames+=1;m.update(g,reached,[])
        self.assertNotEqual(m.memory[m.physical_region]['status'],'COMPLETED')

    def test_blocked_frontiers_and_no_candidates_defer(self):
        g,m,now,reached=manager();g.covered[:]=True
        blocked=np.array([[55,25],[56,25],[57,25]])
        reached[:,39:]=False
        for _ in range(4):g.frames+=1;g.last_seen[:]=10.+g.frames;m.update(g,reached,[blocked])
        other=m.topology.at((55,25));self.assertEqual(m.memory[other]['status'],'DEFERRED')
        self.assertEqual(m.memory[other]['unreachable_frontiers'],[0])
        m.prepare([]);now[0]+=16.;m.prepare([])
        self.assertEqual(m.memory[m.physical_region]['status'],'COMPLETED')

    def test_stay_switch_and_deferred_retry(self):
        g,m,now,reached=manager();local=m.physical_region;other=m.topology.at((55,25))
        a,b=candidate((20,25),.3),candidate((55,25),1.)
        self.assertIs(m.choose([a,b]),a)
        m.memory[local]['status']='DEFERRED';m.deferred_at[local]=now[0]
        self.assertIs(m.choose([a,b]),b)
        self.assertNotEqual(m.memory[local]['status'],'COMPLETED')
        m.memory[other]['status']='DEFERRED';m.deferred_at[other]=now[0]
        self.assertIsNone(m.choose([a,b]))
        now[0]+=31.;self.assertIsNotNone(m.choose([a,b]))

    def test_geometry_logical_regions_and_portal_stability(self):
        from active_core import Grid
        from room_manager import RoomMap
        g=Grid(.2,100);g.log[:]=3.;g.log[5:95,40:55]=-3.
        m=RoomMap(dict(region_logical_radius_m=4.));m.update(g)
        self.assertGreater(len(m.rooms),1);self.assertTrue(m.portals)
        self.assertTrue(all(p['kind']=='logical_distance_boundary' for p in m.portals))
        self.assertTrue(all(p['tentative'] for p in m.portals))
        ids=m.labels.copy()
        for _ in range(3):g.frames+=1;m.update(g)
        np.testing.assert_array_equal(ids,m.labels);self.assertFalse(any(p['tentative'] for p in m.portals))



    def test_original_planner_baseline_and_feedback_closed_loop(self):
        g,pose,views,cfg=fixture();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
        p=TargetAwareNBV(cfg,clock=lambda:10.);v=p.plan(g,pose,views)
        self.assertIsNotNone(v);before=(g.log.copy(),g.covered.copy())
        self.assertTrue(astar(g.cell(pose),v.cell,g.safe(.38)))
        self.assertTrue(all(line_safe(a,b,g.safe(.38)) for a,b in zip(v.path,v.path[1:])))
        p.begin(v,g,pose)
        # Commit a measured-proxy execution observation from the original camera model.
        from runtime_evidence import measured_visibility
        from test_target_aware import R,K
        origin=np.array([pose[0],pose[1],pose[3]])
        cells=measured_visibility(g,origin,R,K,320,180)
        g.observe(cells,0,11.,origin);g.frames+=1
        p.feedback(v,g,True)
        self.assertEqual(len(p.room_manager.events),1)
        self.assertGreaterEqual(p.last_result['actual_gain_m2'],0.)
        self.assertIsNotNone(p.plan(g,pose,views))
        np.testing.assert_array_equal(g.log,before[0])

    def test_no_target_baseline_unchanged_when_disabled(self):
        from intent_exploration import ExplorationPlanner
        g,pose,views,cfg=fixture();cfg['region_by_region_enabled']=False
        a,b=TargetAwareNBV(cfg,clock=lambda:10.),ExplorationPlanner(cfg,clock=lambda:10.)
        va,vb=a.plan(g,pose,views),b.plan(g,pose,views)
        self.assertEqual((va.cell,va.yaw,va.path,va.utility),(vb.cell,vb.yaw,vb.path,vb.utility))



    def test_bearing_target_region_anchor_survives_presence_changes(self):
        g,m,now,reached=manager()
        left=m.physical_region;right=m.topology.at((55,25))
        m.set_targets([dict(target_id='bearing',position=None,observer_origin=list(g.world((20,25)))+[1.],needs_inspection=True)],True)
        m.presence(g,(*g.world((55,25)),0.,.7));m.update(g,reached,[])
        self.assertIn('bearing',m.memory[left]['pending_targets'])
        self.assertNotIn('bearing',m.memory[right]['pending_targets'])

    def test_memory_refreshes_during_execution_before_feedback(self):
        g,pose,views,cfg=fixture();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
        p=TargetAwareNBV(cfg,clock=lambda:10.);v=p.plan(g,pose,views);p.begin(v,g,pose)
        from runtime_evidence import measured_visibility
        from test_target_aware import R,K
        origin=np.array([pose[0],pose[1],pose[3]])
        cells=measured_visibility(g,origin,R,K,320,180)
        g.observe(cells,0,11.,origin);g.frames+=1
        p.refresh_region_memory(g,pose)
        self.assertIsNotNone(p.room_manager.current)
        self.assertGreater(sum(r['thermal_covered_cells'] for r in p.room_manager.memory.values()),0)
        self.assertEqual(sum(r['MOVE']+r['LOOK'] for r in p.room_manager.memory.values()),0)
        self.assertEqual(p.room_manager.current['cell'],v.cell)

    def test_logical_region_split_merge_preserves_cell_memory_and_targets(self):
        g,m,now,reached=manager();m.topology.cfg['region_logical_radius_m']=4.
        m.action_cells[25,20]=[2,0,0,0];m.action_cells[25,55]=[3,0,0,0]
        m.set_targets([dict(target_id='pending',position=list(g.world((55,25)))+[1.],needs_inspection=True)],True)
        for wide in (True,False,True):
            g.log[20:55,34:39]=-3.
            if not wide:g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.
            m.update(g,g.safe(.38),[])
            self.assertEqual(sum(r['MOVE'] for r in m.memory.values()),5)
            self.assertEqual(sum('pending' in r['pending_targets'] for r in m.memory.values()),1)

    def test_enabled_segmentation_replays_real_incremental_maps(self):
        from active_core import Grid
        from room_manager import RoomMap
        root=Path(__file__).resolve().parents[3]
        frames=sorted((root/'log/spatial_visual_v32/dataset').glob('frame_*/snapshot.npz'))
        if not frames:self.skipTest('historical measured map dataset unavailable')
        m=RoomMap(dict(region_logical_radius_m=8.));retained=[]
        for frame in frames:
            data=np.load(frame);meta=json.loads((frame.parent/'sensor.json').read_text())
            g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin']
            g.log[data['occ']==0]=-3.;g.log[data['occ']==100]=3.
            old=None if m.labels is None else m.labels.copy();before=g.log.copy();m.update(g)
            np.testing.assert_array_equal(g.log,before)
            if old is not None:
                shared=(old>0)&(m.labels>0)
                if shared.any():retained.append(float(np.mean(old[shared]==m.labels[shared])))
            self.assertFalse(np.any(m.labels[g.occupancy()!=0]))
        self.assertEqual(len(frames),20);self.assertGreater(np.mean(retained),.7)


if __name__=='__main__':unittest.main()


def test_deferred_local_region_does_not_displace_productive_other_region():
 from unittest.mock import patch
 g,m,now,reachable=manager()
 m.cfg.update(efficiency_fix_enabled=True,thermal_centric_mode='v1_b')
 local=m.physical_region;other=next(k for k in m.memory if k!=local)
 a=candidate((20,25),.3);b=candidate((60,25),.1)
 m.groups={local:[a],other:[b]}
 m.memory[local]['status']='DEFERRED';m.memory[other]['status']='UNEXPLORED'
 with patch.object(m,'prepare'),patch.object(m,'task_blocked',return_value=False):
  assert m.choose([a,b]) is b
  # Still permit a different local task if no other region has an executable task.
  m.groups={local:[a]}
  assert m.choose([a]) is a
