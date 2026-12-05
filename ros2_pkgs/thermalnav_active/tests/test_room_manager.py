"""Topology/memory invariants, then replay of measured Small House fixtures."""
import sys,unittest,json,time,ast
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar,line_safe
from room_manager import RoomMap,RoomManager
from intent_exploration import ExplorationPlanner
from nbv_planner import NBVViewpoint,NBVPlanner
from test_frontier_search import fixture


def house():
    g=Grid(.2,80);g.log[:]=3.
    g.log[10:65,5:34]=-3.;g.log[10:65,39:70]=-3.
    g.log[33:40,34:39]=-3.
    return g

class RoomTests(unittest.TestCase):
    def test_measured_neck_and_no_unknown_shortcut(self):
        g=house();m=RoomMap();m.update(g)
        self.assertNotEqual(m.at((20,25)),m.at((55,25)))
        self.assertGreaterEqual(len(m.portals),1)
        self.assertTrue(any(p['traversable'] for p in m.portals))
        self.assertTrue(np.all(m.labels[g.occupancy()!=0]==0))
        g.log[33:40,35:38]=0.;m.update(g)
        self.assertFalse(any(p['traversable'] for p in m.portals))

    def test_narrow_neck_does_not_grant_footprint_permission(self):
        g=house();g.log[33:40,34:39]=3.;g.log[35:38,34:39]=-3.
        m=RoomMap();m.update(g)
        self.assertTrue(m.portals)
        self.assertFalse(any(p['traversable'] for p in m.portals))
        self.assertFalse(astar((20,25),(55,25),g.safe(.38)))

    def test_unknown_walls_cannot_certify_door(self):
        g=house();g.log[30:33,34:39]=0.;g.log[40:43,34:39]=0.
        m=RoomMap();m.update(g)
        self.assertIsNone(m._wall_gap(g.occupancy(),(36,36),g.res))

    def test_no_split_in_open_space(self):
        g=Grid(.2,80);g.log[:]=3.;g.log[5:75,5:75]=-3.;m=RoomMap();m.update(g)
        self.assertEqual(len(m.rooms),1)

    def test_stable_ids_split_merge_and_memory_conservation(self):
        g=house();m=RoomManager({'min_actual_gain_m2':.2});m.update(g)
        left=m.topology.at((20,25));right=m.topology.at((55,25))
        m.action_cells[25,20]=[2,3,1,4];m.action_cells[25,55]=[1,1,0,2]
        g.log[5:10,5:34]=-3.;m.update(g)
        self.assertEqual(m.topology.at((20,25)),left);self.assertEqual(m.topology.at((55,25)),right)
        g.log[20:55,34:39]=-3.;m.update(g)
        self.assertEqual(len(m.topology.rooms),1)
        r=next(iter(m.memory[k] for k in m.topology.rooms));self.assertEqual(r['MOVE'],3);self.assertEqual(r['LOOK'],4)
        g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.;m.update(g)
        self.assertEqual(sum(m.memory[k]['MOVE'] for k in m.topology.rooms),3)
        self.assertEqual(sum(m.memory[k]['LOOK'] for k in m.topology.rooms),4)
        self.assertTrue(all(r['state']!='SEARCHED' for r in m.memory.values()))



    def test_active_anchor_follows_split_and_retired_memory_is_bounded(self):
        g=house();g.log[20:55,34:39]=-3.;m=RoomManager({'min_actual_gain_m2':.2});m.update(g)
        m.active=m.topology.at((55,25));m.active_anchor=(55,25)
        g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.;m.update(g)
        self.assertEqual(m.active,m.topology.at((55,25)))
        self.assertEqual(set(m.memory),set(m.topology.rooms))


    def test_cell_gain_attributed_to_observed_room_not_target_or_transit(self):
        g=house();m=RoomManager({'min_actual_gain_m2':.2});m.update(g)
        v=NBVViewpoint((55,25),0.,set(),[(20,25),(55,25)],'MOVE');m.begin(v,g,(0.,0.,0.,.5))
        g.covered[25,20]=True;g.covered[25,55]=True
        result=dict(success=True,actual_gain_m2=.08,timing={'valid_new_frame':True})
        m.feedback(g,result)
        self.assertAlmostEqual(result['room_feedback']['gain_m2'],.04)
        self.assertEqual(m.diagnostic()['search_reentries'],0)
        self.assertEqual(m.diagnostic()['searched_claims'],0)

    def test_real_fixture_safe_candidates_and_read_only_map(self):
        g,pose,views,cfg=fixture();p=ExplorationPlanner(cfg);before=(g.log.copy(),g.covered.copy())
        v=p.plan(g,pose,views,policy='exploration');self.assertIsNotNone(v)
        safe=g.safe(.4+cfg['goal_margin_m'])
        self.assertTrue(safe[v.cell[1],v.cell[0]])
        self.assertTrue(all(line_safe(a,b,g.safe(.38)) for a,b in zip(v.path,v.path[1:])))
        self.assertTrue(np.array_equal(g.log,before[0]));self.assertTrue(np.array_equal(g.covered,before[1]))
        self.assertIn('room_id',v.components)

    def test_actual_small_house_incremental_replay(self):
        root=Path(__file__).resolve().parents[3]
        frames=sorted((root/'log/spatial_visual_v32/dataset').glob('frame_*/snapshot.npz'))
        if not frames:self.skipTest('real capture dataset unavailable')
        m=RoomManager({'min_actual_gain_m2':.2});rows=[]
        for f in frames:
            data=np.load(f);meta=json.loads((f.parent/'sensor.json').read_text())
            g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin']
            g.log[data['occ']==0]=-3.;g.log[data['occ']==100]=3.;g.covered[:]=data['covered']
            before=(g.log.copy(),g.covered.copy());t=time.monotonic();m.update(g)
            labels=m.topology.labels.copy();revision=m.topology.revision;m.update(g)
            self.assertTrue(np.array_equal(labels,m.topology.labels));self.assertEqual(revision,m.topology.revision)
            self.assertTrue(np.array_equal(g.log,before[0]));self.assertTrue(np.array_equal(g.covered,before[1]))
            self.assertFalse(np.any(m.topology.labels[data['occ']!=0]))
            rows.append(dict(frame=f.parent.name,stamp=meta['stamp'],rooms=len(m.topology.rooms),portals=len(m.topology.portals),ms=1000*(time.monotonic()-t)))
        out=root/'log/room_aware_v33'
        if out.exists():(out/'offline_replay.json').write_text(json.dumps(rows))
        self.assertEqual(len(rows),20)

    def test_room_debug_is_separate_from_camera_commit(self):
        path=Path(__file__).resolve().parents[1]/'scripts/active_visualization.py'
        source=ast.parse(path.read_text());klass=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='ActiveVisualization')
        pair=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='on_pair')
        calls=[n.func.attr for n in ast.walk(pair) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertNotIn('publish_rooms',calls)



if __name__=='__main__':unittest.main()


def fork():
 from test_target_aware import config
 from region_exploration import RegionExploration
 from types import SimpleNamespace as S
 cfg=config();cfg.update(region_by_region_enabled=True,region_logical_radius_m=0.)
 g=Grid(.2,90,floor=0.);g.log[:]=3.;labels=np.zeros_like(g.log,np.int32)
 for key,ys,xs in ((1,slice(32,58),slice(32,58)),(2,slice(61,88),slice(32,58)),(3,slice(32,58),slice(61,88)),(4,slice(2,29),slice(32,58)),(5,slice(32,58),slice(2,29))):g.log[ys,xs]=-3.;labels[ys,xs]=key
 for ys,xs,key in ((slice(58,61),slice(41,49),2),(slice(41,49),slice(58,61),3),(slice(29,32),slice(41,49),4),(slice(41,49),slice(29,32),5)):g.log[ys,xs]=-3.;labels[ys,xs]=key
 g.frames=1;g.last_scan=10.;g.covered[35:50,35:50]=True;g.last_seen[g.covered]=10.
 m=RegionExploration(cfg,lambda:10.);m.grid=g;m.topology.labels=labels;m.topology.previous_occ=g.occupancy().copy();m.physical_region=1;m.last_presence=(44,44);m.start_cell=(44,44)
 m.thermal_observation=dict(values=np.where(g.covered,0,-1).astype(np.int8),stamp=10.,frame_id='odom',resolution=g.res,origin=[g.origin,g.origin])
 m.topology.rooms={k:dict(area_m2=float(np.count_nonzero(labels==k)*g.res**2),room_id=f'T{k:04d}',kind='measured_test_region',neighbors=[],region_version=1) for k in range(1,6)}
 m.memory={k:dict(m.topology.rooms[k],region_id=f'T{k:04d}',status='ACTIVE' if k==1 else 'COMPLETED' if k==4 else 'UNEXPLORED' if k==2 else 'PARTIAL',thermal_coverage=.4,thermal_required_cells=100,thermal_covered_cells=40,pending_targets=[],frontier_ids=[],candidate_count=1,valid_observations=0,actual_new_m2=0.,reachable_cells=100) for k in range(1,6)}
 portals=[]
 for i,(neighbor,cell) in enumerate(((2,(44,59)),(3,(59,44)),(4,(44,30)),(5,(30,44))),1):
  # All four doors have actual occupied jamb support. One is excluded as
  # tentative/unavailable, and one leads to a completed region.
  width=m.topology._wall_gap(g.occupancy(),cell,g.res)
  assert width is not None
  portals.append(dict(portal_id=f'P{i:03d}',rooms=[1,neighbor],cell=list(cell),kind='measured_geometric_neck',width_m=width,wall_supported=True,tentative=i==4,traversable=i!=4,passed_count=i-1,observed=True))
 m.topology.portals=portals;m.topology.revision=1
 safe=g.safe(.38)
 from active_core import astar
 m.groups={}
 for key,cell,utility in ((1,(44,44),.4),(2,(44,70),.9),(3,(70,44),.88),(4,(44,20),.92),(5,(20,44),.93)):
  path=astar((44,44),cell,safe)
  m.groups[key]=[S(cell=cell,utility=utility,yaw=0.,action='MOVE',path=path,components={'expected_gain_m2':2.})]
 return g,m
