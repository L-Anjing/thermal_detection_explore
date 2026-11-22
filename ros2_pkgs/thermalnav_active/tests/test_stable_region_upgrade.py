import sys,unittest,tempfile,copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stable_regions import StableRegions
from rose2_backend import ROSE2Bridge
from active_core import Grid

class StableRegionTests(unittest.TestCase):
 def test_expansion_raw_id_permutation_split_merge_and_missing_reacquisition(self):
  t=StableRegions({'region_topology_confirmations':2});occ=np.full((50,50),-1,np.int8);occ[5:35,5:25]=0;raw=np.where(occ==0,7,0)
  first,ok=t.associate(raw,occ,{7:'rose2'},1.);self.assertTrue(ok);identity=int(first[10,10])
  occ[5:35,25:40]=0;raw=np.where(occ==0,99,0);grown,ok=t.associate(raw,occ,{99:'rose2'},11.);self.assertEqual(grown[10,10],identity);self.assertEqual(grown[10,35],identity)
  thermal=np.zeros_like(occ,bool);thermal[8:20,8:30]=True;before=thermal.copy();target=np.array([10.,12.]);target_before=target.copy()
  occ[5:35,24]=100;split=np.zeros_like(raw);split[5:35,5:24]=3;split[5:35,25:40]=8
  _,ok=t.associate(split,occ,{3:'rose2',8:'rose2'},21.);self.assertFalse(ok)
  separated,ok=t.associate(split,occ,{3:'rose2',8:'rose2'},31.);self.assertTrue(ok);self.assertEqual(separated[10,10],identity);self.assertNotEqual(separated[10,35],identity)
  self.assertEqual(int(thermal[separated>0].sum()),int(before[occ==0].sum()));np.testing.assert_array_equal(target,target_before)
  occ[5:35,24]=0;merged=np.where(occ==0,45,0)
  t.associate(merged,occ,{45:'rose2'},41.);joined,ok=t.associate(merged,occ,{45:'rose2'},51.);self.assertTrue(ok);self.assertTrue(t.alias);self.assertTrue(any(e['event']=='merge' for e in t.lineage))
  old=int(joined[10,10]);hidden=np.full_like(occ,-1);t.bootstrap(np.zeros_like(raw),hidden,{},52.);restored=t.bootstrap(merged,occ,{},53.)
  self.assertEqual(restored[10,10],old);self.assertGreater(t.stats['reacquired'],0);self.assertFalse(np.any(restored[occ!=0]));np.testing.assert_array_equal(thermal,before)
 def test_unsupported_open_space_split_remains_pending_not_arbitrary_rooms(self):
  t=StableRegions({});occ=np.zeros((35,35),np.int8);a=np.ones_like(occ);t.associate(a,occ,{1:'rose2'},1.);old=t.labels.copy();a[:,18:]=12
  for stamp in (11.,21.,31.):
   result,committed=t.associate(a,occ,{1:'rose2',12:'rose2'},stamp);self.assertFalse(committed);np.testing.assert_array_equal(result,old)
  self.assertIsNotNone(t.pending)
 def test_repeated_initial_proposal_can_replace_provisional_components(self):
  t=StableRegions({});occ=np.zeros((30,30),np.int8);t.bootstrap(np.zeros_like(occ),occ,{},1.)
  raw=np.ones_like(occ);raw[:,15:]=2
  _,ok=t.associate(raw,occ,{1:'rose2',2:'rose2'},11.);self.assertFalse(ok)
  result,ok=t.associate(raw,occ,{1:'rose2',2:'rose2'},21.);self.assertTrue(ok)
  self.assertEqual(len(np.unique(result)),2);self.assertTrue(all(r['kind']=='rose2' for r in t.records.values() if not r['missing']))
 def test_unrelated_wall_change_cannot_confirm_open_space_split(self):
  t=StableRegions({});occ=np.full((60,60),-1,np.int8);occ[5:30,5:30]=0;raw=np.where(occ==0,1,0);t.associate(raw,occ,{1:'rose2'},1.)
  occ[50:55,50]=100;occ[50:55,51]=0;split=raw.copy();split[5:30,18:30]=2
  for stamp in (11.,21.,31.):
   result,ok=t.associate(split,occ,{1:'rose2',2:'rose2'},stamp);self.assertFalse(ok)
   self.assertEqual(result[10,10],result[10,25])
 def test_mixed_split_merge_assigns_each_retired_alias_once(self):
  t=StableRegions({});occ=np.zeros((30,36),np.int8);raw=np.ones_like(occ);raw[:,12:24]=2;raw[:,24:]=3
  t.associate(raw,occ,{1:'provisional',2:'provisional',3:'provisional'},1.)
  crossed=np.full_like(raw,10);crossed[15:]=20
  t.associate(crossed,occ,{10:'rose2',20:'rose2'},11.);_,ok=t.associate(crossed,occ,{10:'rose2',20:'rose2'},21.);self.assertTrue(ok)
  sources=[source for event in t.lineage if event['event']=='merge' for source in event['sources']]
  self.assertTrue(sources);self.assertEqual(len(sources),len(set(sources)))
 def test_portal_identity_retains_history_and_logical_is_not_physical(self):
  t=StableRegions({});p=dict(rooms=[1,2],cell=[20,20],width_m=1.2,traversable=True,kind='measured_geometric_neck')
  a=t.portals_update([p],1.,.2,1)[0];pid=a['portal_id'];a['passed_count']=3;a['observed']=True
  b=t.portals_update([dict(p,rooms=[7,2],cell=[21,20])],2.,.2,2)[0]
  self.assertEqual(b['portal_id'],pid);self.assertEqual(b['passed_count'],3);self.assertTrue(b['observed'])
  logical=t.portals_update([dict(p,kind='logical_distance_boundary',width_m=None)],3.,.2,3)[0]
  self.assertTrue(logical['portal_id'].startswith('L'));self.assertFalse(logical['wall_supported'])

class SchedulingTests(unittest.TestCase):
 def grid(self):
  g=Grid(.2,40);g.log[2:38,2:38]=-3.;g.log[0,:]=3.;g.last_scan=1.;g.frames=1;return g
 def response(self,b,g,**extra):
  r=dict(session=b.session,version=b.version,map_version=b.sent_frame,map_hash=b.sent_hash,labels=np.where(g.occupancy()==0,1,0),success=True,error='',resolution=g.res,origin=[g.origin,g.origin],frame_id='odom',stamp=b.sent_sim,seconds=.1,raw_rooms=1);r.update(extra);np.savez_compressed(b.results/'response.npz',**r)
 def test_simulation_intervals_unchanged_skip_and_one_inflight(self):
  with tempfile.TemporaryDirectory() as d:
   g=self.grid();b=ROSE2Bridge(dict(rose2_bridge_directory=d));b.update(g,g.occupancy());self.assertEqual(b.stats['requests'],1)
   g.last_scan=6.;g.frames=2;g.log[38,2:30]=-3.;b.update(g,g.occupancy());self.assertEqual(b.stats['requests'],1) # still in flight
   self.response(b,g);b.update(g,g.occupancy());self.assertEqual(b.stats['requests'],1)
   g.last_scan=11.;b.update(g,g.occupancy());self.assertEqual(b.stats['requests'],2)
   self.response(b,g);b.update(g,g.occupancy());g.last_scan=21.;b.update(g,g.occupancy());self.assertEqual(b.stats['requests'],2);self.assertGreater(b.stats['skipped_unchanged'],0)
   # Pausing simulation while wall time advances cannot start new requests.
   for _ in range(5):b.update(g,g.occupancy())
   self.assertEqual(b.stats['requests'],2)
 def test_stale_result_and_wall_timeout_do_not_overwrite_or_overlap(self):
  with tempfile.TemporaryDirectory() as d:
   g=self.grid();b=ROSE2Bridge(dict(rose2_bridge_directory=d));b.update(g,g.occupancy());self.response(b,g);b.update(g,g.occupancy());old=b.raw.copy()
   g.last_scan=11.;g.log[38,2:30]=-3.;b.update(g,g.occupancy());self.response(b,g,map_version=9999);b.update(g,g.occupancy());np.testing.assert_array_equal(b.raw,old);self.assertEqual(b.stats['stale'],1)
   g.last_scan=21.;g.log[39,2:30]=-3.;b.update(g,g.occupancy());requests=b.stats['requests']
   with patch('rose2_backend.time.monotonic',return_value=b.sent_at+40):b.update(g,g.occupancy())
   self.assertTrue(b.pending);self.assertTrue(b.expired);self.assertEqual(b.stats['requests'],requests);np.testing.assert_array_equal(b.raw,old)
if __name__=='__main__':unittest.main()

class MemoryContinuityTests(unittest.TestCase):
 def test_completion_observations_actions_and_targets_survive_absence_then_reopen_on_new_space(self):
  from region_exploration import RegionExploration
  from test_target_aware import config
  class Proposals:
   def __init__(self):self.changed=False
   def update(self,g,occ):
    changed=self.changed;self.changed=False
    return np.where(occ==0,37,0).astype(np.int32),{37:'rose2_observed_component'},changed
   def notify_portal(self):pass
  with tempfile.TemporaryDirectory() as directory:
   cfg=config();cfg.update(region_segmentation_backend='rose2',rose2_bridge_directory=directory,stable_region_tracking_enabled=True,event_vlm_enabled=False)
   now=[10.];g=Grid(.2,60);g.log[10:40,10:40]=-3.;g.log[0,:]=3.;g.covered[10:40,10:40]=True;g.last_seen[g.covered]=10.;g.last_scan=10.;g.frames=1
   m=RegionExploration(cfg,lambda:now[0]);m.topology.segmenter=Proposals();reachable=g.safe(.38);m.update(g,reachable,[]);key=m.topology.at((20,20));m.memory[key].update(status='COMPLETED',completion_reason='measured_test_history');m.streak[key]=3
   m.targets={'TH1':dict(target_id='TH1',position=[*g.world((20,20)),1.],needs_inspection=False)};target=copy.deepcopy(m.targets);m.action_cells[20,20,3]=2;m.region_archive[key]=copy.deepcopy(m.memory[key])
   saved=g.log.copy();covered=g.covered.copy();g.log[10:40,10:40]=0.;now[0]=11.;g.last_scan=11.;m.update(g,g.safe(.38),[])
   self.assertIn(key,m.region_archive);self.assertEqual(m.region_archive[key]['status'],'COMPLETED')
   g.log[:]=saved;now[0]=12.;g.last_scan=12.;m.update(g,g.safe(.38),[])
   self.assertEqual(m.topology.at((20,20)),key);self.assertEqual(m.memory[key]['status'],'COMPLETED');self.assertEqual(m.memory[key]['valid_observations'],2);self.assertEqual(m.targets,target);np.testing.assert_array_equal(g.covered,covered)
   g.log[10:40,40:50]=-3.;now[0]=13.;g.last_scan=13.;m.update(g,g.safe(.38),[])
   self.assertNotEqual(m.memory[key]['status'],'COMPLETED');self.assertEqual(m.memory[key]['reopened_reason'],'new_unobserved_geometry');self.assertEqual(m.targets,target);np.testing.assert_array_equal(g.covered,covered)
