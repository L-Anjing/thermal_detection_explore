"""Controlled measured-grid fork; protocol/coordinate tests, not real VLM claims."""
import sys,copy,json,time,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from region_exploration import RegionExploration
from event_vlm import EventScheduler,MockEventVLM,HTTPEventVLM,validate_event
from vlm_context import build_context,verified_portals
from test_target_aware import config
from types import SimpleNamespace as S

def fork():
 cfg=config();cfg.update(region_by_region_enabled=True,event_vlm_enabled=True,event_vlm_backend='mock',vlm_multimodal_enabled=True,vlm_region_shadow_mode=True,event_vlm_cooldown_s=0.,event_vlm_event_cooldown_s=0.,max_requests_per_run=-1,region_logical_radius_m=0.)
 g=Grid(.2,90,floor=0.);g.log[:]=3.;labels=np.zeros_like(g.log,np.int32)
 for key,ys,xs in ((1,slice(32,58),slice(32,58)),(2,slice(61,88),slice(32,58)),(3,slice(32,58),slice(61,88)),(4,slice(2,29),slice(32,58)),(5,slice(32,58),slice(2,29))):g.log[ys,xs]=-3.;labels[ys,xs]=key
 for ys,xs,key in ((slice(58,61),slice(41,49),2),(slice(41,49),slice(58,61),3),(slice(29,32),slice(41,49),4),(slice(41,49),slice(29,32),5)):g.log[ys,xs]=-3.;labels[ys,xs]=key
 g.frames=1;g.last_scan=10.;g.covered[35:50,35:50]=True;g.last_seen[g.covered]=10.
 m=RegionExploration(cfg,lambda:10.);m.grid=g;m.topology.labels=labels;m.topology.previous_occ=g.occupancy().copy();m.physical_region=1;m.last_presence=(44,44);m.start_cell=(44,44)
 m.frame=dict(image=np.zeros((240,320),np.uint8),stamp=10.,pose=[*g.world((44,44)),0.,.2],cells=set(),signature='measured_test_frame')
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

class ContextTests(unittest.TestCase):
 def test_three_modalities_common_roi_graph_and_legal_portals(self):
  g,m=fork();before=g.log.copy();covered=g.covered.copy();choices=verified_portals(m)
  self.assertEqual({c['portal_id'] for c in choices},{'P001','P002'})
  ctx=build_context(m,'MULTI_PORTAL_DECISION',choices)
  self.assertEqual(len(ctx['images']),3);self.assertEqual(ctx['images'][1][1].shape,ctx['images'][2][1].shape)
  graph=ctx['region_graph'];self.assertEqual(len(graph['neighbor_portals']),4);self.assertEqual(graph['candidate_portal_ids'],[c['portal_id'] for c in choices]);self.assertEqual(graph['roi']['north'],'image_up_world_positive_y')
  np.testing.assert_array_equal(g.log,before);np.testing.assert_array_equal(g.covered,covered)
  bad=dict(event='MULTI_PORTAL_DECISION',preferred_portal_id='P404',ranked_portal_ids=['P001','P404'],reason='invented',need_additional_observation=False)
  with self.assertRaises(ValueError):validate_event(json.dumps(bad),dict(event='MULTI_PORTAL_DECISION',candidate_portal_ids=['P001','P002']))
 def test_missing_stale_and_misaligned_images_never_fabricate_context(self):
  g,m=fork();m.thermal_observation=None
  with self.assertRaises(ValueError):build_context(m,'TARGET_AMBIGUITY')
  _,m=fork();m.frame['stamp']=2.
  with self.assertRaises(ValueError):build_context(m,'TARGET_AMBIGUITY')
  _,m=fork();m.thermal_observation['origin']=[0.,0.]
  with self.assertRaises(ValueError):build_context(m,'TARGET_AMBIGUITY')
 def test_shadow_portal_decision_does_not_write_priors_maps_or_target_tracks(self):
  g,m=fork();before=g.log.copy();tracks=copy.deepcopy(m.targets);m.service_events(m.groups)
  self.assertIsNotNone(m.scheduler.pending);request=m.scheduler.pending['request'];self.assertEqual(request['event'],'MULTI_PORTAL_DECISION');self.assertEqual(len(request['images']),3)
  deadline=time.monotonic()+2
  while m.scheduler.pending and time.monotonic()<deadline:m.poll_results(m.groups);time.sleep(.001)
  self.assertEqual(m.scheduler.stats['shadow_accepted'],1);self.assertFalse(m.priors);self.assertFalse(m.target_priors);self.assertFalse(m.shadow_decisions[-1]['applied']);np.testing.assert_array_equal(g.log,before);self.assertEqual(m.targets,tracks)
 def test_clearly_better_portal_skips_multi_portal_query(self):
  _,m=fork();m.groups[3][0].utility=.1;m.service_events(m.groups)
  self.assertFalse(m.scheduler.pending)
 def test_related_topology_change_rejects_reply(self):
  _,m=fork();m.service_events(m.groups);m.topology.portals[0]['traversable']=False
  deadline=time.monotonic()+2
  while m.scheduler.pending and time.monotonic()<deadline:m.poll_results(m.groups);time.sleep(.001)
  self.assertEqual(m.scheduler.stats['stale'],1);self.assertFalse(m.shadow_decisions)
 def test_actual_http_transport_has_three_separate_images_and_structured_graph(self):
  import os,base64,cv2
  from unittest.mock import patch
  _,m=fork();m.service_events(m.groups);request=m.scheduler.pending['request']
  response=json.dumps(dict(status='completed',output=[dict(type='message',content=[dict(type='output_text',text=MockEventVLM()(request))])],usage=dict(total_tokens=7))).encode()
  cfg=dict(base_url='https://example.invalid/v1',api_style='responses',model='qwen3.8-omni-flash',max_requests_per_run=-1,max_output_tokens=384)
  with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
   opener.return_value.open.return_value.__enter__.return_value.read.return_value=response
   backend=HTTPEventVLM(cfg);result=backend(request);self.assertEqual(json.loads(result)['event'],'MULTI_PORTAL_DECISION')
   wire=json.loads(opener.return_value.open.call_args[0][0].data)
   parts=wire['input'][1]['content'];images=[p['image_url'] for p in parts if p['type']=='input_image']
   self.assertEqual(len(images),3)
   text=json.loads(parts[0]['text']);self.assertEqual(text['region_graph']['candidate_portal_ids'],request['candidate_portal_ids'])
   for uri in images:self.assertIsNotNone(cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(',',1)[1]),np.uint8),cv2.IMREAD_UNCHANGED))
   self.assertEqual(len(backend.context_audit[-1]['images']),3)

 def test_stalled_and_new_region_use_action_whitelist(self):
  for event in ('REGION_STALLED','NEW_REGION_UNCERTAIN'):
   request=dict(event=event,candidate_action_ids=['CONTINUE_CURRENT_REGION','DEFER_CURRENT_REGION'])
   good=dict(event=event,action_id='CONTINUE_CURRENT_REGION',reason='safe view',need_additional_observation=False)
   validate_event(json.dumps(good),request)
   with self.assertRaises(ValueError):validate_event(json.dumps(dict(good,action_id='go to x=8,y=9')),request)
if __name__=='__main__':unittest.main()
