import copy
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as S
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from semantic_core import candidate_context
from spatial_visual import SpatialVisualMemory,project,depth_buffer,depth_check,validate_selection
from vlm_client import VLMClient


class SpatialVisualTests(unittest.TestCase):
    def setUp(self):
        self.grid=Grid(.2,50,ground_method='legacy_height_threshold');self.grid.log[:]=-3.
        self.view=S(cell=self.grid.cell((2.,0.)),yaw=0.,path=[self.grid.cell((x,0.)) for x in (0.,1.,2.)],utility=.7,components=dict(score=.7,region_id=[0,0],expected_gain_m2=2.))
        self.context=candidate_context(self.grid,[self.view],'test',10.,'search',pose=(0.,0.,0.,.4))
        self.region=self.context['regions'][0];self.region['world']=[2.,0.,0.];self.region['path']=[[0.,0.,.12],[1.5,0.,.12],[2.,0.,.12]]
        self.camera=dict(stamp=10.,origin=[0.,0.,.4],rotation=[[0,0,1],[-1,0,0],[0,-1,0]],K=[[80,0,100],[0,80,80],[0,0,1]],width=200,height=160,body_pose=[0,0,0,.4])
        self.rgb=np.zeros((160,200,3),np.uint8);self.rgb[20:140,75:125]=180

    def ingest(self,memory,points=None,context=None,camera=None):
        return memory.ingest(self.rgb,context or self.context,camera or self.camera,self.grid.occupancy(),points,10.)

    def test_direct_needs_real_depth_at_candidate_surface(self):
        mem=SpatialVisualMemory();packet=self.ingest(mem,np.array([[2.,0.,.05]]))
        self.assertEqual(packet['associations'][0]['evidence_type'],'direct')
        decision=mem.decision(self.context,self.camera,self.grid.occupancy())
        self.assertEqual(decision['regions'][0]['evidence_type'],'direct');self.assertEqual(len(decision['images']),1)
        np.testing.assert_allclose(packet['associations'][0]['pixel'],[100.,95.2])

    def test_context_uses_bent_real_path_not_invented_goal_ray(self):
        self.region['world']=[.5,3.,0.];self.region['path']=[[0,0,.12],[1.5,0,.12],[1.5,3,.12],[.5,3,.12]]
        self.assertIsNone(project(self.region['world'],self.camera))
        packet=self.ingest(SpatialVisualMemory(),np.array([[1.5,0.,.02]]))
        self.assertEqual(packet['associations'][0]['evidence_type'],'contextual')
        self.assertEqual(packet['associations'][0]['world'][:2],[1.5,0.])
        self.assertIn('NOT observed',packet['associations'][0]['basis'])

    def test_no_structure_no_support_means_unavailable(self):
        self.rgb[:]=40;mem=SpatialVisualMemory();self.ingest(mem)
        self.assertEqual(mem.decision(self.context,self.camera,self.grid.occupancy())['regions'][0]['evidence_type'],'unavailable')

    def test_occupied_and_unknown_stop_association(self):
        for val in (3.,0.):
            x,y=self.grid.cell((1.,0.));self.grid.log[y,x]=val
            self.assertFalse(self.ingest(SpatialVisualMemory(),np.array([[2.,0.,.05]]))['associations'])

    def test_depth_occlusion_and_missing_depth_are_distinct(self):
        pixel=project([2.,0.,.05],self.camera)
        near=depth_buffer(np.array([[1.,0.,.225]]),self.camera)
        self.assertFalse(depth_check(near,pixel));self.assertFalse(depth_check(near,pixel,True))
        empty=depth_buffer(None,self.camera);self.assertFalse(depth_check(empty,pixel,True))

    def test_bad_timestamp_scan_or_body_pose_rejected(self):
        for patch_camera in (dict(stamp=14.),dict(body_pose=[1,0,0,.4]),dict(body_pose=[0,0,1.,.4])):
            camera=dict(self.camera,**patch_camera);mem=SpatialVisualMemory();packet=self.ingest(mem,camera=camera)
            self.assertFalse(packet['valid']);self.assertFalse(mem.frames)
        mem=SpatialVisualMemory();p=mem.ingest(self.rgb,self.context,self.camera,self.grid.occupancy(),scan_stamp=9.7)
        self.assertFalse(p['valid'])

    def test_history_retrieval_map_expiry_candidate_and_session_guards(self):
        mem=SpatialVisualMemory(max_age=30.);self.ingest(mem,np.array([[2.,0.,.05]]))
        self.assertTrue(mem.retrieve(self.region,11.,self.grid.occupancy(),self.context['grid']))
        self.assertFalse(mem.retrieve(self.region,41.,self.grid.occupancy(),self.context['grid']))
        changed=dict(self.region,geometry_signature='changed');self.assertTrue(mem.retrieve(changed,11.,self.grid.occupancy(),self.context['grid'])[0]['geometry_revalidated'])
        occupied=self.grid.occupancy().copy();x,y=self.grid.cell((1.,0.));occupied[y,x]=100
        self.assertFalse(mem.retrieve(changed,11.,occupied,self.context['grid']))
        other=dict(self.region,world=[-3.,-3.,0.],path=[]);self.assertFalse(mem.retrieve(other,11.,self.grid.occupancy(),self.context['grid']))
        context=dict(self.context,session_id='new',regions=[]);self.ingest(mem,context=context);self.assertFalse(mem.regions)

    def test_bounded_frames_and_per_region_history(self):
        mem=SpatialVisualMemory(frames_per_region=2,max_frames=3)
        for i in range(10):
            camera=dict(self.camera,stamp=10.+i);context=dict(self.context,stamp=10.+i)
            mem.ingest(self.rgb,context,camera,self.grid.occupancy(),np.array([[2.,0.,.05]]),10.+i)
        self.assertEqual(len(mem.frames),3);self.assertEqual(len(mem.regions[self.region['id']]),2)

    def test_changed_goal_downgrades_direct_and_clock_reset_clears_memory(self):
        mem=SpatialVisualMemory();self.ingest(mem,np.array([[2.,0.,.05]]))
        changed=dict(self.region,world=[2.7,0.,0.])
        entries=mem.retrieve(changed,11.,self.grid.occupancy(),self.context['grid'])
        self.assertEqual(entries[0]['evidence_type'],'contextual')
        camera=dict(self.camera,stamp=1.);context=dict(self.context,stamp=1.,regions=[])
        mem.ingest(self.rgb,context,camera,self.grid.occupancy(),scan_stamp=1.)
        self.assertFalse(mem.regions);self.assertEqual(len(mem.frames),1)

    def test_selection_requires_matching_id_frame_and_evidence(self):
        mem=SpatialVisualMemory();p=self.ingest(mem,np.array([[2.,0.,.05]]));regions=mem.decision(self.context,self.camera,self.grid.occupancy())['regions']
        selection=dict(selected_region_id=self.region['id'],reason='visible evidence',evidence_type='direct',confidence='medium',evidence_refs=[p['frame_id']])
        self.assertEqual(validate_selection(json.dumps(selection),regions),selection)
        for change in (dict(selected_region_id='invented'),dict(evidence_refs=['other_frame']),dict(evidence_type='contextual'),dict(confidence=.9),dict(x=1.)):
            with self.subTest(change=change),self.assertRaises(ValueError):validate_selection(json.dumps(dict(selection,**change)),regions)
        self.assertEqual(validate_selection(json.dumps(dict(selected_region_id=None,reason='no evidence',evidence_type='unavailable',confidence='low',evidence_refs=[])),regions)['selected_region_id'],None)



    def test_selector_mock_protocol_flash_cache_and_budget(self):
        mem=SpatialVisualMemory();p=self.ingest(mem,np.array([[2.,0.,.05]]));decision=mem.decision(self.context,self.camera,self.grid.occupancy())
        row=dict(selected_region_id=self.region['id'],reason='visible',evidence_type='direct',confidence='medium',evidence_refs=[p['frame_id']])
        payload=json.dumps(dict(choices=[dict(message=dict(content=json.dumps(row)))],usage=dict(total_tokens=20))).encode()
        response=S(read=lambda _:payload,__enter__=lambda s:s,__exit__=lambda *a:None)
        class Response:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,_):return payload
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
            opener.return_value.open.return_value=Response();client=VLMClient(dict(base_url='https://example.invalid/v1',max_requests_per_run=1))
            answer=client.select(self.rgb,self.rgb,decision,self.context,10.,force_offline=True)
            self.assertEqual(answer['status'],'ok');self.assertEqual(answer['model'],'qwen3-vl-flash')
            self.assertEqual(client.select(self.rgb,self.rgb,decision,self.context,10.,force_offline=True),answer)
            self.assertEqual(client.calls,1);self.assertEqual(opener.return_value.open.call_count,1)

    def test_responses_image_protocol_and_reasoning_exclusion(self):
        mem=SpatialVisualMemory();p=self.ingest(mem,np.array([[2.,0.,.05]]));decision=mem.decision(self.context,self.camera,self.grid.occupancy())
        row=dict(selected_region_id=self.region['id'],reason='visible',evidence_type='direct',confidence='medium',evidence_refs=[p['frame_id']])
        packet=dict(status='completed',output=[dict(type='reasoning',summary=[dict(text='must not enter the answer')]),dict(type='message',content=[dict(type='output_text',text=json.dumps(row))])],usage=dict(input_tokens=10,output_tokens=5,total_tokens=15))
        sent=[]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,_):return json.dumps(packet).encode()
        def respond(request,**kwargs):sent.append(request);return Response()
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
            opener.return_value.open.side_effect=respond
            client=VLMClient(dict(base_url='https://example.invalid/v1',model='qwen3.8-flash',api_style='responses'))
            result=client.select(self.rgb,self.rgb,decision,self.context,10.,force_offline=True)
            self.assertEqual(result['status'],'ok');self.assertEqual(result['result'],row);self.assertEqual(result['usage']['total_tokens'],15)
            body=json.loads(sent[0].data);self.assertTrue(sent[0].full_url.endswith('/responses'));self.assertFalse(body['enable_thinking'])
            self.assertEqual(body['text']['format'],{'type':'json_object'})
            self.assertNotIn('messages',body);self.assertIn('max_output_tokens',body)
            self.assertTrue(any(e['type']=='input_image' for message in body['input'] for e in message['content']))
            packet['status']='incomplete';self.context['map_version']='new'
            # Changed context must really change the serialized request.
            result=client.select(self.rgb,self.rgb,decision,self.context,11.,force_offline=True)
            self.assertEqual(result['status'],'error')

    def test_malformed_response_is_rejected_cached_and_diagnostic_redacted(self):
        mem=SpatialVisualMemory();self.ingest(mem,np.array([[2.,0.,.05]]));decision=mem.decision(self.context,self.camera,self.grid.occupancy())
        packet=dict(status='completed',output=[dict(type='message',content=[dict(type='output_text',text='```json\n{"secret":"test-only"}\n```')])],usage=dict(total_tokens=12))
        class Response:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,_):return json.dumps(packet).encode()
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
            opener.return_value.open.return_value=Response()
            client=VLMClient(dict(base_url='https://example.invalid/v1',model='qwen3.8-flash',api_style='responses'))
            result=client.select(self.rgb,self.rgb,decision,self.context,10.,force_offline=True)
            self.assertEqual(result['status'],'error');self.assertEqual(result['reason'],'JSONDecodeError')
            self.assertIn('[redacted]',result['invalid_output_preview']);self.assertNotIn('test-only',result['invalid_output_preview'])
            self.assertEqual(result['usage']['total_tokens'],12)
            self.assertEqual(client.select(self.rgb,self.rgb,decision,self.context,10.,force_offline=True),result)
            self.assertEqual(opener.return_value.open.call_count,1)


if __name__=='__main__':unittest.main()
