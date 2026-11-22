import copy
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from semantic_core import SemanticSession,candidate_context,validate_response,digest
from semantic_images import annotate
from vlm_client import VLMClient,image_uri
from active_core import Grid


def result(regions,value=.9):
    return dict(scene_summary='visible corridor',candidates=[dict(id=r['id'],value=value,confidence=.8 if r.get('visible_in_rgb') else .3,uncertain=not r.get('visible_in_rgb',False),evidence='doorway' if r.get('visible_in_rgb') else 'not visible',reason='inspect visible opening' if r.get('visible_in_rgb') else 'cannot judge') for r in regions])


class SemanticTests(unittest.TestCase):
    def test_tiny_target_roi_is_valid_transport_size_without_new_pixels(self):
        import base64,cv2
        roi=np.tile(np.arange(6,dtype=np.uint8),(28,1))*40
        uri=image_uri(roi,640)
        decoded=cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(',',1)[1]),np.uint8),cv2.IMREAD_GRAYSCALE)
        self.assertGreaterEqual(min(decoded.shape),32)
        self.assertLessEqual(max(decoded.shape),640)
        self.assertAlmostEqual(decoded.shape[0]/decoded.shape[1],28/6,delta=.05)

    def setUp(self):
        self.grid=Grid(size=40,resolution=.2);self.grid.log[:]=-3.
        self.cfg=dict(mode='geometry_only',task='search',semantic_weight=.15,geometry_refresh_decisions=3)
        self.view=SimpleNamespace(cell=(22,20),yaw=0.,path=[(20,20),(22,20)],utility=.7,components=dict(region_id=[0,0],score=.7))
        self.ctx=candidate_context(self.grid,[self.view],'test',10.,'search')
        self.refs=copy.deepcopy(self.ctx['regions']);self.refs[0]['visible_in_rgb']=True

    def packet(self):
        return dict(status='ok',session_id='test',task_id=digest('search'),image_stamp=10.,regions=self.refs,result=result(self.refs))

    def test_schema_accepts_actual_ids(self):
        self.assertEqual(validate_response(json.dumps(result(self.refs)),self.refs)['candidates'][0]['id'],'R_0_0')

    def test_schema_rejects_unknown_duplicate_coordinate_and_nonfinite(self):
        for change in ('id','coordinate','nan','bool','duplicate'):
            data=result(self.refs);row=data['candidates'][0]
            if change=='id':row['id']='invented'
            elif change=='coordinate':row['x']=3
            elif change=='nan':row['value']=float('nan')
            elif change=='bool':row['value']=True
            else:data['candidates'].append(dict(row))
            with self.subTest(change=change),self.assertRaises(ValueError):validate_response(json.dumps(data),self.refs)
        with self.assertRaises(ValueError):validate_response('{"scene_summary":"a","scene_summary":"b","candidates":[]}',[])

    def test_unseen_must_be_uncertain(self):
        refs=copy.deepcopy(self.refs);refs[0]['visible_in_rgb']=False
        with self.assertRaises(ValueError):validate_response(json.dumps(result(self.refs)),refs)





    def test_annotation_real_projection_and_occlusion(self):
        # Optical Z points along world X; optical X along -world Y.
        R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        ctx=copy.deepcopy(self.ctx);ctx['regions'][0]['anchors']=[dict(x=2.,y=0.,z=0.)]
        image,bev,refs=annotate(np.zeros((100,100,3),np.uint8),ctx,np.array([[50,0,50],[0,50,50],[0,0,1.]]),np.zeros(3),R)
        self.assertTrue(refs[0]['visible_in_rgb']);self.assertTrue(image.any())
        self.grid.log[20,25]=3.;ctx=candidate_context(self.grid,[self.view],'test',10.,'search');ctx['regions'][0]['anchors']=[dict(x=2.,y=0.,z=0.)]
        _,_,refs=annotate(image,ctx,np.array([[50,0,50],[0,50,50],[0,0,1.]]),np.zeros(3),R)
        self.assertFalse(refs[0]['visible_in_rgb'])

    def test_mock_protocol_cache_budget_and_invalid_output(self):
        calls=[];refs=self.refs
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));calls.append(body)
                content=json.dumps(result(refs)) if len(calls)==1 else '{}'
                raw=json.dumps(dict(choices=[dict(message=dict(content=content))],usage=dict(total_tokens=17))).encode()
                self.send_response(200);self.end_headers();self.wfile.write(raw)
        server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        cfg=dict(base_url='http://127.0.0.1:'+str(server.server_port),model='protocol-mock',max_requests_per_run=2,max_output_tokens=768)
        try:
            with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True):
                client=VLMClient(cfg);image=np.zeros((16,16,3),np.uint8)
                first=client.infer(image,image,refs,self.ctx,10.,force_offline=True)
                self.assertEqual(first['status'],'ok');self.assertEqual(client.infer(image,image,refs,self.ctx,10.,force_offline=True),first)
                image[:]=20;self.assertEqual(client.infer(image,image,refs,self.ctx,11.,force_offline=True)['status'],'error')
                image[:]=40
                with self.assertRaisesRegex(RuntimeError,'budget'):client.infer(image,image,refs,self.ctx,12.,force_offline=True)
                self.assertEqual(len(calls),2);self.assertFalse(calls[0]['enable_thinking']);self.assertEqual(calls[0]['max_tokens'],768)
                self.assertNotIn('anchors',calls[0]['messages'][1]['content'][0]['text']);self.assertEqual(client.stats['cache_hits'],1)
        finally:server.shutdown();server.server_close();thread.join()

    def test_timeout_falls_back_without_retry(self):
        cfg=dict(base_url='https://example.invalid/v1',model='mock',max_requests_per_run=2)
        image=np.zeros((16,16,3),np.uint8)
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'},clear=True),patch('vlm_client.urllib.request.build_opener') as opener:
            opener.return_value.open.side_effect=TimeoutError()
            client=VLMClient(cfg);packet=client.infer(image,image,self.refs,self.ctx,10.,force_offline=True)
            self.assertEqual(packet['status'],'error');self.assertEqual(packet['reason'],'TimeoutError')
            self.assertEqual(client.infer(image,image,self.refs,self.ctx,10.,force_offline=True),packet)
            self.assertEqual(opener.return_value.open.call_count,1)

    def test_stable_frame_binds_to_new_actual_planning_snapshot(self):
        from active_node import ActiveNode
        from nbv_planner import NBVPlanner
        import yaml
        cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/nbv.yaml').read_text())
        planner=NBVPlanner(cfg);planner.candidates=[self.view]
        contexts=[];frames=[]
        frame=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10,nanosec=0)))
        node=SimpleNamespace(planner=planner,grid=self.grid,semantic=SimpleNamespace(session='test',cfg=dict(task='search')),
            semantic_pending_frame=frame,semantic_context_pub=SimpleNamespace(get_subscription_count=lambda:1,publish=lambda m:contexts.append(json.loads(m.data))),
            semantic_frame_pub=SimpleNamespace(publish=frames.append))
        ActiveNode.publish_semantic_context(node,11.)
        self.assertEqual(len(frames),1);self.assertEqual(contexts[0]['keyframe_stamp'],10.)
        self.assertEqual(contexts[0]['stamp'],11.);self.assertIsNone(node.semantic_pending_frame)
        node.semantic_pending_frame=frame;ActiveNode.publish_semantic_context(node,14.)
        self.assertEqual(len(frames),1);self.assertNotIn('keyframe_stamp',contexts[-1])


if __name__=='__main__':unittest.main()
