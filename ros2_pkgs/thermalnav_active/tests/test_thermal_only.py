"""Thermal-only coverage, dual-camera union and thermal VLM payload checks."""
import base64
import json
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from nbv_planner import predict_visibility
from runtime_evidence import measured_visibility
from thermal_observation import thermal_display,heading_view
from target_aware import inspection_gain
from vlm_client import VLMClient


class ThermalOnlyTests(unittest.TestCase):
    def test_native_uniform_wall_is_valid_and_rgb_input_is_rejected(self):
        raw=np.full((20,30),29315,np.uint16)
        image=thermal_display(raw,'mono16',dict(kelvin_per_count=.01))
        self.assertEqual(image.shape,raw.shape)
        self.assertGreater(int(image[0,0]),0)
        with self.assertRaises(ValueError):thermal_display(raw,'rgb8',dict(kelvin_per_count=.01))
        with self.assertRaises(ValueError):thermal_display(np.zeros_like(raw),'mono16',dict(kelvin_per_count=.01))

    def test_both_thermal_eyes_union_without_double_count_with_real_tilt(self):
        g=Grid(.2,80,floor=0.,ground_method='legacy_height_threshold');g.log[3:-3,3:-3]=-3.
        K=np.array([[200.,0.,160.],[0.,200.,90.],[0.,0.,1.]])
        optical=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        body=Rotation.from_euler('xyz',[.1,-.12,.7]).as_matrix();pose=(0.,0.,.7,.7)
        eyes=[];actual=[]
        for offset in (np.array([.3,.35,.2]),np.array([.3,-.35,.2])):
            R=body@optical;origin=np.array([0.,0.,.7])+body@offset
            eyes.append(heading_view(R,offset,optical,K,320,180))
            actual.append(measured_visibility(g,origin,R,K,320,180))
        known,_=predict_visibility(g,pose,eyes)
        self.assertEqual(known,actual[0]|actual[1])
        self.assertTrue(actual[0]-actual[1]);self.assertTrue(actual[1]-actual[0])
        total=0.
        for i,cells in enumerate(actual):total+=g.observe(cells,i,1.,np.array([0.,0.,.7]))
        self.assertAlmostEqual(total,len(known)*g.res*g.res)
        self.assertEqual(int(g.covered.sum()),len(known))
        self.assertGreater(np.count_nonzero(g.camera_mask&1),0)
        self.assertGreater(np.count_nonzero(g.camera_mask&2),0)

    def test_inspection_needs_right_eye_fov_not_only_left(self):
        g=Grid(.2,80,floor=0.,ground_method='legacy_height_threshold');g.log[3:-3,3:-3]=-3.
        optical=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        eye=dict(offset=[.3,0.,.2],rotation=optical.tolist(),K=[[200.,0.,160.],[0.,200.,90.],[0.,0.,1.]],width=320,height=180,baseline_m=.12)
        import copy
        eye['right']=copy.deepcopy(eye);eye['right']['offset'][1]=-.12
        target=dict(target_id='T1',position=[3.,0.,.9],covariance=(np.eye(3)*.1).tolist(),confidence=.8,
            last_position_stamp=10.,needs_inspection=True,inspection_count=0,views=[])
        self.assertGreater(inspection_gain(g,(0.,0.,0.,.7),eye,[target],10.,{})[0],0.)
        eye['right']['rotation']=(Rotation.from_euler('z',np.pi).as_matrix()@optical).tolist()
        self.assertEqual(inspection_gain(g,(0.,0.,0.,.7),eye,[target],10.,{})[0],0.)
        del eye['right']
        self.assertEqual(inspection_gain(g,(0.,0.,0.,.7),eye,[target],10.,{})[0],0.)

    def test_optional_vlm_receives_thermal_image_with_thermal_prompt(self):
        client=VLMClient(dict(base_url='https://example.invalid/v1',model='test'))
        captured={}
        def request(messages,*args):captured['messages']=messages;return {'status':'stub'}
        client._request=request
        thermal=np.repeat(np.arange(60,dtype=np.uint8).reshape(6,10,1),3,axis=2)
        context=dict(session_id='s',task_id='t',task='inspect',map_version='m')
        decision=dict(regions=[],images=[],history=[],target_summary='uncertain')
        client.select(thermal,np.zeros((6,10,3),np.uint8),decision,context,10.,force_offline=True)
        messages=captured['messages'];self.assertIn('thermal',messages[0]['content'].lower())
        self.assertIn('relative temperature',messages[0]['content'])
        images=[c for c in messages[1]['content'] if c['type']=='image_url']
        payload=base64.b64decode(images[1]['image_url']['url'].split(',')[1])
        decoded=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded[:,:,0],decoded[:,:,1]);np.testing.assert_array_equal(decoded[:,:,1],decoded[:,:,2])

if __name__=='__main__':unittest.main()
