"""Exercise the actual image callback with deterministic TF/image fixtures."""
import sys,unittest,math
from collections import deque
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_node import ActiveNode
from active_core import Grid
from builtin_interfaces.msg import Time as Stamp


class ObservationGateTests(unittest.TestCase):
    def process(self,phase,yaw=0.,x=0.,entry=10.,image=None,newer_unsynchronized=False,transit=False,healthy=True,tf_valid=True,scan_stamp=10.2,search=None):
        observed=[]
        def lookup(parent,child,t):
            is_body=parent=='odom' and child=='robot0/base'
            return S(transform=S(translation=S(x=x if is_body else 0.,y=0.,z=.4),rotation=S(x=0.,y=0.,z=math.sin(yaw/2) if is_body else 0.,w=math.cos(yaw/2) if is_body else 1.)))
        images=[S(width=2,height=2,encoding='mono16',header=S(frame_id=f'camera_{i}',stamp=Stamp(sec=10,nanosec=200000000))) for i in range(2)]
        infos={i:S(width=2,height=2,encoding='mono16',header=S(frame_id=f'camera_{i}'),k=[1.,0.,1.,0.,1.,1.,0.,0.,1.]) for i in range(2)}
        node=S(monocular=False,thermal_cfg=dict(kelvin_per_count=.01),thermal_projection={},infos=infos,bridge=S(imgmsg_to_cv2=lambda *_:np.array([[29115,29315],[29515,30715]],np.uint16) if image is None else image,cv2_to_imgmsg=lambda *_:S()),gray={i:S(get_subscription_count=lambda:1,publish=lambda _:None) for i in range(2)},images={0:deque(),1:deque()},coverage_enabled=True,transit_observations=transit,transit_pairs=0,transit_new_cells=0,healthy=healthy,coverage_process_wall=0.,last_pair=-1.,grid=S(last_scan=scan_stamp,visual_new=0,world=lambda _:(0.,0.),visible=lambda *_:{(1,1)},observe=lambda *args:observed.append(args)),tf=S(can_transform=lambda *_:tf_valid,lookup_transform=lookup),frame='odom',body='robot0/base',views={},current=S(cell=(1,1),yaw=0.),tracker=S(phase=phase),look_started_stamp=entry,goal_observation_stamp=-1.,visualization=S(on_pair=lambda *_,**kwargs:None))
        node.search_mock_requests=None
        node.drain_search_results=lambda:None
        node.publish_search_snapshot=lambda *_:None
        node.grid.size=20;node.grid.origin=-2.;node.grid.res=.2
        node.get_clock=lambda:S(now=lambda:S(nanoseconds=10200000000))
        node.search_belief=search
        node.update_search_belief=lambda transforms:ActiveNode.update_search_belief(node,transforms)
        node.record_age=lambda *_:None
        node.evidence_grid=Grid(.2,20)
        def observe(cells,camera,stamp,origin):
            observed.append((cells,camera,stamp,origin))
            node.evidence_grid.observe(cells,camera,stamp,origin)
            node.grid.visual_new=node.evidence_grid.visual_new
        node.grid.observe=observe
        if newer_unsynchronized:
            import copy
            for i in range(2):
                newer=copy.deepcopy(images[i]);newer.header.stamp=Stamp(sec=10,nanosec=600000000);node.images[i].append(newer)
        with patch('active_node.measured_visibility',return_value={(1,1)}):
            ActiveNode.on_image(node,0,images[0]);ActiveNode.on_image(node,1,images[1])
        return node,observed

    def test_shadow_observation_preserves_goal_and_sensor_gates(self):
        calls=[];search=S(observe=lambda *args:calls.append(args))
        n,cells=self.process('LOOK',search=search)
        self.assertEqual(len(calls),2);self.assertEqual(len(cells),2)
        self.assertEqual(n.last_pair,10.2);self.assertEqual(n.goal_observation_stamp,10.2)
        self.assertEqual(n.search_belief_error,'')
        for kwargs in ({'healthy':False},{'tf_valid':False},{'scan_stamp':9.},
                       {'image':np.zeros((2,2),np.uint16)}):
            calls.clear();n,cells=self.process('LOOK',search=search,**kwargs)
            self.assertFalse(calls);self.assertEqual(n.goal_observation_stamp,-1.)

    def test_shadow_error_does_not_change_original_goal_acceptance(self):
        def fail(*args):raise ValueError('unsupported map geometry')
        n,cells=self.process('LOOK',search=S(observe=fail))
        self.assertEqual(len(cells),2);self.assertEqual(n.last_pair,10.2)
        self.assertEqual(n.goal_observation_stamp,10.2)
        self.assertEqual(n.search_belief_error,'unsupported map geometry')

    def test_newest_unsynchronized_image_does_not_starve_queued_matched_pair(self):
        node,cells=self.process('LOOK',newer_unsynchronized=True)
        self.assertEqual(len(cells),2);self.assertEqual(node.last_pair,10.2)
        self.assertEqual(node.goal_observation_stamp,10.2)

    def test_only_actual_aligned_post_entry_look_frames_commit(self):
        for phase in ('ALIGN','FOLLOW','FINAL_ALIGN','BLOCKED'):
            n,cells=self.process(phase);self.assertFalse(cells);self.assertEqual(n.last_pair,10.2);self.assertEqual(n.goal_observation_stamp,-1.)
        for kwargs in ({'yaw':.2},{'x':.5},{'entry':10.3}):
            n,cells=self.process('LOOK',**kwargs);self.assertFalse(cells);self.assertEqual(n.goal_observation_stamp,-1.)
        n,cells=self.process('LOOK');self.assertEqual(len(cells),2);self.assertEqual(n.goal_observation_stamp,10.2)

    def test_transit_commits_real_frames_without_confirming_goal(self):
        for phase in ('ALIGN','FOLLOW','FINAL_ALIGN','BLOCKED'):
            n,cells=self.process(phase,transit=True)
            self.assertEqual(len(cells),2);self.assertEqual(n.transit_pairs,1)
            self.assertEqual(n.transit_new_cells,1)
            self.assertEqual(n.evidence_grid.camera_mask[1,1],3)
            self.assertFalse(np.any(n.evidence_grid.log))
            self.assertEqual(n.goal_observation_stamp,-1.)
        for kwargs in ({'yaw':.2},{'x':.5},{'entry':10.3}):
            n,cells=self.process('LOOK',transit=True,**kwargs)
            self.assertEqual(len(cells),2);self.assertEqual(n.goal_observation_stamp,-1.)
        n,cells=self.process('LOOK',transit=True)
        self.assertEqual(n.goal_observation_stamp,10.2);self.assertEqual(n.transit_pairs,0)
        n,cells=self.process('FOLLOW',transit=True,image=np.zeros((2,2),np.uint8))
        self.assertFalse(cells);self.assertEqual(n.transit_pairs,0)

    def test_transit_retains_sensor_and_health_gates(self):
        for kwargs in ({'healthy':False},{'tf_valid':False},{'scan_stamp':9.}):
            n,cells=self.process('FOLLOW',transit=True,**kwargs)
            self.assertFalse(cells);self.assertEqual(n.transit_new_cells,0)
            self.assertEqual(n.goal_observation_stamp,-1.)

    def test_textureless_wall_is_valid_but_blank_buffers_are_not(self):
        n,cells=self.process('LOOK',image=np.full((2,2),29315,np.uint16))
        self.assertEqual(len(cells),2);self.assertEqual(n.last_pair,10.2)
        for value in (0,255):
            n,cells=self.process('LOOK',image=np.full((2,2),value,np.uint16))
            self.assertFalse(cells);self.assertEqual(n.last_pair,-1.)

if __name__=='__main__':unittest.main()
