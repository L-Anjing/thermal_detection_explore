"""Meaningful geometry, evidence and ranking regressions without ROS or GT."""
import copy
import math
import sys
import unittest
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from intent_exploration import ExplorationPlanner
from nbv_planner import NBVViewpoint
from reference_stereo_target import StereoTargetLocalizer
from target_memory import TargetMemory
from target_aware import TargetAwareNBV,inspection_gain

ROOT=Path(__file__).resolve().parents[1]
K=np.array([[231.,0.,160.],[0.,231.,90.],[0.,0.,1.]])
R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])


def config():
    cfg=yaml.safe_load((ROOT/'config/nbv.yaml').read_text())
    cfg.update(yaml.safe_load((ROOT/'config/target_aware.yaml').read_text()))
    # Frozen legacy behavior is an explicit baseline; V1 tests opt in below.
    cfg.update(thermal_centric_mode='baseline',region_by_region_enabled=False,
        region_segmentation_backend='baseline',stable_region_tracking_enabled=False,
        smooth_navigation_enabled=False,efficiency_fix_enabled=False,forward_near_fill_enabled=False,
        region_route_mode='baseline',nbv_backend='python',nbv_async=False)
    return cfg


def stereo(disparity=10):
    left=np.full((180,320),293.15,np.float32);right=left.copy()
    left[30:150,140:165]=307.15
    if disparity is not None:right[30:150,140-disparity:165-disparity]=307.15
    return left,right


def localized():
    localizer=StereoTargetLocalizer(config())
    return localizer.process(*stereo(),K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.12,0.,0.]))[0]


def fixture():
    g=Grid(.2,80,floor=0.,ground_method='legacy_height_threshold');g.log[4:-4,4:-4]=-3.
    pose=(0.,0.,0.,.7)
    cam=dict(offset=[.3,0.,.2],rotation=R.tolist(),K=K.tolist(),width=320,height=180,baseline_m=.12)
    cam['right']=copy.deepcopy(cam);cam['right']['offset'][1]-=.12
    target=dict(target_id='TH0001',position=[3.5,0.,.9],covariance=(np.eye(3)*.1).tolist(),
        confidence=.8,last_seen=10.,last_position_stamp=10.,inspection_count=0,needs_inspection=True,
        views=[],state='localized_candidate')
    return g,pose,cam,target


class StereoLocalizationTests(unittest.TestCase):
    def test_multiline_metric_depth_and_covariance(self):
        observation=localized()
        self.assertAlmostEqual(observation['position'][2],231*.12/10,places=5)
        self.assertGreater(observation['support'],50)
        self.assertGreater(np.linalg.eigvalsh(observation['covariance']).min(),0.)
        self.assertFalse(observation['human_confirmed'])

    def test_baseline_is_calibrated_not_constant(self):
        s=StereoTargetLocalizer(config())
        obs=s.process(*stereo(),K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.2,0.,0.]))[0]
        self.assertAlmostEqual(obs['position'][2],4.62)

    def test_absent_zero_negative_disparity_is_bearing_only(self):
        for disparity in (None,0,-5):
            obs=StereoTargetLocalizer(config()).process(*stereo(disparity),K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.12,0.,0.]))
            self.assertIsNone(obs[0]['position']);self.assertAlmostEqual(np.linalg.norm(obs[0]['bearing']),1.)

    def test_partial_occlusion_rejects_wrong_surface_depth(self):
        left,right=stereo();right[:,130:141]=293.15
        obs=StereoTargetLocalizer(config()).process(left,right,K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.12,0.,0.]))
        self.assertIsNone(obs[0]['position'])

    def test_vertical_disagreement_and_ambiguous_correspondence(self):
        left,right=stereo();right[:]=293.15;right[130:175,130:155]=307.15
        obs=StereoTargetLocalizer(config()).process(left,right,K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.12,0.,0.]))
        self.assertIsNone(obs[0]['position'])
        left[:]=293.15;left[30:150,140:155]=307.15
        right[:]=293.15;right[30:150,110:125]=307.15;right[30:150,130:145]=307.15
        obs=StereoTargetLocalizer(config()).process(left,right,K,np.zeros(5),K,np.zeros(5),np.eye(3),np.array([-.12,0.,0.]))
        self.assertIsNone(obs[0]['position'])


class TargetMemoryTests(unittest.TestCase):
    def test_repeat_frames_reuse_identity_without_fake_inspections(self):
        memory=TargetMemory(config());obs=localized()
        for stamp in range(10):memory.update([obs],[0,0,0],np.eye(3),float(stamp))
        targets=memory.snapshot(9.)['targets'];self.assertEqual(len(targets),1)
        self.assertEqual(targets[0]['inspection_count'],1)
        self.assertEqual(targets[0]['evidence_count'],10)
        self.assertFalse(targets[0]['human_confirmed'])

    def test_actual_transforms_and_new_view_evidence(self):
        memory=TargetMemory(config());obs=localized();point=np.array(obs['position'])
        for n,origin in enumerate(([0,0,0],[1,0,0],[-1,0,0])):
            evidence=copy.deepcopy(obs);evidence['position']=(point-np.array(origin)).tolist()
            evidence['bearing']=(point-np.array(origin))/np.linalg.norm(point-np.array(origin))
            memory.update([evidence],origin,np.eye(3),float(n))
        target=memory.snapshot(3.)['targets'][0]
        self.assertEqual(target['inspection_count'],3);self.assertFalse(target['needs_inspection'])
        np.testing.assert_allclose(target['position'],point)

    def test_partial_person_height_shift_does_not_create_new_id(self):
        obs=localized();obs['covariance']=(np.eye(3)*.01).tolist()
        # Camera Y becomes world vertical, as on the real robot.
        memory=TargetMemory(config())
        memory.update([obs],[0,0,0],R,1.)
        partial=copy.deepcopy(obs);partial['position'][1] += .6
        memory.update([partial],[0,0,0],R,2.)
        self.assertEqual(len(memory.tracks),1)

    def test_bearing_failure_cannot_create_fake_3d_or_confirm_person(self):
        memory=TargetMemory(config());obs=localized();obs.update(position=None,covariance=None)
        for stamp in range(4):memory.update([obs],[0,0,0],np.eye(3),float(stamp))
        target=memory.snapshot(4.)['targets'][0]
        self.assertIsNone(target['position']);self.assertEqual(target['state'],'uncertain')
        self.assertEqual(target['inspection_count'],0)

    def test_uncertain_depth_jitter_and_same_frame_body_fragments_keep_one_id(self):
        memory=TargetMemory(config());obs=localized()
        obs['covariance']=(np.eye(3)*1.).tolist()
        memory.update([obs],[0,0,0],np.eye(3),1.)
        noisy=copy.deepcopy(obs);noisy['position'][2]+=1.2
        memory.update([noisy],[0,0,0],np.eye(3),2.)
        self.assertEqual(len(memory.tracks),1)
        fragment=copy.deepcopy(noisy);fragment['position'][1]+=.4
        fragment['bbox']=[140,30,12,20]
        memory.update([noisy,fragment],[0,0,0],np.eye(3),3.)
        self.assertEqual(len(memory.tracks),1)


class InspectionTests(unittest.TestCase):
    def test_no_targets_visible_target_and_wall_occlusion(self):
        g,p,c,t=fixture();cfg=config()
        self.assertEqual(inspection_gain(g,p,c,[],10.,cfg)[0],0.)
        self.assertGreater(inspection_gain(g,p,c,[t],10.,cfg)[0],0.)
        wall=g.cell((2.,0.))[0];g.log[:,wall]=3.
        self.assertEqual(inspection_gain(g,p,c,[t],10.,cfg)[0],0.)

    def test_fov_saturation_new_angle_and_bounded_uncertainty(self):
        g,p,c,t=fixture();cfg=config();initial=inspection_gain(g,p,c,[t],10.,cfg)[0]
        self.assertEqual(inspection_gain(g,(*p[:2],math.pi,p[3]),c,[t],10.,cfg)[0],0.)
        t['views']=[dict(direction=[-1.,0.,0.])]
        self.assertEqual(inspection_gain(g,p,c,[t],10.,cfg)[0],0.)
        shifted=(0.,-2.,math.atan2(2.,3.5),.7)
        self.assertGreater(inspection_gain(g,shifted,c,[t],10.,cfg)[0],0.)
        t['views']=[];t['covariance']=(np.eye(3)*1e8).tolist()
        self.assertLessEqual(inspection_gain(g,p,c,[t],10.,cfg)[0],1.)
        t['inspection_count']=3;t['needs_inspection']=False
        self.assertEqual(inspection_gain(g,p,c,[t],10.,cfg)[0],0.)

    def test_target_gain_changes_ranking_but_prediction_is_readonly(self):
        g,p,c,t=fixture();planner=TargetAwareNBV(config(),clock=lambda:10.)
        self.assertTrue(planner.accept_targets(dict(stamp=10.,frame='odom',camera=c,targets=[t])))
        start=g.cell(p);front=NBVViewpoint(start,0.,set(),[start],'LOOK');back=NBVViewpoint(start,math.pi,set(),[start],'LOOK')
        cells=set((x,y) for x in range(45,50) for y in range(35,40))
        front._visibility=(cells,set());back._visibility=(cells,set())
        before=copy.deepcopy(planner.target_packet);covered=g.covered.copy();log=g.log.copy()
        # Remove turn cost so the only ranking difference is Inspection Gain.
        for q in (front,back):planner.score(q,g,(p[0],p[1],math.pi,p[3]),np.ones(g.log.shape),.38)
        self.assertGreater(back.components['geometry_score'],front.components['geometry_score'])
        self.assertGreater(front.utility,back.utility)
        self.assertGreater(front.components['inspection_gain'],0.)
        self.assertEqual(back.components['inspection_gain'],0.)
        self.assertGreater(front.utility-front.components['geometry_score'],0.)
        self.assertEqual(before,planner.target_packet)
        np.testing.assert_array_equal(covered,g.covered);np.testing.assert_array_equal(log,g.log)

    def test_no_target_plan_matches_existing_nbv(self):
        g,p,c,t=fixture();cfg=config();views=[(np.array(c['offset']),R,K,320,180)]
        baseline=ExplorationPlanner(cfg,clock=lambda:10.);new=TargetAwareNBV(cfg,clock=lambda:10.)
        a=baseline.plan(g,p,views);b=new.plan(g,p,views)
        self.assertIsNotNone(a);self.assertIsNotNone(b)
        self.assertEqual((a.cell,a.yaw,a.path,a.utility),(b.cell,b.yaw,b.path,b.utility))
        self.assertEqual([(v.cell,v.yaw,v.utility) for v in baseline.candidates],[(v.cell,v.yaw,v.utility) for v in new.candidates])

    def test_target_only_candidate_and_original_footprint_rejection(self):
        g,p,c,t=fixture();g.covered[:]=True
        planner=TargetAwareNBV(config(),clock=lambda:10.);planner.accept_targets(dict(stamp=10.,frame='odom',camera=c,targets=[t]))
        v=planner.plan(g,p,[(np.array(c['offset']),R,K,320,180)])
        self.assertIsNotNone(v);self.assertGreater(v.components['inspection_gain'],0.)
        self.assertEqual(v.components['expected_gain_m2'],0.)
        self.assertTrue(g.safe(planner.rotation_radius)[v.cell[1],v.cell[0]])
        g.log[v.cell[1],v.cell[0]]=3.
        self.assertIn('footprint',planner.invalidated(v,g,p,[(np.array(c['offset']),R,K,320,180)]))

    def test_stale_or_malformed_target_packet_falls_back(self):
        g,p,c,t=fixture();planner=TargetAwareNBV(config(),clock=lambda:10.)
        self.assertFalse(planner.accept_targets(dict(stamp=1.,frame='odom',camera=c,targets=[t])))
        t['covariance']=[[float('nan')]*3]*3
        self.assertFalse(planner.accept_targets(dict(stamp=10.,frame='odom',camera=c,targets=[t])))
        self.assertEqual(planner.target_inputs(),(None,[]))

if __name__=='__main__':unittest.main()
