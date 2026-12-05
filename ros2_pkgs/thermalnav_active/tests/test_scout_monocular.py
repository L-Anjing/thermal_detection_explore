import sys,unittest,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'));sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_gazebo/launch'))
from lidar_target import localize
from scout_sensors import load_config,model,pose
class DiffDriveTests(unittest.TestCase):
    def scene(self):
        a=np.full((100,100),293.,np.float32);a[20:80,35:65]=307.;K=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
        uv=np.array([(x,y) for x in range(38,63,3) for y in range(25,76,4)]);xyz=np.column_stack([(uv[:,0]-50)*.03,(uv[:,1]-50)*.03,np.full(len(uv),3.)]);return a,K,xyz
    def test_coherent_person_not_background_or_nearest_outlier(self):
        a,K,xyz=self.scene();uv=np.array([(x,y) for x in range(0,100,3) for y in range(0,100,4)]);wall=np.column_stack([(uv[:,0]-50)*.07,(uv[:,1]-50)*.07,np.full(len(uv),7.)]);points=np.vstack([xyz,wall,[[0,0,1],[.01,.01,1]]]);o=localize(a,points,K,[],{})[0]
        self.assertEqual(o['state'],'POSITION_ESTIMATED');self.assertAlmostEqual(o['position'][2],3.);self.assertGreaterEqual(o['support'],8)
    def test_sparse_and_competing_depths_remain_bearing_only(self):
        a,K,xyz=self.scene();self.assertIsNone(localize(a,xyz[:4],K,[],{})[0]['position'])
        # Disjoint pixels avoid Z-buffer hiding either equally supported surface.
        near=xyz[xyz[:,0]<0];far=xyz[xyz[:,0]>=0]*2
        o=localize(a,np.vstack([near,far]),K,[],{})[0];self.assertIsNone(o['position'])
    def test_invalid_behind_camera_never_becomes_a_depth(self):
        a,K,xyz=self.scene();xyz[:,2]=-3.;self.assertEqual(localize(a,xyz,K,[],{})[0]['state'],'BEARING_ONLY')
    def test_mounts_have_identical_sdf_and_urdf_sources_and_one_camera(self):
        c=load_config(ROOT/'config/robot_scout_mini.yaml');c['thermal_camera']['orientation'].update(pitch=-.25,yaw=.4);c['lidar']['position']['z']=.52;s,u=model(c)
        import xml.etree.ElementTree as E
        u=E.fromstring(u)
        for key in ('lidar','thermal_camera','imu'):
            name=c[key]['frame_id'];p=np.array(s.find("link[@name='%s']/pose"%name).text.split(),float);origin=u.find("joint[@name='%s_mount']/origin"%key);q=np.array((origin.get('xyz')+' '+origin.get('rpy')).split(),float);np.testing.assert_allclose(p,q);np.testing.assert_allclose(p,pose(c[key]))
        self.assertEqual(len(s.findall(".//sensor[@type='thermal']")),1);self.assertIsNone(s.find(".//plugin[@name='rl_quadruped_controller']"))
    def test_mono_packet_is_accepted_without_stereo_baseline(self):
        from target_aware import TargetAwareNBV
        import yaml
        cfg=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/nbv.yaml').read_text());p=TargetAwareNBV(cfg,clock=lambda:1.)
        packet=dict(frame='odom',stamp=1.,targets=[],camera=dict(modality='thermal_monocular_lidar',localization_method='lidar_projection',rotation=np.eye(3).tolist(),offset=[0,0,0],K=[[100,0,50],[0,100,50],[0,0,1]],width=100,height=100));self.assertTrue(p.accept_targets(packet))
    def test_fortress_contact_topic_matches_existing_bridge_and_stop_adapter(self):
        sdf,_=model(load_config(ROOT/'config/robot_scout_mini.yaml'))
        sensor=sdf.find(".//sensor[@name='chassis_contact']")
        self.assertEqual(sensor.findtext('contact/topic'),'/sim/chassis_contacts')
        self.assertEqual(sensor.findtext('topic'),sensor.findtext('contact/topic'))
if __name__=='__main__':unittest.main()
