import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from mapping_snapshot import integrate_snapshot,commit_geometry
class MappingSnapshotTests(unittest.TestCase):
 def test_geometry_matches_direct_integrator_and_camera_updates_survive_commit(self):
  g=Grid(.2,80,floor=0.);original=g.log.copy();ref=copy.deepcopy(g);origin=np.array([0.,0.,.32]);angles=np.linspace(-np.pi,np.pi,180);ground=np.c_[3*np.cos(angles),3*np.sin(angles),np.zeros(180)];wall=np.c_[np.full(60,4.),np.linspace(-3,3,60),np.linspace(.2,1.6,60)];points=np.vstack([ground,wall])
  work,d,elapsed=integrate_snapshot(g,points,origin,1.,10.)
  np.testing.assert_array_equal(g.log,original)
  ref.integrate(points,origin,1.,max_range=10.)
  for key in ('log','clearance','ground_support'):np.testing.assert_array_equal(getattr(ref,key),getattr(work,key))
  self.assertEqual(ref.obstacle_voxels,work.obstacle_voxels)
  g.covered[30,30]=True;g.last_seen[30,30]=.8;g.visual_new=1
  commit_geometry(g,work)
  self.assertTrue(g.covered[30,30]);self.assertEqual(g.last_seen[30,30],.8);self.assertEqual(g.visual_new,1);self.assertEqual(g.last_scan,1.)

 def test_owned_geometry_payload_excludes_thermal_and_live_native_handles(self):
  import pickle
  from mapping_snapshot import geometry_input
  g=Grid(.2,80,floor=0.);g._nbv_native=lambda:None
  payload=geometry_input(g);serialized=pickle.dumps(payload)
  self.assertFalse(hasattr(payload,'covered'));self.assertFalse(hasattr(payload,'_nbv_native'))
  before=payload.log.copy();g.log[:]=3.
  np.testing.assert_array_equal(payload.log,before)
  origin=np.array([0.,0.,.32]);points=np.array([[1.,0.,0.],[2.,0.,1.]])
  ref=copy.deepcopy(pickle.loads(serialized));ref.integrate(points,origin,1.)
  work,_,_=integrate_snapshot(pickle.loads(serialized),points,origin,1.,10.)
  np.testing.assert_array_equal(ref.log,work.log)
