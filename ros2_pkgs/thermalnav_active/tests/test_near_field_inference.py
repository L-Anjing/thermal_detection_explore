import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from ground_surface import infer_near_field


class NearFieldTests(unittest.TestCase):
    def test_sparse_lidar_anchors_beyond_blind_zone_remain_bounded(self):
        g=Grid(size=60,floor=0.);before=g.log.copy()
        points=np.array([[2.7,0.,0.],[2.9,.06,0.],[3.1,-.06,0.]])
        inferred=infer_near_field(g,points,(0.,0.),np.ones(g.log.shape,bool),
            radius=2.,anchor_range=4.,cluster_radius=.6,neighbor_bins=1)
        self.assertGreater(inferred.sum(),3)
        for y,x in np.argwhere(inferred):self.assertLessEqual(np.linalg.norm(g.world((x,y))),2.)
        np.testing.assert_array_equal(g.log,before);self.assertFalse(g.covered.any())

    def test_bounded_cluster_inference_does_not_change_free_or_coverage(self):
        g=Grid(size=40,floor=0.);before=g.log.copy()
        points=np.array([[1.2,0.,0.],[1.25,.01,0.],[1.28,.015,0.]])
        inferred=infer_near_field(g,points,(0.,0.),np.ones(g.log.shape,bool))
        self.assertGreater(inferred.sum(),3);self.assertFalse(g.covered.any())
        np.testing.assert_array_equal(g.log,before);self.assertFalse((g.occupancy()==0).any())
        for y,x in np.argwhere(inferred):self.assertLessEqual(np.linalg.norm(g.world((x,y))),2.)

    def test_wall_missing_support_and_sparse_anchors_stop_fill(self):
        g=Grid(size=40,floor=0.);points=np.array([[1.2,0.,0.],[1.25,.01,0.],[1.28,.015,0.]])
        support=np.ones(g.log.shape,bool);wall=g.cell((.6,0.))[0];g.log[:,wall]=3.
        inferred=infer_near_field(g,points,(0.,0.),support);self.assertFalse(inferred[:,wall:].any())
        self.assertFalse(infer_near_field(g,points[:2],(0.,0.),support).any())
        self.assertFalse(infer_near_field(g,points,(0.,0.),np.zeros_like(support)).any())

if __name__=='__main__':unittest.main()
