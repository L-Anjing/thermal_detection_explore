import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid, astar, line_safe, Regions, Planner


class CoreTests(unittest.TestCase):
    def test_ray_stops_at_measured_obstacle_unknown_behind(self):
        g=Grid(.2,80,floor=0.)
        points=np.array([[3.,0.,.5],[3.,.1,.5]])
        for stamp in (1.,2.,3.):g.integrate(points,np.array([0.,0.,.5]),stamp)
        occ=g.occupancy();end=g.cell((3.,0.));behind=g.cell((4.,0.))
        self.assertEqual(occ[end[1],end[0]],100)
        self.assertEqual(occ[behind[1],behind[0]],-1)
        self.assertFalse(g.covered.any())
        self.assertIn('rejected',g.integrate(points,np.zeros(3),2.))

    def test_coverage_requires_height_band_and_occlusion(self):
        g=Grid(.2,60,floor=0.);g.log[:]=-3
        # Optical z points forward world x, optical y points down.
        R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        K=np.array([[200,0,320],[0,200,180],[0,0,1.]])
        origin=np.array([0.,0.,.9]);visible=g.visible(origin,R,K,640,360,5.)
        self.assertTrue(visible)
        g.log[:,g.cell((2.,0.))[0]]=3
        blocked=g.visible(origin,R,K,640,360,5.)
        self.assertFalse(any(g.world(c)[0]>2. for c in blocked))
        gain=g.observe(blocked,0,1.,origin)
        self.assertGreater(gain,0.)
        self.assertEqual(g.observe(blocked,1,1.,origin),0.)
        self.assertTrue(all(g.camera_mask[y,x]==3 for x,y in blocked))
        self.assertGreater(len(visible),len(blocked))

    def test_unknown_not_traversable_and_smoothing_safe(self):
        safe=np.zeros((30,30),bool);safe[2:28,2:28]=True;safe[2:22,14]=False
        path=astar((5,5),(23,5),safe)
        self.assertTrue(path)
        self.assertTrue(all(line_safe(a,b,safe) for a,b in zip(path,path[1:])))
        self.assertFalse(astar((0,0),(5,5),safe))
        safe[22:28,14]=False
        self.assertFalse(astar((5,5),(23,5),safe))

    def test_footprint_inflates_unknown(self):
        g=Grid(.2,50);g.log[:]=-3;g.log[:,25]=0
        safe=g.safe(.38)
        self.assertFalse(safe[20,24]);self.assertTrue(safe[20,20])




    def test_observed_history_survives_geometry_changes(self):
        g=Grid(.2,50);g.log[:]=-3
        c=g.cell((1.,0.));origin=np.array([0.,0.,.5])
        g.observe({c},0,1.,origin)
        g.log[c[1],c[0]]=3
        self.assertTrue(g.covered[c[1],c[0]])
        self.assertEqual(g.occupancy()[c[1],c[0]],100)
        g.log[c[1],c[0]]=0
        self.assertTrue(g.covered[c[1],c[0]])
        self.assertEqual(g.last_seen[c[1],c[0]],1.)

    def test_region_history_persists(self):
        g=Grid(.2,60);g.log[:]=-3;r=Regions();r.update(g,(0.,0.));keys=set(r.history)
        r.update(g,(4.,0.));self.assertEqual(r.switches,1)
        self.assertTrue(keys.issubset(r.history))


if __name__=='__main__':unittest.main()
