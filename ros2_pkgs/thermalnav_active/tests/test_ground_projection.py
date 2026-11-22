import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar
from ground_projection import GroundReference


def scene():
    x,y=np.meshgrid(np.linspace(-5,5,65),np.linspace(-5,5,65))
    floor=np.c_[x.ravel(),y.ravel(),(-.044*x-.294).ravel()]
    # Measured square obstacle faces plus a vertical wall, in the same odom frame.
    y,z=np.meshgrid(np.linspace(-.4,.4,12),np.linspace(.18,.6,10))
    box=np.c_[np.full(y.size,2.),y.ravel(),(-.044*2-.294+z).ravel()]
    y,z=np.meshgrid(np.linspace(-4,4,40),np.linspace(.18,1.5,12))
    wall=np.c_[np.full(y.size,4.),y.ravel(),(-.044*4-.294+z).ravel()]
    return floor,box,wall


class GroundProjectionTests(unittest.TestCase):
    def test_tilted_odom_floor_and_real_obstacles(self):
        floor,box,wall=scene();points=np.r_[floor,box,wall];ref=GroundReference()
        g,o,u,diag=ref.classify(points,np.array([0.,0.,.095]))
        self.assertTrue(diag['ready']);self.assertGreater(diag['sensor_height'],.35)
        self.assertEqual(o[:len(floor)].sum(),0)
        self.assertTrue(o[len(floor):].all());self.assertTrue(g[:len(floor)].all())
        self.assertLess(diag['plane_rmse'],1e-6)
        self.assertGreater(((floor[:,2]>=-.21)&(floor[:,2]<=1.37)).sum(),100)

    def test_support_does_not_clear_column_and_unknown_is_blocked(self):
        g=Grid(size=80);floor,_,_=scene();g.ground.update(floor,np.array([0.,0.,.095]))
        p=np.array([[1.,0.,g.ground.ground_z(1.,0.)]])
        for t in range(1,8):g.integrate(p,np.array([0.,0.,.095]),float(t))
        c=g.cell(p[0]);self.assertTrue(g.ground_support[c[1],c[0]])
        self.assertEqual(g.occupancy()[c[1],c[0]],-1)
        self.assertFalse(g.safe()[c[1],c[0]])
        self.assertFalse(astar(g.cell((0,0)),c,g.safe()))

    def test_reliable_obstacle_survives_single_ground_scan(self):
        g=Grid(size=80);floor,box,_=scene();origin=np.array([0.,0.,.095])
        for t in range(1,5):g.integrate(np.r_[floor,box],origin,float(t))
        c=g.cell(box[len(box)//2]);self.assertEqual(g.occupancy()[c[1],c[0]],100)
        before=dict(g.obstacle_voxels);g.integrate(floor,origin,5.)
        self.assertEqual(g.occupancy()[c[1],c[0]],100)
        self.assertTrue(g.obstacle_voxels);self.assertTrue(before)

    def test_uncertain_and_above_collision_band_are_not_obstacles(self):
        floor,_,_=scene();ref=GroundReference();ref.update(floor,np.array([0.,0.,.095]))
        p=np.array([[1.,0.,ref.ground_z(1.,0.)+h] for h in (.09,-.15,2.)])
        ground,obstacle,uncertain,_=ref.classify(p,np.array([0.,0.,.095]),update=False)
        self.assertFalse(ground.any());self.assertFalse(obstacle.any());self.assertTrue(uncertain[:2].all());self.assertFalse(uncertain[2])
        # Sparse geometry cannot bootstrap strong free-space evidence.
        new=Grid(size=80);new.integrate(p,np.array([0.,0.,.095]),1.)
        self.assertFalse((new.occupancy()==0).any())

    def test_far_return_verifies_near_ray_without_fake_truncated_hit(self):
        g=Grid(size=140,floor=0.);g.ground.ready=True
        origin=np.array([0.,0.,.43])
        # Real returns at >10m: retain the measured near ray, no hit at 10m.
        rays=np.array([[12.,0.,0.],[12.,0.,.43],[3.,0.,0.]])
        for t in range(1,10):g.integrate(rays,origin,float(t),update_ground=False)
        near=g.cell((1.,0.));limit=g.cell((10.,0.));behind=g.cell((11.,0.))
        self.assertEqual(g.occupancy()[near[1],near[0]],0)
        self.assertNotEqual(g.occupancy()[limit[1],limit[0]],100)
        self.assertEqual(g.occupancy()[behind[1],behind[0]],-1)

    def test_near_vertical_beam_keeps_clearance_inside_sensor_cell(self):
        g=Grid(size=80,floor=0.);g.ground.ready=True
        # Sensor is not centered in the cell. This beam traverses 0.43 ->
        # 0.30m before exiting the first cell: both height bands are measured.
        origin=np.array([.01,.01,.43]);points=np.array([[.6,.01,0.]])
        for t in range(1,8):g.integrate(points,origin,float(t),update_ground=False)
        c=g.cell(origin);self.assertEqual(g.clearance[c[1],c[0]],3)
        self.assertEqual(g.occupancy()[c[1],c[0]],0)

if __name__=='__main__':unittest.main()
