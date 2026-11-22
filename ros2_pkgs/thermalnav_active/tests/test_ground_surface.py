import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from ground_surface import SurfaceMap


class SurfaceTests(unittest.TestCase):
    def test_local_native_linefit_and_surface_do_not_create_nav_free(self):
        g=Grid(size=80,floor=0.);g.ground.ready=True;g.ground.imu_up=np.array([0.,0.,1.])
        x,y=np.meshgrid(np.linspace(-5,5,75),np.linspace(-5,5,75));floor=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        z=np.linspace(.2,1.,30);wall=np.c_[np.full(len(z),2.),np.zeros(len(z)),z]
        surface=SurfaceMap(g);labels=surface.update(np.r_[floor,wall],np.array([0.,0.,.4]),g)
        self.assertGreater(np.mean(labels[:len(floor)]==1),.9)
        self.assertTrue((labels[len(floor):]==0).all())
        self.assertGreater(np.isfinite(surface.height).sum(),1000)
        self.assertFalse((g.occupancy()==0).any());self.assertFalse(g.safe().any())

    def test_no_interpolation_across_large_unsupported_gap(self):
        g=Grid(size=80,floor=0.);surface=SurfaceMap(g)
        points=np.array([[x,y,0.] for x in (1.,1.4,5.,5.4) for y in (-.2,.2)])
        surface.rasterize(points,g)
        c=g.cell((3.,0.));self.assertTrue(np.isnan(surface.height[c[1],c[0]]))

if __name__=='__main__':unittest.main()
