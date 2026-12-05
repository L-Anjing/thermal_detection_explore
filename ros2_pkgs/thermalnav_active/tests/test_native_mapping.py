"""Exact geometry parity: ray order, height bins, blocked beams and history."""
import sys,copy
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
from active_core import Grid
from native_mapping import integrate

def equal(a,b):
 for name in ('log','clearance','ground_support'):
  np.testing.assert_array_equal(getattr(a,name),getattr(b,name),err_msg=name)
 assert a.obstacle_voxels==b.obstacle_voxels
 assert a.last_scan==b.last_scan and a.frames==b.frames
 np.testing.assert_array_equal(a.ground.normal,b.ground.normal)
 assert a.ground.ready==b.ground.ready and a.ground.offset==b.ground.offset

def compare(g,points,origin,stamp,range_):
 a=copy.deepcopy(g);b=copy.deepcopy(g);covered=b.covered.copy()
 d=a.integrate(points,origin,stamp,max_range=range_);e=integrate(b,points,origin,stamp,max_range=range_)
 equal(a,b);np.testing.assert_array_equal(b.covered,covered)
 for name in ('rays','hits','ground_returns','uncertain_returns','bounded_map_m','obstacle_voxels','rejected'):
  if name in d:assert d[name]==e[name],(name,d,e)
 return b

def test_random_multiframe_voxel_and_clearance_updates_exact():
 rng=np.random.default_rng(925)
 for dtype in (np.float64,np.float32):
  g=Grid(.2,70,floor=0.,ground_method='legacy_height_threshold');g.log[:]=rng.uniform(-3,3,g.log.shape);g.clearance[:]=rng.integers(0,4,g.log.shape);g.ground_support[:]=rng.random(g.log.shape)<.1
  for _ in range(1200):g.obstacle_voxels[tuple(map(int,(rng.integers(0,70),rng.integers(0,70),rng.integers(1,18))))]=float(rng.choice([.4,.8,1.2,2.6,3.]))
  for frame in range(1,7):
   origin=np.array([.03,.07,.55],dtype=dtype);p=rng.uniform([-9,-9,-.08],[9,9,3.],(400,3)).astype(dtype)
   p[:100,2]=0.;p[100:120,:2]=origin[:2];p[120]=[np.nan,0.,0.];p[121]=[101.,0.,0.]
   g=compare(g,p,origin,float(frame),float(rng.choice([2.3,5.,10.,40.])))

def test_boundary_and_near_vertical_beams_preserve_both_clearance_bands():
 g=Grid(.2,80,floor=0.,ground_method='legacy_height_threshold');origin=np.array([.0,.0,.55]);p=[]
 for x,y in [(0.,0.),(.00000000001,0.),(.2,0.),(0.,.2),(.2,.2),(-.2,-.2),(3.,3.),(30.,0.)]:
  for z in [0.,.065,.12,.349999999,.35,.65,1.7,1.700000001,3.]:p.append((x,y,z))
 result=compare(g,np.array(p),origin,1.,4.)
 assert result.clearance[g.cell(origin)[1],g.cell(origin)[0]]==3

def test_ground_plane_classification_and_empty_or_rejected_scan_exact():
 g=Grid(.2,80,floor=0.);xy=np.array([(x,y) for x in np.linspace(-3,3,25) for y in np.linspace(-3,3,25)]);p=np.c_[xy,.01*xy[:,0]-.015*xy[:,1]];origin=np.array([0.,0.,.5])
 g=compare(g,p,origin,1.,10.);assert g.ground.ready
 g=compare(g,np.empty((0,3)),origin,2.,10.)
 compare(g,p,origin,2.,10.);compare(g,p,np.array([100.,0.,.5]),3.,10.)

def test_native_mapping_snapshots_have_no_cross_thread_writes():
 from concurrent.futures import ThreadPoolExecutor
 from mapping_snapshot import integrate_snapshot
 rng=np.random.default_rng(26);g=Grid(.2,80,floor=0.,ground_method='legacy_height_threshold');p=rng.uniform([-4,-4,0.],[4,4,2.],(500,3));origin=np.array([0.,0.,.5]);before=g.log.copy()
 with ThreadPoolExecutor(max_workers=4) as pool:
  output=list(pool.map(lambda _:integrate_snapshot(g,p,origin,1.,10.,backend='cpp')[0],range(8)))
 for other in output[1:]:equal(output[0],other)
 np.testing.assert_array_equal(g.log,before)
