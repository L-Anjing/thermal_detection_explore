"""Forward-only, occluded, Free-only shared actual/NBV near-field model."""
import math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from near_field import near_field_cells,body_from_view
from nbv_planner import predict_visibility
from runtime_evidence import measured_visibility

R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
K=np.array([[320/(2*math.tan(math.radians(35))),0,160],[0,230,120],[0,0,1.]])

def scene():
 g=Grid(.05,200,floor=0.,ground_method='legacy_height_threshold');g.log[:]=-3.;g.near_field_cfg=dict(enabled=True,z_bands=[.4,.9,1.4],aggregation='AND',min_range_m=.5,observation_range_m=7.,rectangles=[(0.,0.,.31,.205)],body_extent_m=.4)
 return g,np.array([.2,0.,.8])

def test_forward_sector_has_no_side_back_or_out_of_range_corners():
 g,o=scene();before=g.log.copy();sector,body=near_field_cells(g,o,R,K,320,(0.,0.,0.));assert sector;assert body
 # A raster edge cell must intersect the actual forward cone; no cell
 # center goes behind the camera, except the separately checked body mask.
 for c in sector:
  x,y=g.world(c);dx=x-o[0];dy=y-o[1]
  assert dx>=-1e-9
  assert abs(dy)<=max(0.,dx+g.res/2)*math.tan(math.radians(35))+g.res/2+1e-9
  assert math.hypot(dx,dy)<.6/(120/230)/math.cos(math.radians(35))+g.res*2
 np.testing.assert_array_equal(g.log,before)

def test_occupied_wall_and_unknown_stop_every_sector_ray():
 for value in (0.,3.):
  g,o=scene();wall=g.cell((.6,0.))[0];g.log[:,wall]=value;occ=g.occupancy();sector,body=near_field_cells(g,o,R,K,320,(0.,0.,0.))
  assert sector;assert not any(x>=wall for x,y in sector);assert all(occ[y,x]==0 for x,y in sector|body)
  from near_field import coverage_components
  model=coverage_components(g,o,R,K,320,240,(0.,0.,0.));assert not any(x>=wall for x,y in model['near']|model['far'])


def test_footprint_is_only_the_uninflated_chassis_free_rectangle():
 g,o=scene();sector,body=near_field_cells(g,o,R,K,320,(0.,0.,0.));assert body
 for cell in body:
  x,y=g.world(cell);assert abs(x)<=.31+1e-9;assert abs(y)<=.205+1e-9
 g.log[:]=0.;assert near_field_cells(g,o,R,K,320,(0.,0.,0.))==(set(),set())


def test_sector_tracks_optical_axis_not_body_yaw():
 g,o=scene();angle=math.pi/2;C=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
 sector,_=near_field_cells(g,o,C@R,K,320,(0.,0.,0.));assert sector
 assert all(g.world(c)[1]>o[1] for c in sector)
 assert any(g.world(c)[0]<o[0] for c in sector) # A rotated camera can face body-left.


def test_actual_and_nbv_use_identical_cells_and_never_change_geometry():
 g,o=scene();before=g.log.copy();view=(np.array([.2,0.,.642]),R,K,320,240);pose=(0.,0.,0.,.158)
 sector,body=near_field_cells(g,o,R,K,320,pose[:3]);actual=measured_visibility(g,o,R,K,320,240,max_range=.05,body_pose=body_from_view(o,R,view))
 predicted,unknown=predict_visibility(g,pose,[view],max_range=.05)
 assert actual==predicted==sector|body;assert not unknown;np.testing.assert_array_equal(g.log,before)
 g.observe(actual,0,10.,o);assert all(g.occupancy()[y,x]==0 for x,y in actual)
 assert g.covered.sum()==len(actual)


def test_original_baseline_can_disable_near_field():
 g,o=scene();g.near_field_cfg['enabled']=False
 assert near_field_cells(g,o,R,K,320,(0.,0.,0.))==(set(),set())
 assert not measured_visibility(g,o,R,K,320,240,max_range=.05)


def test_diagonal_supercover_cannot_cut_an_occupied_corner():
 g,o=scene();g.near_field_cfg['rectangles']=[]
 # Origin on a cell corner; one of the touched start-side cells is Occupied.
 start=g.cell(o);g.log[start[1]-1,start[0]]=3.
 sector,_=near_field_cells(g,o,R,K,320,None)
 assert sector;assert not any(g.world(c)[1]<0. for c in sector)
 from path_navigation import segment_cells
 continuous=(o[:2]-g.origin)/g.res-.5
 assert all(g.occupancy()[y,x]==0 for c in sector for x,y in segment_cells(continuous,c))


def test_rviz_persists_only_committed_sector_even_without_visible_floor_support():
 from types import SimpleNamespace as S
 from active_visualization import ActiveVisualization
 g,o=scene();view=(np.array([.2,0.,.642]),R,K,320,240);v=object.__new__(ActiveVisualization)
 v.node=S(grid=g,views={0:view});v.scan=(np.empty((0,3)),o,10.)
 v.surface=S(height=np.full(g.log.shape,np.nan),camera_cells=lambda *args:np.zeros(g.log.shape,bool))
 v.camera_seen=np.zeros(g.log.shape,bool);v.camera_history=np.full(g.log.shape,-1,np.int8);v.frusta={};v.inferred=np.zeros(g.log.shape,bool)
 frame=S(header=S(stamp=S(sec=10,nanosec=0)));info=S(width=320,height=240);transforms=[(0,frame,o,R,K,info)]
 v.on_pair(transforms,commit=False);assert not v.camera_seen.any();assert np.all(v.camera_history==-1)
 v.on_pair(transforms,commit=True);sector,body=near_field_cells(g,o,R,K,320,(0.,0.,0.))
 from near_field import coverage_components
 model=coverage_components(g,o,R,K,320,240,(0.,0.,0.));expected=model['near']|model['footprint']|model['far']
 assert set(zip(*np.where(v.camera_seen)[::-1]))==expected
 assert set(zip(*np.where(v.camera_history==0)[::-1]))==expected
 assert not v.inferred.any()


def test_analytic_height_band_entry_tracks_tf_height_pitch_and_and_or():
 from near_field import coverage_geometry,ray_entry_distance
 g,o=scene();model=coverage_geometry(g,o,R,K,320,240)
 assert abs(model['d_start_m']-(1.4-.8)/(120/230))<1e-10
 assert abs(model['radius_m']-model['d_start_m']-g.res)<1e-10
 o[2]=1.1;higher=coverage_geometry(g,o,R,K,320,240)
 assert abs(higher['d_start_m']-(1.1-.4)/(120/230))<1e-10
 g.near_field_cfg['aggregation']='OR';lower=coverage_geometry(g,o,R,K,320,240);assert lower['d_start_m']==.5
 g.near_field_cfg['aggregation']='AND'
 edge=ray_entry_distance(g,o,R,K,320,240,np.array([0.,math.radians(30)]))
 assert abs(edge[1]-edge[0]/math.cos(math.radians(30)))<1e-8
 angle=.15;C=np.array([[math.cos(angle),0.,-math.sin(angle)],[0.,1.,0.],[math.sin(angle),0.,math.cos(angle)]])
 tilted=coverage_geometry(g,o,C@R,K,320,240);assert abs(tilted['pitch']-angle)<1e-9
 assert tilted['d_start_m']>higher['d_start_m']


def test_vector_supercover_matches_independent_segment_traversal():
 from near_field import free_ray_mask
 from path_navigation import segment_cells
 g,o=scene();rng=np.random.default_rng(7);occ=g.occupancy();occ[rng.integers(85,120,70),rng.integers(85,125,70)]=100
 targets=np.c_[rng.integers(90,125,120),rng.integers(85,115,120)];p=(o[:2]-g.origin)/g.res-.5
 expected=[all(0<=x<g.size and 0<=y<g.size and occ[y,x]==0 for x,y in segment_cells(p,c)) for c in targets]
 np.testing.assert_array_equal(free_ray_mask(g,o,targets,occ),expected)


def test_unobservable_and_band_does_not_create_infinite_near_fill():
 from near_field import coverage_components
 g,o=scene();angle=.85;C=np.array([[math.cos(angle),0.,-math.sin(angle)],[0.,1.,0.],[math.sin(angle),0.,math.cos(angle)]])
 model=coverage_components(g,o,C@R,K,320,240,(0.,0.,0.))
 assert model['geometry']['d_start_m'] is None;assert not model['near'];assert not model['far']
 assert model['footprint']


def test_no_seam_for_changed_tf_height_pitch_yaw_and_aggregation():
 from validate_analytic_near_field import seam_check
 from near_field import coverage_components
 g,o=scene()
 for z,pitch,yaw,aggregation in ((.8,0.,0.,'AND'),(1.1,-.15,.7,'AND'),(.65,.12,-1.2,'AND'),(.8,.1,1.5,'OR')):
  o[:2]=.2*np.array([math.cos(yaw),math.sin(yaw)]);o[2]=z;g.near_field_cfg['aggregation']=aggregation
  Cy=np.array([[math.cos(yaw),-math.sin(yaw),0.],[math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
  Cp=np.array([[math.cos(pitch),0.,-math.sin(pitch)],[0.,1.,0.],[math.sin(pitch),0.,math.cos(pitch)]])
  current=Cy@Cp@R;body=(0.,0.,yaw);model=coverage_components(g,o,current,K,320,240,body);observed=model['near']|model['footprint']|model['far']
  check=seam_check(g,o,current,K,320,240,body,observed)
  assert check['pass_check'],check
