"""Physical SE(2) cases: coarse-cell false blocks, tyres, corners and braking."""
import sys,math
from pathlib import Path
import numpy as np,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from footprint_collision import RectFootprint,FootprintGrid
ROOT=Path(__file__).resolve().parents[3]

def fixture(res=.05):
 g=FootprintGrid(res,120);g.log[:]=-3.;m=RectFootprint(yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())['robot']);g.footprint=m
 return g,m

def obstacle(g,x,y,value=3.):
 c=g.cell((x,y));g.log[c[1],c[0]]=value;g.frames+=1

def test_rectangle_includes_tyres_and_only_configured_margin():
 g,m=fixture();assert m.length==.62;assert abs(m.width-.5403536)<1e-9
 assert abs(2*m.hx-.72)<1e-9;assert abs(2*m.hy-.6403536)<1e-9
 assert m.pose_free(g,(0,0,0));obstacle(g,0,.275)
 assert not m.pose_free(g,(0,0,0)) # outside chassis width, inside outer tyres

def test_yaw_and_square_corner_overlap_not_cell_centres_only():
 g,m=fixture();obstacle(g,.375,.025)
 assert not m.pose_free(g,(.01,0,0)) # rectangle edge intersects the whole cell
 assert m.pose_free(g,(.01,0,math.pi/2))

def test_unknown_nan_border_are_blocked():
 for value in (0.,float('nan')):
  g,m=fixture();obstacle(g,.15,.15,value);assert not m.pose_free(g,(0,0,0))
 g,m=fixture();assert not m.pose_free(g,(g.origin+.1,0,0))

def test_rotation_sweep_checks_intermediate_rectangle():
 g,m=fixture(.01);obstacle(g,.34,.34)
 assert m.pose_free(g,(0,0,0)) and m.pose_free(g,(0,0,math.pi/2))
 assert not m.turn_free(g,(0,0,0),math.pi/2)

def test_search_mask_is_not_full_collision_permission():
 g,m=fixture();obstacle(g,.325,.325);c=g.cell((0,0))
 assert g.safe(m.inscribed)[c[1],c[0]]
 assert not m.pose_free(g,(*g.world(c),0.))
 assert not g.safe(m.outer)[c[1],c[0]]

def test_route_checks_body_sides_and_map_changes():
 g,m=fixture();a=g.cell((-.8,0));b=g.cell((.8,0));pose=(*g.world(a),0.)
 assert m.route_free(g,[a,b],pose,0.)
 obstacle(g,0,.25);assert not m.route_free(g,[a,b],pose,0.)

def test_command_braking_tail_and_unknown_are_checked():
 g,m=fixture();assert m.rollout_free(g,(0,0,0),.6,0.,.6,0.)
 obstacle(g,.65,0);assert not m.rollout_free(g,(0,0,0),.6,0.,.6,0.)
 g,m=fixture();obstacle(g,0,.275,0.);assert not m.rollout_free(g,(0,0,0),0.,.5,0.,.5)

def test_original_grid_and_disabled_mode_keep_legacy_safety():
 g,m=fixture();g.footprint=None;old=Grid(g.res,g.size);old.log[:]=g.log
 obstacle(g,.5,.5);old.log[:]=g.log
 np.testing.assert_array_equal(g.safe(.4312),old.safe(.4312))


def test_real_stalled_pose_old_circle_false_block_and_same_goal_route():
 from active_core import astar
 from path_navigation import smooth_path
 f=np.load(Path(__file__).parent/'data/rectangular_clearance_real_bev.npz');g,m=fixture(float(f['resolution']))
 g.size=len(f['occ']);g.origin=float(f['origin']);g.log=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.)).astype(np.float32)
 pose=f['pose'];c=g.cell(pose);before=g.log.copy()
 legacy=Grid(g.res,g.size);legacy.origin=g.origin;legacy.log[:]=g.log
 assert not legacy.safe(.4312122362700799)[c[1],c[0]]
 assert m.pose_free(g,pose);safe=g.safe(m.inscribed);assert safe[c[1],c[0]]
 path=smooth_path(g,astar(c,tuple(f['old_goal']),safe),safe,{})
 assert m.route_free(g,path,pose,float(f['old_goal_yaw']))
 assert m.rollout_free(g,pose,.2,0.,0.,0.)
 np.testing.assert_array_equal(before,g.log)


def test_real_subcell_pose_is_not_snapped_into_obstacle_clearance():
 from nbv_planner import NBVPlanner
 f=np.load(Path(__file__).parent/'data/subcell_clearance_real_bev.npz');g,m=fixture(float(f['resolution']));g.size=len(f['occ']);g.origin=float(f['origin']);g.log=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.)).astype(np.float32)
 p=f['pose'];c=g.cell(p);before=g.log.copy()
 assert m.pose_free(g,p);assert not m.pose_free(g,(*g.world(c),p[2]));assert not g.safe(m.inscribed)[c[1],c[0]]
 g.navigation_pose=tuple(p);assert g.safe(m.inscribed)[c[1],c[0]]
 from test_target_aware import config
 planner=NBVPlanner(dict(config(),smooth_navigation_enabled=True));goal=g.cell((2.5,-3.1))
 path=planner.plan_path(g,c,goal,g.safe(m.inscribed))
 assert path and np.allclose(g.world(path[0]),p[:2])
 assert m.route_free(g,path,p,.0)
 np.testing.assert_array_equal(before,g.log)
