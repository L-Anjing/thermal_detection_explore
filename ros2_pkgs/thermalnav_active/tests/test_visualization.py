import sys
from pathlib import Path
import unittest
import numpy as np

def test_batched_voxel_display_matches_scalar_float32_bytes_and_never_changes_evidence():
    from active_visualization import voxel_debug_points
    from active_core import Grid
    g=Grid(.2,30);g.ground.normal=np.array([.03,-.02,.999]);g.ground.offset=.04
    g.obstacle_voxels={(2,3,4):.79,(5,6,7):.8,(7,8,9):3.,(9,2,1):1.2}
    before=g.obstacle_voxels.copy();expected=[]
    for (x,y,h),evidence in g.obstacle_voxels.items():
        if evidence<.8:continue
        wx,wy=g.world((x,y));expected.append((wx,wy,g.ground.ground_z(wx,wy)+(h+.5)*.1/g.ground.normal[2]))
    assert voxel_debug_points(g).astype('<f4').tobytes()==np.asarray(expected,dtype='<f4').tobytes()
    assert g.obstacle_voxels==before
    g.obstacle_voxels={};assert voxel_debug_points(g).shape==(0,3)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_visualization import project_scan,ActiveVisualization,display_candidates
from active_core import Grid,Viewpoint
from ground_surface import SurfaceMap
from types import SimpleNamespace
from rclpy.time import Time
from visualization_msgs.msg import Marker

class VisualizationTests(unittest.TestCase):
    def test_planar_trajectory_stays_above_map_without_changing_raw_odometry(self):
        from geometry_msgs.msg import PoseStamped
        published={};g=Grid(size=20,floor=-.33)
        node=SimpleNamespace(grid=g,frame='odom',create_publisher=lambda typ,topic,qos:SimpleNamespace(get_subscription_count=lambda:1,publish=lambda m:published.__setitem__(topic,m)),create_subscription=lambda *args:None)
        vis=ActiveVisualization(node)
        for i,z in enumerate((-.02,-.4,-.7)):
            p=PoseStamped();p.header.frame_id='odom';p.header.stamp.sec=i+1
            p.pose.position.x=float(i);p.pose.position.z=z;p.pose.orientation.w=1.;vis.trace.append(p)
        for floor in (-.33,-.2):
            g.floor=floor;vis.publish_trajectory(Time(seconds=10).to_msg())
            planar=published['/thermalnav/trajectory'];raw=published['/thermalnav/trajectory_3d']
            self.assertEqual(len(planar.poses),3)
            self.assertTrue(all(p.pose.position.z>g.floor+.015 for p in planar.poses))
            self.assertEqual([p.pose.position.z for p in raw.poses],[-.02,-.4,-.7])
            self.assertEqual([p.pose.position.x for p in planar.poses],[0.,1.,2.])
            self.assertEqual([p.header.stamp.sec for p in planar.poses],[1,2,3])
            self.assertEqual(planar.poses[-1].pose.position.x,vis.trace[-1].pose.position.x)
            self.assertIsNot(planar.poses[-1],vis.trace[-1])
            cached=planar.poses[-1]
            vis.publish_trajectory(Time(seconds=11).to_msg())
            self.assertIs(published['/thermalnav/trajectory'].poses[-1],cached)
        vis.trace=vis.trace[-1:];vis.publish_trajectory(Time(seconds=12).to_msg())
        self.assertEqual(len(vis.planar_cache),1)

    def test_projection_rejects_rear_outside_and_occluded_returns(self):
        R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        K=np.array([[200.,0,160],[0,200,90],[0,0,1.]])
        p=np.array([[3.,0,.3],[6.,0,.6],[-1,0,0],[3,20,0],[30,0,0]])
        visible=project_scan(p,np.zeros(3),R,K,320,180)
        np.testing.assert_allclose(visible,[p[0]])

    def test_history_persists_and_live_obstacle_updates_are_independent(self):
        g=Grid(size=20,floor=0.)
        node=SimpleNamespace(grid=g,create_publisher=lambda *args:SimpleNamespace(get_subscription_count=lambda:1,publish=lambda _:None),create_subscription=lambda *args:None)
        vis=ActiveVisualization(node);history=vis.camera_history;geometry=g.log
        vis.surface.height[1,1]=0.;vis.camera_seen[1,1]=True;vis.refresh_camera_history()
        self.assertEqual(history[1,1],0)
        for evidence in [0.,.7,1.2,2.7]:
            geometry[1,1]=evidence;vis.refresh_camera_history()
            self.assertEqual(history[1,1],0)
        geometry[1,1]=3.;vis.refresh_camera_history()
        self.assertEqual(history[1,1],100)
        geometry[1,1]=0.;vis.refresh_camera_history()
        self.assertEqual(history[1,1],100)
        geometry[1,1]=-3.;vis.refresh_camera_history()
        self.assertEqual(history[1,1],0)
        self.assertEqual(history[0,0],-1)
        geometry[0,0]=3.;vis.refresh_camera_history()
        self.assertEqual(history[0,0],-1) # LiDAR alone does not invent camera history.

class CameraFootprintTests(unittest.TestCase):
    def test_real_camera_origin_frustum_and_occlusion(self):
        g=Grid(size=80,floor=0.);g.log[:]=-3.
        origin=np.array([.327,0.,.4]);R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        K=np.array([[200.,0,160],[0,200,90],[0,0,1.]])
        points=np.array([[3.,0,.4],[3.,1.,.4],[3.,-1.,.4]])
        surface=SurfaceMap(g);surface.height[35:46,45:56]=0.
        original=g.log.copy();mask=surface.camera_cells(g,origin,R,K,320,180)
        self.assertTrue(mask.any());ys,xs=np.where(mask)
        self.assertTrue(all(g.world((x,y))[0]>.327 for x,y in zip(xs,ys)))
        self.assertFalse(mask[g.cell((0,0))[1],g.cell((0,0))[0]])
        np.testing.assert_array_equal(g.log,original)
        wall=g.cell((2.,0.))[0];g.log[:,wall]=3.
        blocked=surface.camera_cells(g,origin,R,K,320,180)
        self.assertFalse(blocked[:,wall+1:].any())

    def test_display_history_requires_committed_image_and_does_not_rewrite_geometry(self):
        g=Grid(size=80,floor=0.);g.log[:]=-3.
        node=SimpleNamespace(grid=g,create_publisher=lambda *args:SimpleNamespace(get_subscription_count=lambda:1,publish=lambda _:None),create_subscription=lambda *args:None)
        vis=ActiveVisualization(node);vis.surface.height[35:46,45:56]=0.
        R=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        K=np.array([[200.,0,160],[0,200,90],[0,0,1.]])
        origin=np.array([.327,0.,.4]);points=np.array([[3.,0.,.4]])
        vis.scan=(points,np.array([0.,0.,.5]),10.)
        image=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10,nanosec=0)))
        pair=[(0,image,origin,R,K,SimpleNamespace(width=320,height=180))]
        vis.on_pair(pair,commit=False);self.assertFalse(vis.camera_seen.any())
        vis.on_pair(pair,commit=True);self.assertTrue(vis.camera_seen.any())
        seen=vis.camera_seen.copy();y,x=np.argwhere(seen)[-1]
        g.log[y,x]=3.;vis.refresh_camera_history();self.assertEqual(vis.camera_history[y,x],100)
        g.log[y,x]=0.;vis.refresh_camera_history();self.assertEqual(vis.camera_history[y,x],100)
        np.testing.assert_array_equal(vis.camera_seen,seen)
        unseen=g.cell((-.5,0));g.log[unseen[1],unseen[0]]=3.;vis.refresh_camera_history()
        self.assertEqual(vis.camera_history[unseen[1],unseen[0]],-1)

    def test_accepted_camera_map_publishes_without_waiting_for_debug_timer(self):
        published=[];g=Grid(size=20,floor=0.)
        node=SimpleNamespace(grid=g,frame='odom',create_publisher=lambda typ,topic,qos:SimpleNamespace(get_subscription_count=lambda:1,publish=lambda m:published.append((topic,m))),create_subscription=lambda *args:None)
        vis=ActiveVisualization(node);vis.camera_seen[10,10]=True;vis.surface.height[10,10]=0.;vis.refresh_camera_history()
        from builtin_interfaces.msg import Time as Stamp
        vis.publish_camera_map(Stamp(sec=12,nanosec=500000000))
        topic,m=published[-1];self.assertEqual(topic,'/thermalnav/camera_bev');self.assertEqual(m.header.stamp.sec,12)
        self.assertEqual(m.data[10*g.size+10],0);self.assertEqual(m.data[0],-1)
        self.assertFalse(g.covered.any());self.assertFalse((g.occupancy()==0).any())


class MarkerLifecycleTests(unittest.TestCase):
    def test_integral_float_route_does_not_index_grid_with_floats(self):
        safe=np.ones((40,40),bool)
        v=Viewpoint((20,20),0.,set(),[(10.,10.),(20.,20.)],'MOVE',utility=1.)
        self.assertEqual(display_candidates([v],safe),[(20,20)])
        safe[15,15]=False
        self.assertEqual(display_candidates([v],safe),[])

    def test_top_ten_actual_safe_positions_and_removed_goal(self):
        published={};debug_enabled=[True]
        def publisher(_type,topic,_qos):
            return SimpleNamespace(get_subscription_count=lambda:int(debug_enabled[0]) if topic=='/thermalnav/markers' else 1,publish=lambda msg:published.__setitem__(topic,msg))
        g=Grid(size=60);g.log[:]=-3.;g.log[20,20]=3.
        candidates=[Viewpoint((10+i,30),.3,set(),[],'MOVE',utility=float(i)) for i in range(18)]
        candidates.append(Viewpoint((20,20),0.,set(),[],'MOVE',utility=100.))
        current=candidates[3]
        node=SimpleNamespace(grid=g,frame='odom',radius=.38,odom=None,current=current,
            planner=SimpleNamespace(candidates=candidates,sequence=[current]),
            get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=10)),
            create_publisher=publisher,create_subscription=lambda *args:None)
        vis=ActiveVisualization(node);vis.publish()
        main=published['/thermalnav/exploration_markers'].markers
        dots=next(m for m in main if m.ns=='candidates')
        self.assertEqual(len(dots.points),10)
        arrows=[m for m in main if m.ns=='candidate_orientation']
        self.assertEqual(len(arrows),10)
        self.assertTrue(all(abs(np.arctan2(m.points[1].y-m.points[0].y,m.points[1].x-m.points[0].x)-.3)<1e-6 for m in arrows))
        self.assertFalse(any(m.ns=='near_field_inferred' for m in main))
        self.assertEqual([(p.x,p.y) for p in dots.points],[g.world((10+i,30)) for i in range(17,7,-1)])
        self.assertTrue(all(m.lifetime.sec==3 for m in main))
        goal=next(m for m in main if m.ns=='selected')
        self.assertEqual((goal.points[0].x,goal.points[0].y),g.world(current.cell))
        debug_enabled[0]=False;node.current=None;vis.publish()
        refreshed=published['/thermalnav/exploration_markers'].markers
        self.assertTrue(any(m.ns=='selected' and m.action==Marker.DELETE for m in refreshed))
        self.assertTrue(any(m.ns=='selected_orientation' and m.action==Marker.DELETE for m in refreshed))
        self.assertTrue(any(m.ns=='candidate_orientation' and m.action==Marker.DELETE for m in refreshed))
        self.assertEqual(len(next(m for m in refreshed if m.ns=='candidates').points),0)
        self.assertEqual(node.planner.candidates,candidates)
        debug_enabled[0]=True;vis.publish()
        self.assertTrue(any(m.ns=='selected' and m.action==Marker.DELETE for m in published['/thermalnav/markers'].markers))

if __name__=='__main__':unittest.main()


class DisplayVoxelOwnershipTests(unittest.TestCase):
    def test_fifo_eviction_and_input_buffer_ownership_are_bounded(self):
        from collections import OrderedDict
        from unittest.mock import patch
        g=Grid(size=20)
        node=SimpleNamespace(grid=g,frame='odom',create_publisher=lambda *a:SimpleNamespace(get_subscription_count=lambda:0,publish=lambda _:None),create_subscription=lambda *a:None)
        vis=ActiveVisualization(node)
        self.assertIsInstance(vis.voxels,OrderedDict)
        points=np.array([[1.,2.,.5],[2.,3.,.6]])
        with patch.object(vis.surface,'update',return_value=np.zeros(len(points),np.int8)):
            vis.on_scan(points,np.array([0.,0.,.5]),1.)
        saved=[p.copy() for p in vis.voxels.values()];points[:]=99.
        for actual,expected in zip(vis.voxels.values(),saved):np.testing.assert_array_equal(actual,expected)
        # Updating an existing key must not move it to the newest position.
        first=next(iter(vis.voxels));vis.voxels[first]=saved[0].copy()
        self.assertEqual(next(iter(vis.voxels)),first)
        vis.voxels=OrderedDict((i,np.array([float(i),0.,0.])) for i in range(80002))
        with patch.object(vis.surface,'update',return_value=np.empty(0,np.int8)):
            vis.on_scan(np.empty((0,3)),np.array([0.,0.,.5]),2.)
        self.assertEqual(len(vis.voxels),80000);self.assertEqual(next(iter(vis.voxels)),2)
