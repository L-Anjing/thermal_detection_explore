"""Validate RViz geometry against actual labels without changing planner state."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
import yaml
from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from active_visualization import ActiveVisualization
from room_manager import RoomManager
from region_markers import region_markers
from test_room_manager import house


def scene():
    g=house();m=RoomManager({'min_actual_gain_m2':.2});m.update(g)
    left=m.topology.at((20,25));right=m.topology.at((55,25))
    m.physical_region=left;m.active=right
    m.memory[left].update(status='ACTIVE',thermal_coverage=.42,pending_targets=['TH1'])
    m.memory[right].update(status='DEFERRED',thermal_coverage=.18,pending_targets=[],deferred_reason='no_safe_productive_nbv')
    return g,m,left,right


class RegionMarkerTests(unittest.TestCase):
    def test_regions_use_known_label_cells_and_full_area_with_physical_active_region(self):
        g,m,left,right=scene();before=(g.log.copy(),g.covered.copy(),m.topology.labels.copy(),copy.deepcopy(m.memory),copy.deepcopy(m.topology.portals))
        output=region_markers(g,m,Time(sec=12),'odom',(55,25))
        self.assertEqual(output.markers[0].action,Marker.DELETEALL)
        fills=[r for r in output.markers if r.ns=='region_fill']
        self.assertEqual(len(fills),len(m.topology.rooms))
        for fill in fills:
            for p in fill.points:
                cell=g.cell((p.x,p.y));self.assertEqual(m.topology.at(cell),fill.id)
                self.assertEqual(g.occupancy()[cell[1],cell[0]],0)
            self.assertEqual(fill.header.frame_id,'odom');self.assertEqual(fill.header.stamp.sec,12)
        self.assertEqual([r.id for r in output.markers if r.ns=='region_active'],[left])
        self.assertEqual([r.id for r in output.markers if r.ns=='region_destination'],[right])
        label=next(r for r in output.markers if r.ns=='region_label' and r.id==left)
        self.assertIn('ACTIVE [HERE]',label.text);self.assertIn('Thermal=42%',label.text);self.assertIn('Targets=1',label.text)
        other=next(r for r in output.markers if r.ns=='region_label' and r.id==right)
        self.assertIn('DEFERRED [GOAL]',other.text);self.assertIn('no_safe_productive_nbv',other.text)
        np.testing.assert_array_equal(g.log,before[0]);np.testing.assert_array_equal(g.covered,before[1])
        np.testing.assert_array_equal(m.topology.labels,before[2]);self.assertEqual(m.memory,before[3]);self.assertEqual(m.topology.portals,before[4])

    def test_portal_types_passability_and_tentative_evidence_are_visible(self):
        g,m,left,right=scene();neck=copy.deepcopy(m.topology.portals[0])
        logical=dict(neck,kind='logical_distance_boundary',width_m=None,traversable=True,tentative=False)
        blocked=dict(neck,cell=[36,37],traversable=False,tentative=False)
        m.topology.portals.extend([logical,blocked])
        output=region_markers(g,m,Time(sec=1))
        self.assertTrue(any(r.ns=='portal_measured' and r.type==Marker.SPHERE for r in output.markers))
        self.assertTrue(any(r.ns=='portal_logical' and r.type==Marker.CYLINDER for r in output.markers))
        red=next(r for r in output.markers if r.ns=='portal_blocked')
        self.assertEqual(red.type,Marker.CUBE);self.assertGreater(red.color.r,red.color.g)
        labels=[r.text for r in output.markers if r.ns=='portal_label']
        self.assertTrue(any('neck' in s and 'tentative' in s for s in labels))
        self.assertTrue(any('logical' in s and 'OPEN stable' in s for s in labels))
        self.assertTrue(any('BLOCKED' in s for s in labels))

    def test_exact_cell_edges_include_unknown_hole_and_use_grid_coordinates(self):
        g=Grid(.2,12);g.log[:]=3.;g.log[3:6,3:6]=-3.;g.log[4,4]=0.
        m=SimpleNamespace(active=1,memory={},topology=SimpleNamespace(labels=np.zeros((12,12),np.int32),rooms={1:{}},portals=[]))
        m.topology.labels[3:6,3:6]=1;m.topology.labels[4,4]=0
        m.topology.at=lambda c:int(m.topology.labels[c[1],c[0]])
        g.log.setflags(write=False);g.covered.setflags(write=False);m.topology.labels.setflags(write=False)
        output=region_markers(g,m,Time(sec=1))
        boundary=next(r for r in output.markers if r.ns=='region_boundary')
        self.assertEqual(len(boundary.points),32) # 12 outer faces + 4 hole faces
        length=sum(np.hypot(b.x-a.x,b.y-a.y) for a,b in zip(boundary.points[::2],boundary.points[1::2]))
        self.assertAlmostEqual(length,16*g.res)
        fill=next(r for r in output.markers if r.ns=='region_fill');self.assertEqual(len(fill.points),8)
        label=next(r for r in output.markers if r.ns=='region_label');self.assertEqual(m.topology.at(g.cell((label.pose.position.x,label.pose.position.y))),1)

    def test_all_ids_shown_beyond_old_sixteen_region_limit_and_color_is_stable(self):
        g=Grid(.2,30);g.log[:]=-3.;labels=np.zeros(g.log.shape,np.int32)
        for i in range(20):labels[i+1,2:5]=i+1
        topology=SimpleNamespace(labels=labels,rooms={i:{} for i in range(1,21)},portals=[],at=lambda c:int(labels[c[1],c[0]]))
        m=SimpleNamespace(active=1,topology=topology,memory={})
        output=region_markers(g,m,Time(sec=1),fill_budget=10)
        self.assertEqual(len([r for r in output.markers if r.ns=='region_label']),20)
        color=next(r.color for r in output.markers if r.ns=='region_fill' and r.id==1)
        m.active=2;again=region_markers(g,m,Time(sec=2))
        self.assertEqual(color,next(r.color for r in again.markers if r.ns=='region_fill' and r.id==1))

    def test_empty_topology_clears_retired_markers(self):
        g,m,left,right=scene();region_markers(g,m,Time(sec=1))
        m.topology.labels=None
        cleared=region_markers(g,m,Time(sec=2));self.assertEqual(len(cleared.markers),1)
        self.assertEqual(cleared.markers[0].action,Marker.DELETEALL)
        self.assertEqual(region_markers(g,None,Time(sec=2)).markers[0].action,Marker.DELETEALL)

    def test_existing_visualization_publisher_uses_region_layer_without_camera_commit(self):
        g,m,left,right=scene();published=[]
        node=SimpleNamespace(grid=g,frame='odom',current=SimpleNamespace(cell=(55,25)),planner=SimpleNamespace(room_manager=m))
        vis=ActiveVisualization.__new__(ActiveVisualization);vis.node=node
        vis.room_debug=SimpleNamespace(get_subscription_count=lambda:1,publish=published.append)
        vis.publish_rooms(Time(sec=1))
        self.assertEqual(len(published),1)
        self.assertTrue(any(r.ns=='region_destination' and r.id==right for r in published[0].markers))
        self.assertFalse(g.covered.any())
        vis.room_debug.get_subscription_count=lambda:0;vis.publish_rooms(Time(sec=2))
        self.assertEqual(len(published),1)

    def test_main_and_debug_rviz_enable_layer_with_matching_namespaces(self):
        folder=Path(__file__).resolve().parents[1]/'config'
        for name in ('active.rviz','active_debug.rviz'):
            config=yaml.safe_load((folder/name).read_text())
            displays=config['Visualization Manager']['Displays']
            region=next(r for r in displays if r.get('Topic',{}).get('Value')=='/thermalnav/room_debug')
            self.assertTrue(region['Enabled']);self.assertTrue(region['Namespaces']['region_fill'])
            self.assertTrue(region['Namespaces']['portal_measured']);self.assertTrue(region['Namespaces']['portal_logical'])
            self.assertFalse(region['Namespaces']['region_map_extent'])
            self.assertEqual(region['Topic']['Durability Policy'],'Transient Local')


if __name__=='__main__':unittest.main()
