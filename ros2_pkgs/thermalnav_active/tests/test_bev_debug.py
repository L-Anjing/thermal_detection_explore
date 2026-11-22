import unittest,sys,copy
from pathlib import Path
import numpy as np,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bev_debug import geometry_debug,thermal_debug
class BEVDebugTests(unittest.TestCase):
    def scene(self):
        occ=np.zeros((30,40),np.int8);occ[:3]=-1;occ[10:18,15]=100;labels=np.zeros_like(occ,np.int32);labels[3:,:20]=1;labels[3:,20:]=2;covered=np.zeros_like(occ,bool);covered[20:,5:12]=True;return occ,labels,covered
    def test_region_and_portals_can_only_change_geometry_view(self):
        occ,labels,covered=self.scene();before=[x.copy() for x in (occ,labels,covered)]
        a=geometry_debug(occ,labels,[dict(cell=[20,20],kind='logical_distance_boundary')]);thermal=thermal_debug(occ,covered)
        labels2=labels.copy();labels2[3:,8:]=3
        b=geometry_debug(occ,labels2,[dict(cell=[10,20],kind='measured_geometric_neck')])
        self.assertFalse(np.array_equal(a,b));np.testing.assert_array_equal(thermal,thermal_debug(occ,covered))
        for old,new in zip(before,(occ,labels,covered)):np.testing.assert_array_equal(old,new)
    def test_thermal_coverage_changes_leave_geometry_identical(self):
        occ,labels,covered=self.scene();geo=geometry_debug(occ,labels);thermal=thermal_debug(occ,covered);covered[:]=False
        np.testing.assert_array_equal(geo,geometry_debug(occ,labels));self.assertFalse(np.array_equal(thermal,thermal_debug(occ,covered)))
    def test_invalid_region_labels_never_color_unknown_or_occupied(self):
        occ,labels,covered=self.scene();labels[:]=3;a=geometry_debug(occ,labels);plain=geometry_debug(occ)
        # Labels/text can span boundaries, but occupancy raster outside region must remain intact.
        unknown=np.flipud(occ<0);np.testing.assert_array_equal(a[unknown],plain[unknown])
    def test_live_thermal_uses_actual_camera_history_not_sparse_scoring_cells(self):
        occ=np.full((20,20),-1,np.int8);covered=np.zeros_like(occ,bool);covered[::2,::2]=True
        camera=np.full_like(occ,-1);camera[5:15,5:15]=0;camera[5,5]=100;before=camera.copy()
        a=thermal_debug(occ,covered,camera_observation=camera)
        b=thermal_debug(occ,~covered,camera_observation=camera)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(np.count_nonzero(np.all(a==[245,165,50],axis=2)),99)
        np.testing.assert_array_equal(camera,before)
    def test_coverage_overlays_use_shared_pixel_coordinates_without_mutating_inputs(self):
        occ,labels,covered=self.scene();before=covered.copy()
        rgb=thermal_debug(occ,covered,trajectory=[(2.,5.),(12.,5.)],path=[(12.,5.),(12.,15.)])
        unflipped=np.flipud(rgb)
        self.assertTrue(np.all(unflipped[5,5]==[30,180,65]))
        self.assertTrue(np.all(unflipped[10,12]==[180,35,220]))
        np.testing.assert_array_equal(covered,before)

    def test_single_rviz_has_required_views_and_only_two_path_displays(self):
        path=Path(__file__).resolve().parents[1]/'config/pipeline.rviz'
        displays=yaml.safe_load(path.read_text())['Visualization Manager']['Displays']
        topics={d.get('Topic',{}).get('Value') for d in displays if d.get('Enabled')}
        self.assertTrue({'/thermalnav/lidar_bev_raw_debug','/thermalnav/lidar_bev_debug','/thermalnav/thermal/tracks_image','/thermalnav/thermal_coverage_markers','/thermalnav/path','/thermalnav/trajectory'}<=topics)
        target_display=next(d for d in displays if d.get('Topic',{}).get('Value')=='/thermalnav/thermal/target_markers')
        self.assertTrue(target_display['Namespaces']['thermal_target_position']);self.assertFalse(target_display['Namespaces']['thermal_target_uncertainty'])
        self.assertEqual(sum(d['Class']=='rviz_default_plugins/Path' for d in displays),2)

    def test_rviz_thermal_is_image_only_geometry_has_regions(self):
        for name in ('active.rviz','active_debug.rviz'):
            ds=yaml.safe_load((Path(__file__).resolve().parents[1]/'config'/name).read_text())['Visualization Manager']['Displays']
            maps=[d.get('Topic',{}).get('Value') for d in ds if d.get('Class')=='rviz_default_plugins/Map' and d.get('Enabled')]
            self.assertIn('/thermalnav/bev',maps);self.assertNotIn('/thermalnav/camera_bev',maps);self.assertNotIn('/thermalnav/visual_coverage',maps)
            self.assertTrue(any(d.get('Topic',{}).get('Value')=='/thermalnav/thermal_bev_debug' and d['Class']=='rviz_default_plugins/Image' for d in ds))
if __name__=='__main__':unittest.main()
