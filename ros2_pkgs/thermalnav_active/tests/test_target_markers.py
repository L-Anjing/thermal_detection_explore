"""RViz positions distinguish location reliability with stable IDs and no fake points."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from target_markers import TargetMarkers


class TargetMarkerTests(unittest.TestCase):
    def target(self):
        return dict(target_id='TH0001', position=[2., -1., .7], covariance=(np.eye(3)*.04).tolist(),
                    last_position_stamp=10., state='uncertain')

    def dots(self, array):
        return [m for m in array.markers if m.ns=='thermal_target_position' and m.action==Marker.ADD]

    def test_uncertain_yellow_becomes_green_at_same_marker_id_and_location(self):
        builder=TargetMarkers();target=self.target()
        yellow=self.dots(builder.build([target],10.,Time(sec=10)))[0]
        self.assertEqual((yellow.color.r,yellow.color.g,yellow.color.b),(1.,1.,0.))
        target['state']='localized_candidate'
        green=self.dots(builder.build([target],11.,Time(sec=11)))[0]
        self.assertEqual((green.color.r,green.color.g,green.color.b),(0.,1.,0.))
        self.assertEqual((yellow.ns,yellow.id),(green.ns,green.id))
        self.assertEqual(green.header.frame_id,'odom')
        self.assertEqual((green.pose.position.x,green.pose.position.y,green.pose.position.z),(2.,-1.,.7))

    def test_poor_location_evidence_returns_green_to_yellow(self):
        builder=TargetMarkers();target=self.target();target['state']='localized_candidate'
        for covariance,now in ((np.eye(3)*4,11.),(np.eye(3)*4,80.)):
            target['covariance']=covariance.tolist()
            dot=self.dots(builder.build([target],now,Time(sec=int(now))))[0]
            self.assertEqual((dot.color.r,dot.color.g,dot.color.b),(1.,1.,0.))

    def test_reliable_historical_location_stays_green_with_age_label(self):
        builder=TargetMarkers();target=self.target();target['state']='localized_candidate'
        fresh=self.dots(builder.build([target],11.,Time(sec=11)))[0]
        output=builder.build([target],80.,Time(sec=80));old=self.dots(output)[0]
        self.assertEqual((old.color.r,old.color.g,old.color.b),(0.,1.,0.))
        self.assertEqual(old.id,fresh.id);self.assertLess(old.color.a,fresh.color.a)
        text=next(m for m in output.markers if m.type==Marker.TEXT_VIEW_FACING)
        self.assertIn('localized history (70s)',text.text)
        self.assertFalse(target.get('human_confirmed',False))
        self.assertFalse(self.dots(builder.build([target],311.,Time(sec=311))))

    def test_bearing_only_invalid_and_expired_targets_never_create_points(self):
        builder=TargetMarkers();target=self.target()
        self.assertTrue(self.dots(builder.build([target],10.,Time(sec=10))))
        target['position']=None
        removed=builder.build([target],11.,Time(sec=11))
        self.assertFalse(self.dots(removed))
        self.assertEqual(sum(m.action==Marker.DELETE for m in removed.markers),3)
        target=self.target();target['position'][0]=float('nan')
        self.assertFalse(builder.build([target],11.,Time(sec=11)).markers)
        self.assertFalse(builder.build([self.target()],311.,Time(sec=311)).markers)

    def test_no_covariance_display_and_existing_outline_deleted_without_changing_evidence(self):
        builder=TargetMarkers();target=self.target();before=copy.deepcopy(target)
        output=builder.build([target],10.,Time(sec=10))
        label=next(m for m in output.markers if m.type==Marker.TEXT_VIEW_FACING)
        self.assertIn('TH0001 uncertain',label.text)
        self.assertNotIn('sigma',label.text)
        self.assertFalse(any(m.type==Marker.LINE_STRIP and m.action==Marker.ADD for m in output.markers))
        self.assertTrue(any(m.ns=='thermal_target_uncertainty' and m.action==Marker.DELETE for m in output.markers))
        self.assertEqual(before,target)


if __name__=='__main__':unittest.main()
