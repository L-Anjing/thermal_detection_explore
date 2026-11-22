"""Reject incoherent thermal stereo inputs before declaring a usable pair."""
import sys
import copy
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sensor_msgs.msg import Image, CameraInfo
from thermal_stereo_node import validate_pair


class ThermalStereoTests(unittest.TestCase):
    def pair(self):
        messages = []
        for side in ('left', 'right'):
            image = Image()
            image.header.frame_id = f'robot0/thermal_{side}_optical'
            image.header.stamp.sec = 10
            image.width, image.height, image.encoding = 320, 180, 'mono16'
            info = CameraInfo()
            info.header = copy.deepcopy(image.header)
            info.width, info.height = image.width, image.height
            info.k = [231., 0., 160., 0., 231., 90., 0., 0., 1.]
            messages.extend((image, info))
        left, left_info, right, right_info = messages
        return [left, right, left_info, right_info]

    def test_pair_accepts_small_capture_skew(self):
        pair = self.pair()
        pair[1].header.stamp.nanosec = 10_000_000
        validate_pair(*pair, .03)

    def test_stale_capture_or_calibration_is_rejected(self):
        for index in (1, 3):
            pair = self.pair()
            pair[index].header.stamp.sec += 1
            with self.assertRaises(ValueError):
                validate_pair(*pair, .03)

    def test_rejects_reused_camera_and_mislabelled_calibration(self):
        for index in (1, 2):
            pair = self.pair()
            pair[index].header.frame_id = pair[0].header.frame_id if index == 1 else 'wrong_frame'
            with self.assertRaises(ValueError):
                validate_pair(*pair, .03)

    def test_color_fake_temperature_and_invalid_intrinsics_are_rejected(self):
        for defect in ('encoding', 'size', 'intrinsics'):
            pair = self.pair()
            if defect == 'encoding':
                pair[1].encoding = 'rgb8'
            elif defect == 'size':
                pair[1].width = 640
            else:
                pair[3].k[4] = float('nan')
            with self.assertRaises(ValueError):
                validate_pair(*pair, .03)


if __name__ == '__main__':
    unittest.main()
