import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from thermal_core import detect_hot_regions,thermal_color,thermal_gray


class ThermalTests(unittest.TestCase):
    def test_background_structure_is_radiometric_and_not_a_detection(self):
        k=np.tile(np.array([291.15,293.15,295.15,296.15],np.float32),(30,20))
        before=k.copy();gray=thermal_gray(k)
        self.assertEqual(len(np.unique(gray)),4);self.assertTrue(np.all(np.diff(gray[0,:4].astype(int))>0))
        self.assertFalse(detect_hot_regions(k)[0]);np.testing.assert_array_equal(k,before)
        k[5:25,30:40]=307.15
        self.assertEqual(len(detect_hot_regions(k)[0]),1)
        self.assertGreater(thermal_gray(k)[10,35],gray.max())

    def test_multiple_actual_hot_components_and_cold_occlusion(self):
        k=np.full((120,200),293.15,np.float32);k[20:95,20:40]=307.15;k[30:100,110:135]=307.15
        boxes,mask=detect_hot_regions(k)
        self.assertEqual(len(boxes),2);self.assertEqual([b['area'] for b in boxes],[1500,1750])
        # A cold occluder replaces measured pixels, not a world-coordinate ID.
        k[30:100,110:135]=293.15
        boxes,mask=detect_hot_regions(k);self.assertEqual(len(boxes),1);self.assertEqual(mask[:,110:135].max(),0)

    def test_noise_invalid_and_display_cannot_create_detection(self):
        k=np.full((60,80),293.15,np.float32);k[10,10]=307.;k[0,0]=np.nan
        boxes,mask=detect_hot_regions(k);self.assertFalse(boxes)
        color=thermal_color(k);self.assertEqual(color.shape,(60,80,3));self.assertEqual(color.dtype,np.uint8)
        self.assertEqual(thermal_color(np.array([[307.15]],np.float32)).tolist(),thermal_color(np.array([[307.15]],np.float32)).tolist())

if __name__=='__main__':unittest.main()
