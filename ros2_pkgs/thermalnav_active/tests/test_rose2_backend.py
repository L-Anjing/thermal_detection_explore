import sys,unittest,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from room_manager import RoomMap
class ROSE2AdapterTests(unittest.TestCase):
 def test_async_labels_keep_map_coordinates_free_mask_and_dominant_id(self):
  with tempfile.TemporaryDirectory() as temp:
   g=Grid(.2,40);g.log[2:38,2:38]=-3.;g.log[0,:]=3.;g.frames=1;g.last_scan=1.;original=g.log.copy()
   m=RoomMap(dict(region_segmentation_backend='rose2',rose2_bridge_directory=temp));m.update(g);initial=m.at((10,10));self.assertGreater(initial,0)
   request=np.load(Path(temp)/'inputs/request.npz');labels=np.zeros((40,40),np.int32);labels[2:38,2:24]=8;labels[2:38,24:38]=9;labels[0,0]=8
   np.savez_compressed(Path(temp)/'results/response.npz',session=request['session'],version=request['version'],labels=labels,success=True,error='',resolution=.2,origin=[g.origin,g.origin],frame_id='odom',stamp=1.,seconds=.2,raw_rooms=2)
   m.update(g);self.assertEqual(m.at((10,10)),initial);self.assertNotEqual(m.at((30,10)),initial);self.assertFalse(np.any(m.labels[g.occupancy()!=0]));np.testing.assert_array_equal(g.log,original)
   self.assertEqual(m.segmenter.stats['source'],'rose2');self.assertEqual(m.segmenter.stats['regions_from_rose2'],2)
   self.assertTrue(all(p['width_m'] is None for p in m.portals))
 def test_coordinate_mismatch_never_applies_a_response(self):
  with tempfile.TemporaryDirectory() as temp:
   g=Grid(.2,30);g.log[2:28,2:28]=-3.;g.log[0,:]=3.;g.frames=1;g.last_scan=1.
   m=RoomMap(dict(region_segmentation_backend='rose2',rose2_bridge_directory=temp));m.update(g);before=m.labels.copy();r=np.load(Path(temp)/'inputs/request.npz')
   np.savez_compressed(Path(temp)/'results/response.npz',session=r['session'],version=r['version'],labels=np.ones((30,30),np.int32),success=True,error='',resolution=.1,origin=[g.origin,g.origin],frame_id='odom',stamp=1.,seconds=.1,raw_rooms=1)
   m.update(g);np.testing.assert_array_equal(m.labels,before);self.assertIn('coordinate',m.segmenter.stats['error'])
