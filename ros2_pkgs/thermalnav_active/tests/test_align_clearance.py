import ast,json,os,sys,unittest,xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from analyze_planning_clearance import CellClearance,distances,primitives,ROOT

class AlignClearanceTests(unittest.TestCase):
    def test_exact_cell_square_distance_matches_brute_force(self):
        g=Grid(.2,30);g.log[:]=-3.;rng=np.random.default_rng(51);mask=rng.random(g.log.shape)<.15;g.log[mask]=3.
        original=g.log.copy();cc=CellClearance(g);p=rng.uniform(g.origin+.01,-g.origin-.01,(100,2));observed=cc.evaluate(p);centers=g.origin+(np.argwhere(mask)[:,::-1]+.5)*g.res
        expected=np.array([min(np.linalg.norm(np.maximum(np.abs(centers-q)-g.res/2,0.),axis=1).min(),np.minimum(q-g.origin,g.origin+g.size*g.res-q).min()) for q in p])
        np.testing.assert_allclose(observed,expected,atol=1e-10);np.testing.assert_array_equal(original,g.log)

    def test_unknown_blockage_not_mislabelled_physical_occupancy(self):
        g=Grid(.2,20);g.log[:]=-3.;g.log[10,11]=0.;g.log[10,16]=3.
        p=[g.world((10,10))];before=g.log.copy()
        self.assertLess(CellClearance(g).evaluate(p)[0],CellClearance(g,occupied_only=True).evaluate(p)[0])
        np.testing.assert_array_equal(g.log,before)

    def test_map_border_still_counts_as_clearance_boundary(self):
        g=Grid(.2,10);g.log[:]=-3.;c=CellClearance(g)
        self.assertAlmostEqual(c.evaluate([[g.origin+.1,0.]])[0],.1)

    def test_projected_mesh_and_closed_box_geometry(self):
        triangle=np.array([[[0.,0.,0.],[2.,0.,1.],[0.,2.,1.]]]);d,_=distances([[.2,.2],[3.,0.]],triangle)
        np.testing.assert_allclose(d,[0.,1.])
        box=primitives(ET.fromstring('<geometry><box><size>2 2 2</size></box></geometry>'));self.assertEqual(box.shape,(12,3,3))
        d,_=distances([[0.,0.],[2.,0.]],box);np.testing.assert_allclose(d,[0.,1.])

    def test_probe_disabled_is_byte_identical_and_enabled_preserves_collisions(self):
        source=(ROOT/'ros2_pkgs/thermalnav_gazebo/launch/world_sensors.py').read_text();fn=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='physics_diagnostics');scope={'os':os,'ET':ET};exec(compile(ast.Module(body=[fn],type_ignores=[]),'diagnostic_hook','exec'),scope)
        text='<sdf version="1.7"><world name="default"><model name="robot0"><link name="base"><collision name="body"><pose>1 2 3 0 0 0</pose><geometry><box><size>1 2 3</size></box></geometry></collision></link></model></world></sdf>'
        with patch.dict(os.environ,{},clear=True):self.assertEqual(scope['physics_diagnostics'](text),text)
        before=ET.fromstring(text);expected=ET.tostring(before.find('.//collision'))
        with patch.dict(os.environ,{'THERMALNAV_PHYSICS_PROBE':'/tmp/reader.so','THERMALNAV_PHYSICS_LOG':'/tmp/read.jsonl'}):after=ET.fromstring(scope['physics_diagnostics'](text))
        self.assertEqual(ET.tostring(after.find('.//collision')),expected);self.assertEqual(len(after.findall('.//sensor')),1)
        self.assertEqual(after.findtext('.//sensor/contact/collision'),'body')

    def test_compressed_raw_trace_remains_replayable(self):
        import gzip,tempfile
        from analyze_align_execution import read_text
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.jsonl'
            with gzip.open(str(p)+'.gz','wt') as f:f.write('{"stamp":1.5}\n')
            self.assertEqual(read_text(p),'{"stamp":1.5}\n')
            self.assertEqual(read_text(Path(str(p)+'.gz')),'{"stamp":1.5}\n')

    def test_exploration_control_and_mapping_frozen(self):
        # Whole-file hashes for retired strategies cannot define the current
        # contract. Keep exact safety/map/TF bytes and executor AST checks,
        # plus ALL real candidate/path/gain equality, in the mainline audit.
        from test_mainline import MainlineTests
        audit=MainlineTests()
        audit.test_all_sensor_mapping_and_motion_sources_unchanged()
        audit.test_all_real_frozen_choices_paths_gains_and_candidates_identical()

if __name__=='__main__':unittest.main()
