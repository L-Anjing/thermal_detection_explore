import io,json,queue,sqlite3,sys,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from footprint_diagnostics import integration_observer,FootprintRecorder
from analyze_footprint_stop import analyze,ROOT

class FootprintEvidenceTests(unittest.TestCase):
    def test_historical_exact_trigger_and_same_map_epoch(self):
        f=ROOT/'log/exploration_value_v35'
        if not f.exists():self.skipTest('retained historical run unavailable')
        d=analyze(f);self.assertEqual([x['cell'] for x in d['triggers']],[(292,252)])
        self.assertEqual([x['replayed_safe'] for x in d['checks']],[True,False])
        a,b=[x['command'] for x in d['checks']]
        self.assertEqual(a['scan_stamp'],b['scan_stamp'])
        self.assertEqual(a['cell'],[290,254]);self.assertEqual(b['cell'],[290,253])
        self.assertLess(d['triggers'][0]['window_observed_changes'][0]['command_stamp'],263.)
        self.assertGreater(d['triggers'][0]['continuous_rotation_circle_to_cell_gap'],0.)
        # Continuous gap does not alter conservative raster safety.
        self.assertFalse(d['checks'][1]['replayed_safe'])

    def test_disabled_observer_failure_preserves_original_call_and_map(self):
        a=Grid(.2,50,ground_method='legacy_height_threshold');b=Grid(.2,50,ground_method='legacy_height_threshold')
        points=np.array([[1.,0.,.3],[1.,.3,-.33],[2.,0.,.6]])
        def broken(*args):raise RuntimeError('diagnostic failure')
        probe=SimpleNamespace(limit=10.,pending=None,errors=0,before=broken,after=broken,node=SimpleNamespace(grid=b))
        observed=integration_observer(b.integrate,probe)
        ra=a.integrate(points,np.array([0.,0.,0.]),1.);rb=observed(points,np.array([0.,0.,0.]),1.)
        self.assertEqual(ra.keys(),rb.keys());self.assertEqual(ra['hits'],rb['hits'])
        np.testing.assert_array_equal(a.log,b.log);self.assertEqual(a.obstacle_voxels,b.obstacle_voxels)
        self.assertEqual(probe.errors,1)

    def test_successful_observer_returns_original_result_once(self):
        seen=[];answer=object();probe=SimpleNamespace(limit=10.,pending=None,errors=0,node=SimpleNamespace(grid='grid'),before=lambda *a:seen.append('before') or {},after=lambda *a:seen.append('after'))
        def original(*args,**kw):seen.append('original');return answer
        self.assertIs(integration_observer(original,probe)(None,None,1.),answer)
        self.assertEqual(seen,['before','original','after'])

    def test_capture_retains_double_precision_and_sqlite_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=FootprintRecorder.__new__(FootprintRecorder);p.path=Path(d)/'evidence.sqlite';p.enabled=True;p.errors=0;p.dropped=0;p.jobs=queue.Queue(maxsize=4)
            p.thread=threading.Thread(target=p.writer);p.thread.start()
            a=np.array([.8-1e-10,.8+1e-10],np.float64);p.submit(dict(stamp=1.,event='scan'),dict(evidence=a));p.close()
            db=sqlite3.connect(p.path);meta,blob=db.execute('select meta,arrays from frames order by id limit 1').fetchone();db.close()
            self.assertEqual(json.loads(meta)['stamp'],1.)
            np.testing.assert_array_equal(np.load(io.BytesIO(blob))['evidence'],a)
            self.assertEqual(p.errors,0);self.assertEqual(p.dropped,0)

if __name__=='__main__':unittest.main()
