"""The evaluation must recompute safety, never assume absent flags are safe."""
import json
from pathlib import Path
import tempfile
import unittest
from audit_target_run import audit_run_metrics


class TargetRunAuditTests(unittest.TestCase):
    def test_moving_footprints_are_recomputed_from_recorded_occupancy(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);rows=[]
            for blocked,moving in ((False,True),(True,True),(True,False)):
                occupancy=[[0]*9 for _ in range(9)]
                if blocked:occupancy[4][4]=100
                rows.append(dict(topic='command',data=dict(moving=moving,occupancy=occupancy,
                    radius=.4,resolution=.2,center=4)))
            (path/'telemetry.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            metrics=audit_run_metrics(path,{})
            self.assertEqual(metrics['command_moving_snapshots_audited'],2)
            self.assertEqual(metrics['unsafe_command_evidence'],1)


if __name__=='__main__':unittest.main()
