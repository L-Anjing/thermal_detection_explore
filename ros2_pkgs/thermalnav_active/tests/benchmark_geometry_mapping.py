#!/usr/bin/env python3
"""Replay locally captured geometry snapshots against both implementations.

Only load trusted local fixtures produced by THERMALNAV_GEOMETRY_FIXTURES.
Run after the measured simulation to avoid competing for its CPU budget.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mapping_snapshot import integrate_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    os.environ.pop('THERMALNAV_GEOMETRY_FIXTURES', None)
    rows = []
    for path in sorted(args.fixtures.glob('frame_*.pkl')):
        with path.open('rb') as stream:
            payload = pickle.load(stream)
        outputs = {}
        timings = {}
        for backend in ('python', 'cpp'):
            timings[backend] = []
            for _ in range(args.repeats):
                begin = time.perf_counter()
                work, diagnostic, _ = integrate_snapshot(**payload, backend=backend)
                timings[backend].append((time.perf_counter() - begin) * 1000)
            outputs[backend] = work, diagnostic
        reference, expected = outputs['python']
        native, actual = outputs['cpp']
        for name in ('log', 'clearance', 'ground_support'):
            np.testing.assert_array_equal(getattr(reference, name), getattr(native, name), err_msg=name)
        assert reference.obstacle_voxels == native.obstacle_voxels
        assert (reference.last_scan, reference.frames) == (native.last_scan, native.frames)
        np.testing.assert_array_equal(reference.ground.normal, native.ground.normal)
        assert reference.ground.offset == native.ground.offset
        for name in ('rays', 'hits', 'ground_returns', 'uncertain_returns', 'obstacle_voxels'):
            if name in expected:
                assert expected[name] == actual[name], name
        row = dict(fixture=path.name, input_frames=payload['grid'].frames,
                   points=len(payload['points']), input_voxels=len(payload['grid'].obstacle_voxels),
                   exact_geometry_equal=True, wall_ms=timings,
                   median_ms={name: float(np.median(values)) for name, values in timings.items()})
        row['speedup'] = row['median_ms']['python'] / row['median_ms']['cpp']
        rows.append(row)
        print(json.dumps(row), flush=True)
    if not rows:
        raise SystemExit('No local geometry fixtures found')
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
