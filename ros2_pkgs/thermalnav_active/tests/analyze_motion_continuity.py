#!/usr/bin/env python3
"""Summarize observed commands and execution phases from a completed validator run."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def percentiles(values):
    return dict(zip(('p50', 'p95', 'p99', 'max'), map(float, np.percentile(values, (50, 95, 99, 100))))) if values else None


def analyze(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    motion = json.loads((folder / 'motion_samples.json').read_text())
    actions = [json.loads(line) for line in (folder / 'actions.jsonl').read_text().splitlines()]
    execution = [json.loads(line) for line in (folder / 'actions.execution.jsonl').read_text().splitlines()]
    ticks = [row for row in execution if row.get('event') == 'tick']
    pipeline = summary.get('pipeline_samples', [])
    start = min(row['stamp'] for row in pipeline if row.get('stamp', -1) > 0)
    commands = motion['checked_command']
    gaps = [(b['wall'] - a['wall']) * 1000 for a, b in zip(commands, commands[1:]) if abs(a['v']) > .05]
    guard = [row for row in motion['guard_status'] if row['positive_last_command']]
    rejected = [row for row in guard if not row['valid']]
    result = dict(actual_sim_seconds=summary['actual_sim_seconds'], travel_m=summary['metrics']['travel_m'],
                  move_completed=summary['metrics']['move_completed'], look_completed=summary['metrics']['look_completed'],
                  navigation_failures=summary['metrics']['nav_failures'],
                  action_outcomes=dict(collections.Counter(row.get('kind') for row in actions)),
                  completed_action_sensor_wait_s=sum(row.get('timing', {}).get('sensor_wait_s', 0) for row in actions),
                  positive_command_receive_gap_ms=percentiles(gaps), positive_guard_samples=len(guard),
                  positive_guard_rejected_samples=len(rejected),
                  positive_guard_rejection_reasons=dict(collections.Counter(row.get('reason') for row in rejected)),
                  guard_command_wall_age_ms=percentiles([row['command_wall_age_s'] * 1000 for row in guard if row.get('command_wall_age_s') is not None]),
                  legacy_vlm=summary.get('event_vlm'), python_gc=summary['metrics'].get('python_gc'), windows=[])
    for lower in range(0, int(summary['actual_sim_seconds']), 300):
        upper = min(lower + 300, summary['actual_sim_seconds'])
        selected = [row for row in ticks if lower <= row['stamp'] - start < upper and row.get('phase') == 'FOLLOW']
        straight = [row for row in selected if row.get('tracking', {}).get('remaining_m', 0) > 1.5 and abs(row.get('tracking', {}).get('heading_error_rad', 10)) < .15]
        samples = [row for row in pipeline if lower <= row.get('stamp', -1) - start < upper]
        result['windows'].append(dict(from_sim_s=lower, to_sim_s=upper, follow_samples=len(selected), straight_samples=len(straight),
            follow_speed_m_s=percentiles([row['linear_speed'] for row in selected]),
            straight_follow_speed_m_s=percentiles([row['linear_speed'] for row in straight]),
            mapping_ms=percentiles([row['geometry']['async_mapping_ms'] for row in samples if row.get('geometry', {}).get('async_mapping_ms') is not None]),
            stale_status_samples=sum('stale odometry' in row.get('diagnostic', '') for row in samples)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.folder)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
