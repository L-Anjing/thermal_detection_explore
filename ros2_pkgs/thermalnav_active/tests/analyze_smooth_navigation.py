#!/usr/bin/env python3
"""Offline comparison of control stops and canonical-route identity; no ROS/GT."""
import argparse,json
from collections import Counter
from pathlib import Path


def analyze(folder):
    def records(name):
        path=folder/name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    metrics=json.loads((folder/'metrics.json').read_text())
    telemetry=records('telemetry.jsonl');commands=[r['data'] for r in telemetry if r['topic']=='command']
    traces=records('actions.execution.jsonl');actions=records('actions.jsonl')
    phase_seconds=Counter();stop_seconds=0.;moving_seconds=0.
    for a,b in zip(commands,commands[1:]):
        dt=b['stamp']-a['stamp']
        if not 0<dt<2.:continue
        phase_seconds[a['phase']]+=dt
        if a['phase'] in ('ALIGN','FOLLOW'):
            moving_seconds+=dt
            if abs(a['vx'])<.02:stop_seconds+=dt
    last_phase={};mid_align=0
    for r in traces:
        key=r['id'];phase=r.get('phase')
        mid_align+=int(last_phase.get(key)=='FOLLOW' and phase=='ALIGN')
        last_phase[key]=phase
    identity=[r for r in traces if 'route_signature' in r]
    probes=[r for r in identity if (r.get('remaining_gain_probe') or {}).get('route_signature')]
    # Pure metadata from the exact route used by execution and the publisher.
    mismatches=sum(r['route_signature']!=r.get('rviz_route_signature') for r in identity)
    prediction_mismatches=sum(r['route_signature']!=r['remaining_gain_probe']['route_signature'] for r in probes)
    tracking=[r for r in identity if r.get('tracking',{}).get('route_signature')]
    tracker_mismatches=sum(r['route_signature']!=r['tracking']['route_signature'] for r in tracking)
    cross=[r['tracking']['cross_track_error_m'] for r in tracking if 'cross_track_error_m' in r['tracking']]
    ended=[r for r in actions if not r.get('censored')]
    return dict(simulation_seconds=metrics['simulation_seconds'],coverage_delta_m2=metrics.get('coverage_delta_m2'),
        travel_delta_m=metrics.get('travel_delta_m'),healthy=metrics.get('healthy'),
        completed_moves=sum(r['action']=='MOVE' and r['success'] for r in ended),
        ended_moves=sum(r['action']=='MOVE' for r in ended),phase_seconds=dict(phase_seconds),
        mid_action_follow_to_align=mid_align,travel_phase_stopped_seconds=stop_seconds,
        travel_phase_seconds=moving_seconds,travel_phase_stopped_fraction=stop_seconds/max(.001,moving_seconds),
        max_abs_command_w=max((abs(r['wz']) for r in commands),default=0.),
        max_command_v=max((r['vx'] for r in commands),default=0.),
        unsafe_command_snapshots=metrics.get('unsafe_command_evidence'),
        canonical_route_samples=len(identity),rviz_route_mismatches=mismatches,
        prediction_route_samples=len(probes),prediction_route_mismatches=prediction_mismatches,
        tracker_route_mismatches=tracker_mismatches,max_sampled_cross_track_m=max(cross,default=None),
        actions=[dict(action=r['action'],success=r['success'],kind=r.get('kind'),reason=r.get('reason')) for r in ended])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    result={name:analyze(a.root/name) for name in ('baseline','smoothed')}
    (a.root/'comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
