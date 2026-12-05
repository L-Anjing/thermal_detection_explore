#!/usr/bin/env python3
"""Evidence-only A/B metrics. Unsupported causal/revisit claims stay unverified."""
import json,statistics,argparse,math,sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import ray
ROOT=Path(__file__).resolve().parents[3]


def jsonl(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    return rows


def repeated_path_proxy(folder):
    files=sorted(folder.glob('frame_*.npz'))
    if not files:return None
    f=np.load(files[0]);res=float(f['resolution']);origin=f['origin'];seen={};repeated=0.;previous=None
    for row in jsonl(folder/'actions.execution.jsonl'):
        if not row.get('pose') or 'travel_m' not in row:continue
        xy=row['pose'][:2];cell=tuple(math.floor((v-o)/res) for v,o in zip(xy,origin));distance=row['travel_m']
        if previous is not None:
            step=max(0.,distance-previous[1]);cells=list(ray(previous[0],cell)) or [cell]
            for c in cells:
                if c in seen and distance-seen[c]>=1.:repeated+=step/len(cells)
                seen[c]=distance
        else:seen[cell]=distance
        previous=(cell,distance)
    return repeated


def analyze(folder):
    summary=json.loads((folder/'summary.json').read_text())
    decisions=jsonl(folder/'actions.decisions.jsonl');actions=jsonl(folder/'actions.jsonl')
    status_path=folder.parent/(folder.name+'_status.json')
    capture=json.loads(status_path.read_text()) if status_path.exists() else {}
    d=capture.get('status',{});m=d.get('nbv',{}).get('room_memory',{})
    counts=dict(capture.get('portal_counts',{}));trusted=0
    for row in decisions:
        portals=row.get('planner',{}).get('room_memory',{}).get('portals',[])
        trusted=max(trusted,sum(p.get('wall_supported',False) and p.get('traversable',False) and not p.get('tentative',True) for p in portals))
        for p in portals:
            if p.get('wall_supported') and p.get('kind')=='measured_geometric_neck' and not p.get('tentative',True):
                counts[p['portal_id']]=max(counts.get(p['portal_id'],0),p.get('passed_count',0))
    metrics=summary['metrics'];seconds=summary['actual_sim_seconds'];distance=metrics['travel_m']
    initial=summary['progress'][0].get('coverage_m2',0.) if summary['progress'] else 0.
    # Each run creates a fresh Grid with zero thermal history. Startup
    # observations before the first progress callback are real new coverage.
    first_progress=initial;initial=0.;gain=metrics['visual_coverage_m2']
    timings={k:sum(a.get('timing',{}).get(k,0.) for a in actions) for k in ('alignment_s','stable_wait_s','frame_wait_s','blocked_s','sensor_wait_s')}
    route=m.get('global_coverage_route',{});stats=route.get('stats',{});replans=stats.get('replans',0)
    planner=[r.get('planner',{}).get('nbv_computation_ms') for r in decisions];planner=[x for x in planner if isinstance(x,(int,float))]
    return dict(evidence=dict(summary=str((folder/'summary.json').resolve()),actions=str((folder/'actions.jsonl').resolve()),decisions=str((folder/'actions.decisions.jsonl').resolve()),status=str(status_path.resolve()),status_stamp=d.get('valid_pair_stamp'),status_observed_since=capture.get('observed_since')),
        coverage_rate_basis='fresh zero-history mission; actual thermal coverage / recorded simulated duration; asynchronous startup and uncontrolled seed prohibit causal claims',coverage_first_progress_m2=first_progress,actual_sim_s=seconds,coverage_start_m2=initial,coverage_end_m2=metrics['visual_coverage_m2'],new_measured_coverage_m2=gain,
        thermal_coverage_per_min=gain/(seconds/60.) if seconds else None,thermal_coverage_per_meter=gain/distance if distance else None,
        travel_m=distance,completed_moves=metrics.get('move_completed'),verified_observations=metrics.get('execution_metrics',{}).get('verified_observations'),
        search_region_reentries=m.get('search_reentries'),recorded_physical_portal_passes=sum(counts.values()),portal_counts=counts,
        repeated_portal_traversals=sum(max(0,n-1) for n in counts.values()),necessary_leaf_returns=sum(e.get('necessary_leaf_return',False) for e in capture.get('physical_crossings',[])),
        unnecessary_revisits=None,unnecessary_revisit_status='NOT VERIFIED: no observed physical return with sufficient task evidence; zero-gain is not proof of redundancy',
        revisited_travel_distance_m=None,sampled_revisited_path_proxy_m=repeated_path_proxy(folder),revisited_distance_status='exact historical-region integral NOT VERIFIED; proxy uses recorded execution poses and measured cumulative travel, snapshot grid resolution, ray interpolation, 1m separation from last traversal; no inferred region return or causal claim',
        region_completed=sum(v=='COMPLETED' for v in summary.get('region_status',{}).values()),
        inspection_progress=sum(a.get('actual_new_target_view_evidence',0) for a in actions),inspection_task_states=summary.get('inspection_task_states'),
        route_task_states=route.get('task_states'),route_replans=replans,route_planning_mean_ms=stats.get('planning_ms_total',0.)/replans if replans else None,
        nbv_planning_mean_ms=statistics.mean(planner) if planner else None,timing_s=timings,
        stopped_wait_in_logged_actions_s=sum(v for k,v in timings.items() if k!='alignment_s'),
        nav_failures=metrics.get('nav_failures'),move_timeouts=metrics.get('execution_metrics',{}).get('move_timeouts'),look_timeouts=metrics.get('execution_metrics',{}).get('look_timeouts'),
        contacts_received=summary['counts'].get('contacts',0),contact_messages=summary['counts'].get('contact_messages',0),
        contact_validation='VERIFIED' if summary['counts'].get('contacts',0)>0 else 'NOT VERIFIED: contact topic supplied no messages',
        health=metrics.get('healthy'),last_fault=metrics.get('last_fault'),trusted_portals_peak_at_decisions=trusted,
        multi_portal_validation='VERIFIED' if sum(counts.values())>=2 else 'NOT VERIFIED: fewer than two recorded trusted physical portal crossings',
        seed_controlled=summary.get('gazebo_random_seed_controlled',False))


def compare(root):
    result={mode:analyze(root/mode) for mode in ('baseline','racer_route_v1')}
    configs=[];manifests=[]
    import yaml
    for mode in result:
        lines=(root/mode/'launcher.log').read_text().splitlines();line=next(l for l in lines if l.startswith('Config: '))
        configs.append(yaml.safe_load(Path(line[len('Config: '):]).read_text()))
        manifests.append(json.loads((root/mode/'manifest.json').read_text()))
    differences={k:[configs[0].get(k),configs[1].get(k)] for k in set(configs[0])|set(configs[1]) if configs[0].get(k)!=configs[1].get(k)}
    source_diff=[k for k in set(manifests[0]['source_hashes'])|set(manifests[1]['source_hashes']) if manifests[0]['source_hashes'].get(k)!=manifests[1]['source_hashes'].get(k)]
    result['comparison_controls']=dict(config_differences=differences,installed_source_differences=source_diff,
        caveat='single uncontrolled-seed runs; no causal improvement or physical region-route effectiveness claim without crossings',
        physical_crossing_evidence='max persistent passed_count per trusted physical portal in captured statuses and decisions; never logical boundaries')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'log/racer_route_v1');a=p.parse_args()
    result=compare(a.root);out=a.root/'comparison.json';out.write_text(json.dumps(result,indent=2));print('Actual A/B evidence:',out)
    for mode in ('baseline','racer_route_v1'):
        r=result[mode];print(mode,'seconds=',round(r['actual_sim_s'],2),'m2/min=',round(r['thermal_coverage_per_min'],3),'m2/m=',round(r['thermal_coverage_per_meter'],3),'physical crossings=',r['recorded_physical_portal_passes'],r['multi_portal_validation'])
