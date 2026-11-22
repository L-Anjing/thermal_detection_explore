"""Offline audit of recorded actions; no ROS subscriptions or scene inputs."""
import json
import math
from pathlib import Path
import cv2
import numpy as np


def audit_run_metrics(folder, metrics):
    folder=Path(folder)
    def read(name):
        p=folder/name
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    decisions=read('actions.decisions.jsonl')
    targets=read('targets.jsonl')
    commands=[r['data'] for r in read('telemetry.jsonl') if r['topic']=='command' and r['data'].get('moving')]
    violations=0
    for command in commands:
        occ=np.array(command['occupancy']);center=int(command['center'])
        radius=math.ceil(command['radius']/command['resolution'])
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)).astype(bool)
        patch=occ[center-radius:center+radius+1,center-radius:center+radius+1]
        violations+=int(patch.shape!=kernel.shape or np.any(patch[kernel]!=0))
    inspections=[]
    for decision in decisions:
        selected=decision['planner'].get('selected',{})
        if selected.get('inspection_gain',0.)<.04:continue
        inspections.append(dict(stamp=decision['stamp'],cell=selected['cell'],yaw=selected['yaw'],
            geometry_best_cell=selected.get('geometry_best_cell'),geometry_best_yaw=selected.get('geometry_best_yaw'),
            changed_rank=selected.get('selection_changed_by_inspection',False),
            exploration_contribution=selected.get('weighted_gain',0.),inspection_contribution=selected.get('weighted_inspection_gain',0.)))
    traces=read('actions.execution.jsonl');evidence=[]
    for planned in inspections:
        begin=next((t for t in traces if t['event']=='begin' and abs(t['stamp']-planned['stamp'])<.2),None)
        if not begin:continue
        finish=next((t for t in traces if t['id']==begin['id'] and t['event'] in ('finish','cancel')),None)
        stop=finish['stamp'] if finish else max((r['stamp'] for r in targets),default=begin['stamp'])
        previous=[r for r in targets if r['stamp']<=begin['stamp']]
        after=[r for r in targets if r['stamp']<=stop]
        counts=lambda r:{t['target_id']:t['inspection_count'] for t in r.get('targets',[])}
        a=counts(previous[-1]) if previous else {};b=counts(after[-1]) if after else {}
        evidence.append(dict(action_id=begin['id'],start=begin['stamp'],stop=stop,censored=finish is None,
            new_target_views=sum(max(0,n-a.get(k,0)) for k,n in b.items())))
    metrics.update(inspection_actions_started=len(inspections),
        changed_same_candidate_rank_decisions=sum(r['changed_rank'] for r in inspections),
        planned_inspection_contribution_sum=sum(r['inspection_contribution'] for r in inspections),
        inspection_execution_evidence=evidence,
        actual_new_views_during_inspection_including_censored=sum(r['new_target_views'] for r in evidence),
        unsafe_command_evidence=violations,command_moving_snapshots_audited=len(commands),
        safety_audit='ellipse footprint recomputed from each moving command same-time occupancy snapshot',
        inspection_decisions=inspections)
    (folder/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    return metrics
