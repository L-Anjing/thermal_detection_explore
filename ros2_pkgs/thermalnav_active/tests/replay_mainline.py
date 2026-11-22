#!/usr/bin/env python3
"""Compare the maintained planner on real frozen inputs, no API or fake gain."""
import argparse,json,sys
from pathlib import Path
import numpy as np,yaml
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.scripts.resolve()))
from active_core import Grid
from intent_exploration import IntentNBV
root=Path(__file__).resolve().parents[3];cfg=yaml.safe_load(a.config.read_text());clock=[0.];planner=IntentNBV(cfg,clock=lambda:clock[0]);rows=[]
for folder in sorted((root/'log/spatial_visual_v32/dataset').glob('frame_*')):
 if not (folder/'sensor.json').exists():continue
 m=json.loads((folder/'sensor.json').read_text());d=np.load(folder/'snapshot.npz');g=Grid(m['resolution'],m['size']);g.origin=m['origin'];g.log[d['occ']==0]=-3.;g.log[d['occ']==100]=3.;g.covered[:]=d['covered'];g.ground.normal=d['normal'];g.ground.offset=float(d['offset']);g.ground.ready=True;g.last_scan=m['scan_stamp'];g.frames=1;clock[0]=m['stamp']
 v=m['view'];views=[(np.array(v[0]),np.array(v[1]),np.array(v[2]),v[3],v[4])];before=(g.log.copy(),g.covered.copy());selected=planner.plan(g,d['pose'],views)
 assert np.array_equal(before[0],g.log) and np.array_equal(before[1],g.covered)
 def compact(v):return None if v is None else dict(cell=list(v.cell),yaw=v.yaw,action=v.action,path=[list(c) for c in v.path],utility=v.utility,gain_m2=v.components['expected_gain_m2'],time_s=v.components['time_seconds'],intent=v.components.get('region_intent'))
 rows.append(dict(sample=folder.name,state=planner.state,selected=compact(selected),candidates=[compact(v) for v in planner.candidates]))
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,ensure_ascii=False));print('Frozen real-map samples:',len(rows))
