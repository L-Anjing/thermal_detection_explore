#!/usr/bin/env python3
"""Repeat the exact historical raster safety check; no inferred point provenance."""
import json,math,sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid

ROOT=Path(__file__).resolve().parents[3]

def analyze(folder):
    rows=[json.loads(x) for x in (folder/'optimized_actions.commands.jsonl').read_text().splitlines()]
    s=np.load(folder/'optimized_actions.commands.room_map.npz');origin=float(s['origin']);res=rows[0]['resolution']
    first=next(x for x in rows if x['stamp']>260. and not x['verified_safe'])
    before=next(x for x in reversed(rows) if x['stamp']<first['stamp'] and x['verified_safe'])
    r=math.ceil(first['radius']/res);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1));center=first['center'];triggers=[]
    for dy,dx in np.argwhere(kernel)-r:
        occ=first['occupancy'][center+dy][center+dx]
        if occ==0:continue
        cell=(first['cell'][0]+int(dx),first['cell'][1]+int(dy));changes=[]
        for row in rows:
            x=cell[0]-row['cell'][0]+row['center'];y=cell[1]-row['cell'][1]+row['center']
            if 0<=y<len(row['occupancy']) and 0<=x<len(row['occupancy']):
                value=row['occupancy'][y][x]
                if not changes or changes[-1]['value']!=value:changes.append(dict(command_stamp=row['stamp'],scan_stamp=row['scan_stamp'],value=value))
        bounds=[origin+cell[0]*res,origin+cell[1]*res,origin+(cell[0]+1)*res,origin+(cell[1]+1)*res]
        distance=lambda p:math.hypot(max(bounds[0]-p[0],0.,p[0]-bounds[2]),max(bounds[1]-p[1],0.,p[1]-bounds[3]))
        triggers.append(dict(cell=cell,world_center=[origin+(x+.5)*res for x in cell],bounds=bounds,occupancy=occ,offset=[int(dx),int(dy)],window_observed_changes=changes,continuous_circle_to_cell_gap=distance(first['pose'])-first['radius'],continuous_rotation_circle_to_cell_gap=distance(first['pose'])-.4))
    checked=[]
    for row in [before,first]:
        w=np.array(row['occupancy']);g=Grid(res,len(w));g.log[w==0]=-3.;g.log[w==100]=3.
        checked.append(dict(command=row,replayed_safe=bool(g.safe(row['radius'])[center,center])))
    actions=[json.loads(x) for x in (folder/'optimized_actions.jsonl').read_text().splitlines()]
    trace=[json.loads(x) for x in (folder/'optimized_actions.execution.jsonl').read_text().splitlines()]
    return dict(grid_origin=origin,resolution=res,kernel=kernel.tolist(),checks=checked,triggers=triggers,
                actions=[a for a in actions if a.get('sim_stamp',-1)>=first['stamp']-40 and a.get('sim_stamp',1e9)<=first['stamp']+20],
                execution_20s=[a for a in trace if abs(a['stamp']-first['stamp'])<=20],
                commands_20s=[a for a in rows if abs(a['stamp']-first['stamp'])<=20],
                limits=['Window shows occupancy=100 before stop; exact first hit/log odds, raw points, ground labels and historical TF were not retained.','Circular raster inflation is the implemented policy, not the articulated physical collision polygon. Positive continuous gap alone does not authorize shrinking the raster protection.'])

if __name__=='__main__':
    result=analyze(ROOT/'log/exploration_value_v35');out=ROOT/'log/footprint_v351';out.mkdir(exist_ok=True)
    (out/'historical_replay.json').write_text(json.dumps(result));print('Historical raster replay:',[(r['command']['stamp'],r['replayed_safe']) for r in result['checks']]);print('Trigger:',result['triggers'])
