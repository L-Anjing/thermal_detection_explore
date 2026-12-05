#!/usr/bin/env python3
"""Same-score scheduler replay on captured real geometry; no executed A/B claim."""
import argparse,copy,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from footprint_collision import FootprintGrid,RectFootprint
from target_aware import TargetAwareNBV
from nbv_planner import NBVViewpoint
from coverage_route import physical
from test_target_aware import config
import yaml
ROOT=Path(__file__).resolve().parents[3]


def replay(source):
    rows=[json.loads(l) for l in (source/'actions.decisions.jsonl').open()]
    rows=[r for r in rows if r.get('eligible_candidates')]
    results=[]
    robot=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())['robot']
    for file in sorted(source.glob('frame_*.npz')):
        f=np.load(file);stamp=float(f['stamp']);row=min(rows,key=lambda r:abs(r['stamp']-stamp))
        g=FootprintGrid(float(f['resolution']),len(f['occ']),floor=0.);g.origin=float(f['origin'][0])
        g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.));g.covered[:]=f['planner_covered']
        g.footprint=RectFootprint(robot);memory=row['planner']['room_memory'];variants={}
        initial=(g.log.copy(),g.covered.copy())
        for mode in ('baseline','racer_route_v1'):
            p=TargetAwareNBV(dict(config(),thermal_centric_mode='v1_b',region_route_mode=mode,
                region_by_region_enabled=True),clock=lambda:stamp,speed=1.2,yaw_rate=1.5)
            m=p.room_manager;m.grid=g;m.topology.labels=f['labels'].copy()
            m.topology.portals=copy.deepcopy(memory['portals'])
            m.topology.rooms={int(r['room_id'][1:]):copy.deepcopy(r) for r in memory['rooms']}
            # Snapshot labels are authoritative when nearest status belongs to a
            # slightly later update; disclose time skew in every replay row.
            for key in map(int,np.unique(f['labels'][f['labels']>0])):
                m.topology.rooms.setdefault(key,dict(room_id=f'T{key:04d}',area_m2=float(np.sum(f['labels']==key)*g.res**2)))
            m.memory={k:dict(r,status=memory['region_status'].get(f'T{k:04d}','UNEXPLORED'),
                valid_observations=r.get('valid_observations',0),actual_new_m2=r.get('actual_new_m2',0.),frontier_ids=r.get('frontier_ids',[])) for k,r in m.topology.rooms.items()}
            m.physical_region=m.topology.at(g.cell(row['pose']));pool=[];safe=g.safe(p.rotation_radius)
            for old in row['eligible_candidates'][:40]:
                c=tuple(old['cell']);path=p.plan_path(g,g.cell(row['pose']),c,safe)
                if not path or not g.footprint.route_free(g,path,row['pose'],old['yaw']):continue
                v=NBVViewpoint(c,old['yaw'],set(),path,old['action']);v.utility=old['score'];v.components=copy.deepcopy(old)
                v._visibility=(set(),set());pool.append(v)
            start=time.perf_counter()
            if m.coverage_route:m.coverage_route.bind(p,g,row['pose'])
            chosen=m.choose(pool) if pool else None
            variants[mode]=dict(selected_cell=list(chosen.cell) if chosen else None,
                selected_region=m.topology.at(chosen.cell) if chosen else None,eligible=len(pool),
                scheduler_ms=(time.perf_counter()-start)*1000,
                route=m.coverage_route.diagnostic() if m.coverage_route else None)
            np.testing.assert_array_equal(g.log,initial[0]);np.testing.assert_array_equal(g.covered,initial[1])
        results.append(dict(snapshot=str(file),stamp=stamp,decision_stamp=row['stamp'],time_skew_s=row['stamp']-stamp,
            trusted_portals=sum(physical(p) for p in memory['portals']),variants=variants))
    return dict(method='same recorded V1-B scores; canonical safe paths recomputed on captured BEV; nearest decision graph; first 40 recorded candidates; no executed trajectory or coverage counterfactual',frames=results)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    result=replay(args.source);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2))
    print('Offline replay:',len(result['frames']),'real map frames; evidence:',args.output)
