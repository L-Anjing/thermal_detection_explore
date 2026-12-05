#!/usr/bin/env python3
"""Frozen real 2D inputs + explicitly synthetic 3D hypotheses: shadow invariance.

3D synthetic data tests interface invariance, not simulator or sensing accuracy.
"""
import argparse,json,pickle,sys,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'ros2_pkgs/thermalnav_active/scripts'),str(Path(__file__).parent)]
from profile_nbv_core import fixture
from hybrid_world import native,StructuredBelief,Journal
from async_nbv import capture,solve


def record(v):return None if v is None else dict(cell=list(v.cell),yaw=v.yaw,action=v.action,path=[list(x) for x in v.path],utility=v.utility)

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'log/thermal_centric_v1/nbv_v1_b_final');p.add_argument('--output',type=Path,required=True);a=p.parse_args();files=sorted(a.source.glob('frame_*.npz'))
    if not files:raise SystemExit('NOT RUN: frozen input directory contains no frames')
    rows=[]
    with tempfile.TemporaryDirectory(prefix='thermalnav_hybrid_replay_') as folder:
        for i,file in enumerate(files):
            base,g,pose,views=fixture(file,'cpp',4);goal=base.plan(g,pose,views,radius=g.footprint.inscribed)
            expected=dict(selected=record(goal),candidates=[record(v) for v in base.candidates]);arrays={k:getattr(g,k).copy() for k in ('log','covered')};safe=g.safe(g.footprint.inscribed).copy()
            planner,g2,pose,views=fixture(file,'cpp',4)
            belief=StructuredBelief({});belief.hyp=np.array([[pose[0]+2,pose[1],.95,.45,.4,1.7,0.],[pose[0]+2,pose[1],.3,1.7,.5,.35,0.]])
            belief.mass=np.array([.2,.2]);belief.absent=.5;belief.unallocated=.1;belief.C=np.zeros(2);belief.E=np.zeros(2)
            world=native().World3D(.1,4);g2.hybrid_snapshot=Journal(Path(folder)/str(i)).write(world,belief,world.delta())
            planner.cfg['hybrid_world']=dict(enabled=True,shadow=True,shadow_mode=True)
            envelope=capture(planner,g2,pose,views,'exploration',g2.footprint.inscribed,g2.last_scan,packed=True)
            packed=pickle.loads(envelope['packed_snapshot'])
            assert set(packed['grid'].hybrid_snapshot)=={'directory','index','version','resolution','history'}
            assert not any(k in packed['cfg'] for k in ('ground_truth','target_count','human_poses'))
            # Exercise the actual packed asynchronous worker path, not only a
            # direct planner call. Native map is reconstructed from deltas.
            output=solve(envelope)
            assert record(output['candidate'])==expected['selected']
            assert [record(v) for v in output['candidates']]==expected['candidates']
            assert output['details']['hybrid_shadow']['state']=='READY'
            # solve returns serialized planner/result; a direct repeat also
            # exposes all candidate scores and maps for exact comparison.
            selected=planner.plan(g2,pose,views,radius=g2.footprint.inscribed)
            actual=dict(selected=record(selected),candidates=[record(v) for v in planner.candidates]);assert actual==expected
            for k,v in arrays.items():np.testing.assert_array_equal(v,getattr(g2,k))
            np.testing.assert_array_equal(safe,g2.safe(g2.footprint.inscribed));np.testing.assert_array_equal(g2.hybrid_snapshot['history'],[])
            shadow=planner.details['hybrid_shadow'];assert shadow['state']=='READY'
            rows.append(dict(frame=file.name,selected=actual['selected'],candidates=len(planner.candidates),state=shadow['state'],shadow_wall_ms=shadow['wall_ms'],async_solve_completed=output is not None,inputs='real_frozen_2d_plus_synthetic_3d'))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2));print('PASS:',len(rows),'frozen frames; exact selected goal / candidate utility / path / navigation arrays; packed 3D snapshot; shadow only')

if __name__=='__main__':main()
