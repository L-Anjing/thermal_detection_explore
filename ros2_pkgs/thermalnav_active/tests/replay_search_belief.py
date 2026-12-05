#!/usr/bin/env python3
"""Deterministic captured-camera replay + frozen mainline NBV OFF/shadow A/B.

No detector outcomes are inferred from historical hot-spot candidates. A separate
explicit mock negative tests the wire semantics in unit tests, not this replay.
"""
import json,sys,time,copy,tracemalloc
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'ros2_pkgs/thermalnav_active/scripts'),str(Path(__file__).parent),str(ROOT/'build/thermalnav_active')]
from active_core import Grid
from search_belief import SearchBeliefMap
from profile_nbv_core import fixture


def compact(v):
    return None if v is None else (v.cell,v.yaw,v.action,v.path,v.utility)


def run():
    search=SearchBeliefMap({});rows=[];wall=[];cpu=[]
    frames=sorted((ROOT/'log/spatial_visual_v32/dataset').glob('frame_*/sensor.json'))
    if not frames:raise RuntimeError('historical camera dataset missing; replay NOT RUN')
    tracemalloc.start();initial,_=tracemalloc.get_traced_memory()
    for path in frames:
        meta=json.loads(path.read_text());d=np.load(path.parent/'snapshot.npz')
        g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin'];g.log[:]=np.where(d['occ']==0,-3.,np.where(d['occ']==100,3.,0.))
        g.ground.normal=d['normal'];g.ground.offset=float(d['offset']);g.ground.ready=True
        c=meta['camera'];before=g.log.copy();start=time.perf_counter();cstart=time.process_time()
        accepted=search.observe(g,np.array(c['origin']),np.array(c['rotation']),np.array(c['K']),c['width'],c['height'],c['stamp'],'historical_optical')
        wall.append((time.perf_counter()-start)*1000);cpu.append((time.process_time()-cstart)*1000)
        assert np.array_equal(g.log,before)
        np.testing.assert_allclose(search.belief,search.prior)
        assert not search.observe(g,np.array(c['origin']),np.array(c['rotation']),np.array(c['K']),c['width'],c['height'],c['stamp']+.01,'historical_optical')
        rows.append(dict(frame=path.parent.name,accepted=accepted))
    current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    if not search.accepted:raise AssertionError('replay updated no cells')
    # Times for uninstrumented production updates, separate from tracemalloc pass.
    search=SearchBeliefMap({});wall=[];cpu=[]
    for path in frames:
        meta=json.loads(path.read_text());d=np.load(path.parent/'snapshot.npz');g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin'];g.log[:]=np.where(d['occ']==0,-3.,np.where(d['occ']==100,3.,0.));g.ground.normal=d['normal'];g.ground.offset=float(d['offset']);g.ground.ready=True;c=meta['camera']
        start=time.perf_counter();cstart=time.process_time()
        search.observe(g,np.array(c['origin']),np.array(c['rotation']),np.array(c['K']),c['width'],c['height'],c['stamp'],'historical_optical')
        wall.append((time.perf_counter()-start)*1000);cpu.append((time.process_time()-cstart)*1000)
    plans=[]
    for file in sorted((ROOT/'log/thermal_centric_v1/nbv_v1_b_final').glob('frame_*.npz')):
        off=[];on=[]
        for repetition in range(2):
            # Alternate order to reduce systematic cold/warm timing bias.
            order=(False,True) if repetition==0 else (True,False)
            selected={}
            for enabled in order:
                p,g,pose,views=fixture(file,'cpp',4);before=g.log.copy();covered=g.covered.copy()
                if enabled:
                    shadow=SearchBeliefMap({});yaw=pose[2];C=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
                    offset,R,K,w,h=views[0];shadow.observe(g,np.array([pose[0],pose[1],pose[3]])+C@offset,C@R,K,w,h,g.last_scan,'frozen_optical')
                    labels=p.room_manager.topology.labels;shadow.region_summary(g,labels)
                start=time.perf_counter();v=p.plan(g,pose,views,radius=g.footprint.inscribed);elapsed=(time.perf_counter()-start)*1000
                (on if enabled else off).append(elapsed);selected[enabled]=compact(v)
                assert np.array_equal(g.log,before) and np.array_equal(g.covered,covered)
            assert selected[False]==selected[True],(file,'NBV decision changed')
        plans.append(dict(frame=file.name,off_ms=off,shadow_ms=on,identical=True))
    if not plans:raise RuntimeError('NBV frozen dataset missing; regression NOT RUN')
    result=dict(camera_frames=len(rows),accepted=search.accepted,replay=rows,missing_detection_preserved=True,
                map_update_ms_p50_p95=np.percentile(wall,[50,95]).tolist(),map_cpu_ms_p50_p95=np.percentile(cpu,[50,95]).tolist(),
                layer_bytes=search.evidence.nbytes+search.belief.nbytes,
                instrumented_replay_peak_bytes=peak-initial,instrumented_replay_retained_bytes=current-initial,
                memory_scope='includes replay Grid and NPZ inputs, not isolated module RSS',
                nbv_ab=plans,nbv_off_ms_p50_p95=np.percentile([v for p in plans for v in p['off_ms']],[50,95]).tolist(),
                nbv_shadow_ms_p50_p95=np.percentile([v for p in plans for v in p['shadow_ms']],[50,95]).tolist())
    output=ROOT/'log/search_belief_stage1/replay.json';output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('replay','nbv_ab')},indent=2))

if __name__=='__main__':run()
