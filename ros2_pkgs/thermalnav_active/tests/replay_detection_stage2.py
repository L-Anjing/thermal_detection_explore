#!/usr/bin/env python3
"""Fixed-map model checks and existing-candidate decision A/B, no simulator GT in NBV."""
import copy,json,pickle,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'ros2_pkgs/thermalnav_active/scripts'),str(Path(__file__).parent)]
from profile_nbv_core import fixture
from search_belief import SearchBeliefMap
from mock_search_sensor import MockSearchSensor
from test_search_belief import fixture as sensor_fixture
from async_nbv import capture


def compact(v):return None if v is None else (v.cell,v.yaw,v.action,v.path,v.utility)

def run():
    rows=[]
    for file in sorted((ROOT/'log/thermal_centric_v1/nbv_v1_b_final').glob('frame_*.npz')):
        for repetition in range(2):
            selected={};candidates={};metrics={}
            for enabled in ((False,True) if repetition==0 else (True,False)):
                p,g,pose,views=fixture(file,'cpp',4)
                p.cfg['detection_shadow']=dict(enabled=enabled,shadow_mode=True)
                search=SearchBeliefMap(p.cfg.get('search_belief',{}));search.sync(g)
                # No truth used: controlled spatial posterior supplied as a map
                # fixture to make belief-dependent ranking differences inspectable.
                yy,xx=np.indices(g.log.shape);search.belief[:]=.02+.16*(xx<g.size//2)
                g.detection_search=search.snapshot(g);g.detection_search['stamp']=g.last_scan
                occ=g.log.copy();coverage=g.covered.copy();belief=g.detection_search['belief'].copy()
                start=time.perf_counter();cpu=time.process_time();v=p.plan(g,pose,views,radius=g.footprint.inscribed)
                metrics[enabled]=dict(wall_ms=(time.perf_counter()-start)*1000,cpu_ms=(time.process_time()-cpu)*1000,
                                      shadow=p.details.get('detection_shadow'))
                selected[enabled]=compact(v);candidates[enabled]=[(q.cell,q.yaw,q.utility,q.path) for q in p.candidates]
                assert np.array_equal(g.log,occ) and np.array_equal(g.covered,coverage) and np.array_equal(g.detection_search['belief'],belief)
                if enabled:
                    assert p.details['detection_shadow']['state']=='READY',p.details['detection_shadow']
                    envelope=capture(p,g,pose,views,'exploration',g.footprint.inscribed,g.last_scan,packed=True)
                    payload=pickle.loads(envelope['packed_snapshot'])
                    assert set(payload['grid'].detection_search)=={'belief','geometry','viewpoints','stamp'}
                    for forbidden in ('mock_search_sensor_config','mock_world_file','ground_truth','miss_rate','failure_rate','target_center_height_m'):
                        assert forbidden not in payload['cfg']
            assert selected[False]==selected[True] and candidates[False]==candidates[True],file
            rows.append(dict(frame=file.name,repetition=repetition,off=metrics[False],on=metrics[True],identical_selected_and_candidates=True))
    assert rows
    sensitivity=[];g,_,o,R,K=sensor_fixture();poses=[o+np.array([0.,i*.8,0.]) for i in range(6)]
    sensor=MockSearchSensor(dict(seed=19,p_base=.4,position_noise_m=.2),[[3.,1.5,.9]])
    packets=[sensor.observe(g,q,R,K,320,180,10.+i,'thermal_optical') for i,q in enumerate(poses)]
    for pd in (.2,.4,.8):
        search=SearchBeliefMap(dict(mock_enabled=True,execution_tracking=True,model='constant',p_base=pd))
        for i,(q,packet) in enumerate(zip(poses,packets)):
            search.observe(g,q,R,K,320,180,10.+i,'thermal_optical')
            search.detection(g,packet,10.01+i,mock=True)
        mask=search.executed_evidence>0
        sensitivity.append(dict(robot_p_base=pd,sensor_p_base=.4,model_matched=pd==.4,
                                mean_belief_executed=float(search.belief[mask].mean()),negative_updates=search.negative_updates,
                                outcomes=dict(search.outcomes),posterior_min=float(search.belief.min())))
    assert sensitivity[0]['mean_belief_executed']>sensitivity[1]['mean_belief_executed']>sensitivity[2]['mean_belief_executed']
    # Independent sensor-model distance experiment with a fixed seed.
    detection_rates={}
    for model in ('constant','distance_decay'):
        values=[]
        for distance in (2.,5.):
            sensor=MockSearchSensor(dict(seed=31,p_base=.8,model=model,decay_length_m=3.,position_noise_m=0.),[[distance,0.,.9]])
            hits=sum(sensor.observe(g,o,R,K,320,180,float(i),'thermal_optical')['status']=='detected' for i in range(400))
            values.append(hits/400)
        detection_rates[model]=values
    result=dict(frozen_ab=rows,model_mismatch=sensitivity,sensor_detection_rates_at_2m_5m=detection_rates,
                truth_isolation='sensor private state never serialized; planner carries belief/geometry/executed camera history only',
                positive_update='explicit detected status; synthetic centroids not fused',
                shadow_wall_ms_p50_p95=np.percentile([x['on']['shadow']['wall_ms'] for x in rows],[50,95]).tolist(),
                off_wall_ms_p50_p95=np.percentile([x['off']['wall_ms'] for x in rows],[50,95]).tolist(),
                on_wall_ms_p50_p95=np.percentile([x['on']['wall_ms'] for x in rows],[50,95]).tolist(),
                off_cpu_ms_p50_p95=np.percentile([x['off']['cpu_ms'] for x in rows],[50,95]).tolist(),
                on_cpu_ms_p50_p95=np.percentile([x['on']['cpu_ms'] for x in rows],[50,95]).tolist())
    output=ROOT/'log/detection_stage2/replay.json';output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='frozen_ab'},indent=2))
if __name__=='__main__':run()
