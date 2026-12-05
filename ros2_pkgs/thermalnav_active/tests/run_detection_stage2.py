#!/usr/bin/env python3
"""Controlled zero/one-person Gazebo tests. Truth stays in sensor/evaluator files."""
import argparse,json,os,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]


def run(seconds,folder=None):
    folder=folder or ROOT/'log/detection_stage2';folder.mkdir(parents=True,exist_ok=True)
    original=ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world'
    worlds={}
    for count in (0,1):
        tree=ET.parse(original);world=tree.getroot().find('world');kept=0
        for model in list(world.findall('model')):
            if model.get('name','').startswith('person_'):
                if kept<count:
                    model.find('pose').text='3 -1.5 0 0 0 0';kept+=1
                else:world.remove(model)
        path=folder/('controlled_%d_person.world'%count);tree.write(path,encoding='unicode');worlds[count]=path
    results={}
    for name,count,shadow in [('zero_baseline',0,False),('zero_shadow',0,True),('single_shadow',1,True)]:
        output=folder/name
        if output.exists():raise RuntimeError(str(output)+' already exists; choose a new --output directory')
        env=os.environ.copy()
        env.update(SEARCH_BELIEF_ENABLED='true',DETECTION_SHADOW_ENABLED=str(shadow).lower(),
                   MOCK_SEARCH_SENSOR_CONFIG=str(ROOT/'ros2_pkgs/thermalnav_active/config/mock_search_sensor.yaml'),
                   NBV_PREFETCH_ENABLED='false')
        print('START',name,flush=True)
        command=[sys.executable,str(ROOT/'ros2_pkgs/thermalnav_active/tests/validate_scout_pipeline.py'),
                 '--no-vlm','--scene','teaching_building','--spawn','0,-1.5,0','--seconds',str(seconds),
                 '--world',str(worlds[count]),'--output',str(output)]
        process=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if process.returncode:
            print(process.stdout[-4000:]);raise RuntimeError(name+' failed')
        summary=json.loads((output/'summary.json').read_text());search=summary['metrics']['search_belief']
        evaluations=[json.loads(line) for line in (output/'mock_sensor_evaluation.jsonl').read_text().splitlines()]
        decisions=[json.loads(line) for line in (output/'actions.decisions.jsonl').read_text().splitlines()]
        shadows=[d['planner']['detection_shadow'] for d in decisions if d['planner'].get('detection_shadow',{}).get('state')=='READY']
        checks=dict(duration=summary['checks']['duration_completed'],shadow_only=search['shadow_mode'],
                    negative_updates=search['negative_updates']>0,executed_views=search['executed_views']>0,
                    simulated_source=search['mock_enabled'],no_belief_error=search['error']=='',
                    sensor_events=bool(evaluations),ranking=bool(shadows) if shadow else not shadows,
                    no_vlm=summary['checks']['vlm_removed'])
        if count==0:checks['no_false_positive']=all(v.get('status')!='detected' for v in evaluations)
        else:checks['positive_event']=any(v.get('status')=='detected' for v in evaluations)
        result=dict(checks=checks,search=search,sensor_last=evaluations[-1] if evaluations else None,
                    sensor_event_counts={state:sum(v.get('status')==state for v in evaluations) for state in ('detected','valid_no_detection','error','dropped')},
                    false_negative_events=sum(v.get('missed',0) for v in evaluations),
                    ranking_samples=len(shadows),ranking_endpoint_top_changes=sum(v['endpoint_top_changed'] for v in shadows),
                    ranking_path_top_changes=sum(v['path_top_changed'] for v in shadows),
                    ranking_path_vs_endpoint_changes=sum(v['path_vs_endpoint_top_changed'] for v in shadows),
                    shadow_wall_ms_p50_p95=np.percentile([v['wall_ms'] for v in shadows],[50,95]).tolist() if shadows else [],
                    planning_ms=[v['async_result'].get('solver_wall_ms') for v in summary['planning_samples'] if v.get('async_result',{}).get('solver_wall_ms')],
                    control=summary['metrics'].get('latency_percentiles_ms',{}).get('periods_wall',{}).get('control'),
                    control_callback=summary['metrics'].get('latency_percentiles_ms',{}).get('callbacks',{}).get('control'),
                    nav_failures=summary['metrics']['nav_failures'],move_completed=summary['metrics']['move_completed'],
                    actual_sim_seconds=summary['actual_sim_seconds'])
        results[name]=result;(folder/'gazebo.json').write_text(json.dumps(results,indent=2))
        print('DONE',name,json.dumps({k:result[k] for k in ('checks','sensor_event_counts','ranking_samples','nav_failures','control')}),flush=True)
        if not all(checks.values()):raise AssertionError((name,checks))
    return results
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=60.);parser.add_argument('--output',type=Path);args=parser.parse_args();run(args.seconds,args.output)
