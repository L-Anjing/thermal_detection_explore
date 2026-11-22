"""Session idle limit and measured metrics; never declare all-person completion."""
import argparse,json,math,time
from pathlib import Path
from console_events import number,safe_text


def atomic(path,data):
    if not path:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False));temp.replace(p)


class SessionMetrics:
    def __init__(self,idle_seconds=10.,clock=time.monotonic):
        if not math.isfinite(idle_seconds) or idle_seconds<0:raise ValueError('idle seconds must be finite and nonnegative')
        self.limit=idle_seconds;self.clock=clock;self.first=None;self.last=None;self.start_wall=None;self.start_sim=None;self.sim=None
        self.idle_since=None;self.max_idle=0.;self.armed=False;self.outcomes={};self.requests={};self.responses={};self.cache_hits=0;self.last_command=-math.inf;self.trigger=None

    def command(self,vx,vy,wz):
        if max(abs(vx),abs(vy),abs(wz))>1e-4:self.last_command=self.clock();self.idle_since=None

    def event(self,e):
        key=e.get('request_id');kind=e.get('event')
        if kind=='request_start' and key:self.requests[key]=e
        elif kind in ('response_valid','response_error') and key:self.responses[key]=e
        elif kind=='cache_hit':self.cache_hits+=1

    def update(self,s,sim=None):
        now=self.clock()
        if self.first is None:self.first={k:s.get(k,0.) for k in ('visual_coverage_m2','travel_m')};self.start_wall=now;self.start_sim=sim
        self.last=s;self.sim=sim
        r=s.get('action_outcome',{})
        if r.get('id') is not None and 'success' in r:self.outcomes[str(r['id'])]=r
        nbv=s.get('nbv',{});state=nbv.get('state','')
        # Startup waits and explicit user pause are not exploration completion.
        self.armed|=bool(s.get('action_id',0)>0 or (s.get('scan_frames',0)>0 and s.get('valid_pair_stamp',-1)>0 and state in ('STALLED','COOLDOWN','COMPLETE_LOCAL','VALUE_SATURATED')))
        idle=bool(self.armed and (s.get('enabled') or not s.get('healthy',True)) and s.get('state')=='IDLE' and not s.get('active_goal') and now-self.last_command>=.5)
        if not idle:self.idle_since=None
        else:
            if self.idle_since is None:self.idle_since=now
            self.max_idle=max(self.max_idle,now-self.idle_since)
            if self.limit and now-self.idle_since>=self.limit and not self.trigger:
                category='safety_or_execution_stop' if ('footprint' in nbv.get('reason','') or not s.get('healthy',True)) else 'local_exhausted' if state=='COMPLETE_LOCAL' else 'no_action_limit'
                self.trigger=dict(category=category,idle_wall_seconds=now-self.idle_since,planner_state=state,reason=nbv.get('reason') or s.get('diagnostic'),building_search_complete=False)
        return self.trigger

    def snapshot(self):
        if self.first is None:return dict(status='NO_STATUS',requests=self.requests,responses=self.responses)
        end=self.last;area=max(0.,end.get('visual_coverage_m2',0.)-self.first.get('visual_coverage_m2',0.));distance=max(0.,end.get('travel_m',0.)-self.first.get('travel_m',0.))
        elapsed=max(0.,self.clock()-self.start_wall);sim=None if self.sim is None or self.start_sim is None else max(0.,self.sim-self.start_sim)
        tokens=sum(e.get('usage',{}).get('total_tokens',0) for e in self.responses.values());unknown=sum(not self.responses.get(k,{}).get('usage') for k in self.requests)
        return dict(status='RECORDED',wall_seconds=elapsed,sim_seconds=sim,new_observed_proxy_m2=area,travel_m=distance,m2_per_wall_min=area*60/elapsed if elapsed else None,m2_per_sim_min=area*60/sim if sim else None,m2_per_m=area/distance if distance>.001 else None,
            started={a:end.get(a,0) for a in ('MOVE','LOOK')},completed={'MOVE':end.get('move_completed',0),'LOOK':end.get('look_completed',0)},outcomes=self.outcomes,open_action=None if end.get('state')=='IDLE' else dict(id=end.get('action_id'),action=end.get('state'),phase=end.get('navigation_phase')),
            max_idle_wall_seconds=self.max_idle,trigger=self.trigger,last_fault=end.get('last_fault'),planner_state=end.get('nbv',{}).get('state'),planner_reason=end.get('nbv',{}).get('reason'),
            requests=self.requests,responses=self.responses,vlm_requests=len(self.requests),vlm_cache_hits=self.cache_hits,vlm_valid=sum(e.get('event')=='response_valid' for e in self.responses.values()),vlm_errors=sum(e.get('event')=='response_error' for e in self.responses.values()),vlm_tokens_known=tokens,vlm_usage_unknown_requests=unknown,
            region_switches=end.get('nbv',{}).get('room_memory',{}).get('room_switches'),search_reentries=end.get('nbv',{}).get('room_memory',{}).get('search_reentries'),
            region_event_vlm=end.get('nbv',{}).get('room_memory',{}).get('event_vlm',{}),
            completed_regions=end.get('nbv',{}).get('room_memory',{}).get('completed_regions'),building_search_complete=False)


def report(path,reason,actions=None,action_offset=0):
    p=Path(path);d=json.loads(p.read_text()) if p.exists() else {'status':'NO_STATUS'}
    outcomes=dict(d.get('outcomes',{}))
    if actions and Path(actions).exists():
        with Path(actions).open() as stream:
            stream.seek(action_offset)
            for line in stream:
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('id') is not None and 'success' in r:outcomes[str(r['id'])]=r
    print('\n========== ThermalNav Session ==========')
    print('结束原因:',safe_text(d.get('trigger') or reason,500))
    if d.get('status')!='RECORDED':print('未收到有效探索状态；关键指标 NOT RECORDED')
    else:
        print('时长: wall='+number(d.get('wall_seconds'),'s')+' / sim='+number(d.get('sim_seconds'),'s'))
        print('实际新增观察代理覆盖: '+number(d.get('new_observed_proxy_m2'),'m²')+'；路程: '+number(d.get('travel_m'),'m'))
        print('效率: '+number(d.get('m2_per_wall_min'),'m²/wall-min')+' / '+number(d.get('m2_per_sim_min'),'m²/sim-min')+' / '+number(d.get('m2_per_m'),'m²/m'))
        for action in ('MOVE','LOOK'):
            rows=[r for r in outcomes.values() if r.get('action')==action and not r.get('censored')]
            cancelled=sum(not r.get('success') and (r.get('kind')=='invalidated' or 'invalidated' in r.get('reason','')) for r in rows)
            success=sum(bool(r.get('success')) for r in rows)
            print(f"{action}: 发起={d['started'].get(action,0)} 完成={d['completed'].get(action,0)}；已记录结束={len(rows)} 成功={success} 信息取消={cancelled} 失败={len(rows)-success-cancelled} 结束动作成功率={number(success/len(rows)*100,'%') if rows else '?'}")
        print('未结束动作:',safe_text(d.get('open_action')))
        print('最长无动作: '+number(d.get('max_idle_wall_seconds'),'s')+'；区域切换/搜索回访: '+str(d.get('region_switches'))+'/'+str(d.get('search_reentries')))
        print(f"VLM: 请求={d.get('vlm_requests',0)} 缓存={d.get('vlm_cache_hits',0)} 输出有效={d.get('vlm_valid',0)} 错误={d.get('vlm_errors',0)} 已知token={d.get('vlm_tokens_known',0)} 用量未知请求={d.get('vlm_usage_unknown_requests',0)}")
        event=d.get('region_event_vlm',{})
        if event and event.get('enabled') is not False:
            print(f"Event VLM ({event.get('backend','?')}): 请求={event.get('requests',0)} 有效={event.get('valid',0)} 过期={event.get('stale',0)} 超时={event.get('timeouts',0)} 平均耗时={number(event.get('mean_latency_s'),'s')}；完成区域={d.get('completed_regions',0)}")
        print('最后规划状态:',safe_text(d.get('planner_state')),'；原因:',safe_text(d.get('planner_reason')))
        if d.get('last_fault'):print('历史/最后故障（不等于当前仍故障）:',safe_text(d['last_fault']))
        print('全建筑人员搜索完成: UNKNOWN；自动退出不代表任务完成。安全违规未独立评估。')
    print('========================================',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--reason',default='process_exit');p.add_argument('--actions');p.add_argument('--action-offset',type=int,default=0);a=p.parse_args();report(a.report,a.reason,a.actions,a.action_offset)
