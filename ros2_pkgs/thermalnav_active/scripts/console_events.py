"""Bounded console summaries; no control, map writes or provider payload dumps."""
import argparse
import datetime
import math
import os
from pathlib import Path
import re
import sys
import time

PREFIX='[ThermalNav]'
MODES=('off','events','verbose')


def safe_text(value,limit=260):
    text=str(value)
    key=os.getenv('DASHSCOPE_API_KEY')
    if key:text=text.replace(key,'[redacted]')
    text=re.sub(r'sk-[A-Za-z0-9_.-]+','[redacted]',text)
    text=re.sub(r'(?i)Bearer\s+[^\s,;]+','Bearer [redacted]',text)
    text=re.sub(r'data:image/[^,]+,[A-Za-z0-9+/=]+','[image omitted]',text)
    text=''.join(c if c.isprintable() else ' ' for c in text)
    return text if len(text)<=limit else text[:limit-3]+'...'


def number(value,unit='',digits=2):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):return '?'
    return f'{value:.{digits}f}{unit}'


class ConsoleEvents:
    def __init__(self,mode=None,sink=None,clock=time.monotonic):
        self.mode=mode or os.getenv('THERMALNAV_CONSOLE','events')
        if self.mode not in MODES:raise ValueError('console mode: off|events|verbose')
        self.sink=sink or (lambda line:print(line,flush=True));self.clock=clock;self.last={}

    def emit(self,category,message,*,sim=None,key=None,interval=0.,verbose=False):
        if self.mode=='off' or (verbose and self.mode!='verbose'):return
        now=self.clock()
        if key is not None:
            previous=self.last.get(key)
            if previous is not None and now-previous<interval:return
            self.last[key]=now
            if len(self.last)>128:self.last.pop(next(iter(self.last)))
        stamp='t='+number(sim,'s',1) if sim is not None else datetime.datetime.now().strftime('%H:%M:%S')
        line=f'{PREFIX}[{safe_text(category,24)}][{stamp}] {safe_text(message,720)}'
        # Keep multi-process records small enough for a single pipe write.
        try:self.sink(line)
        except (BrokenPipeError,OSError):pass


class ExplorationConsole:
    """Observe existing published status. No inference of control decisions."""
    def __init__(self,events,interval=10.):
        self.events=events;self.interval=max(1.,float(interval));self.previous=None
        self.outcome_id=None;self.phase=None;self.last_progress=None;self.plan=None;self.waiting=None;self.semantic=None

    def update(self,s,sim=None):
        nbv=s.get('nbv',{});room=nbv.get('room_memory',{});selection=room.get('selection',{})
        semantic=s.get('semantic',{});region=room.get('physical_region') or room.get('active_room') or nbv.get('region_memory',{}).get('active_region')
        if self.previous is None:
            self.events.emit('START',f"策略={s.get('policy')} 语义模式={semantic.get('mode','geometry_only')}；面积为相机观察代理，不代表人员搜索完成",sim=sim)
        footprint=s.get('navigation_footprint')
        if footprint and footprint!=getattr(self,'footprint_config',None):
            self.footprint_config=footprint
            self.events.emit('FOOTPRINT',f"矩形含轮胎={number(footprint.get('length_m'),'m',3)}×{number(footprint.get('width_m'),'m',3)} 外扩={number(footprint.get('inflation_m'),'m',2)}；检查完整机身、旋转扫掠及制动",sim=sim)
        scan=s.get('initial_scan',{})
        token=(scan.get('state'),int(scan.get('cumulative_deg',0.)//90))
        if scan.get('enabled') and token!=getattr(self,'initial_scan_token',None):
            self.initial_scan_token=token
            self.events.emit('INITIAL_SCAN',f"{scan.get('state')} 累计={number(scan.get('cumulative_deg'),'deg',1)} 用时={number(scan.get('elapsed_s'),'s',1)} 新增={number(scan.get('coverage_gain_m2'),'m²')} 漂移={number(scan.get('max_drift_m'),'m',3)} 次数={scan.get('starts')} 原因={scan.get('reason')}",sim=sim)
        outcome=s.get('action_outcome',{})
        if 'success' in outcome and outcome.get('id') is not None and outcome.get('id')!=self.outcome_id:
            self.outcome_id=outcome['id'];kind='完成' if outcome.get('success') else '取消/失败'
            self.events.emit('RESULT',f"#{self.outcome_id} {outcome.get('action')} {kind} 原因={outcome.get('reason',outcome.get('kind'))} 实际新增={number(outcome.get('actual_gain_m2'),'m²')} 用时={number(outcome.get('sim_elapsed',outcome.get('elapsed')),'s')} 新帧={outcome.get('timing',{}).get('valid_new_frame','?')}",sim=sim)
        goal=s.get('active_goal');aid=s.get('action_id');state=s.get('state','IDLE')
        token=(aid,tuple(goal.get('xy',())) if goal else None)
        if goal and token!=self.plan:
            self.plan=token;c=nbv.get('selected',{})
            reason=selection.get('reason') or nbv.get('reason')
            target=selection.get('selected_region_id') or c.get('room_id') or c.get('region_id')
            source=selection.get('source') or ('geometry_semantic_fusion' if 'semantic_adjustment' in c else 'geometry')
            self.events.emit('PLAN',f"#{aid} {state} 当前区域={region} 目标区域={target} 意图={selection.get('intent',c.get('exploration_value',{}).get('mode','NBV'))} 来源={source} 候选={nbv.get('accepted_candidates','?')} 预测新增={number(c.get('expected_gain_m2'),'m²')} 路径={number(c.get('path_m'),'m')} 预计耗时={number(c.get('time_seconds'),'s')} 原因={reason}",sim=sim)
            if c.get('thermal_centric_mode') in ('v1_a','v1_b'):
                model=c.get('motion_time',{});look=c.get('exit_lookahead',{})
                self.events.emit('NBV',f"{c['thermal_centric_mode']} Thermal={number(c.get('thermal_gain_now_m2'),'m²')} Target={number(c.get('target_gain_m2_equivalent'),'eq.m²')} Future={number(c.get('future_thermal_value_m2_equivalent'),'eq.m²')} 时间={number(c.get('time_seconds'),'s')} 初始转角={number(model.get('initial_turn_rad'),'rad')} U={number(c.get('score'),digits=3)} 二步增益={number(look.get('bonus',0.),digits=3)}",sim=sim)
            if 'semantic_adjustment' in c:self.events.emit('FUSION',f"#{aid} 选中候选含语义调整={number(c['semantic_adjustment'])} 理由={c.get('semantic_reason')}；不代表与纯几何选择必然不同",sim=sim)
        phase=(aid,s.get('navigation_phase'),state)
        if phase!=self.phase:
            self.phase=phase
            self.events.emit('EXEC',f"#{aid} {state}/{s.get('navigation_phase')} move_yaw={number(s.get('move_yaw'),'rad')} observe_yaw={number(s.get('observe_yaw'),'rad')}",sim=sim)
        if state=='IDLE':
            waiting=(nbv.get('state'),nbv.get('reason'),s.get('healthy'),s.get('enabled'),s.get('diagnostic'))
            if waiting!=self.waiting:
                self.waiting=waiting
                self.events.emit('WAIT',f"状态={nbv.get('state','IDLE')} enabled={s.get('enabled')} healthy={s.get('healthy')} 原因={nbv.get('reason') or s.get('diagnostic')}",sim=sim,key=('wait',waiting),interval=15.)
        else:self.waiting=None
        applied=(selection.get('source'),selection.get('selected_region_id'),semantic.get('applied'),semantic.get('reason'))
        if applied!=self.semantic:
            self.semantic=applied
            if selection.get('source')=='rgb_vlm':self.events.emit('APPLY',f"#{aid} 规划器已采用VLM区域意图 → {selection.get('selected_region_id')}；具体视点仍来自安全NBV",sim=sim)
            elif semantic.get('mode') not in (None,'geometry_only','semantic_exploration') and semantic.get('reason'):
                self.events.emit('FUSION',f"mode={semantic.get('mode')} applied={semantic.get('applied',False)} 原因={semantic['reason']}",sim=sim,key=('fusion',applied),interval=15.)
        gate=room.get('semantic',{})
        counts=tuple(gate.get(k,0) for k in ('accepted','rejected','uncertain'))
        if gate and counts!=getattr(self,'gate_counts',None):
            self.gate_counts=counts
            self.events.emit('VLM_GATE',f"区域层累计：接收有效意图={counts[0]} 拒绝={counts[1]} uncertain={counts[2]}；接收不等于已采用",sim=sim)
        now=self.events.clock()
        vlm=room.get('event_vlm',{})
        counts=tuple(vlm.get(k,0) for k in ('requests','valid','failures','stale','timeouts','pending'))
        if vlm and counts!=getattr(self,'event_counts',None):
            self.event_counts=counts
            self.events.emit('EVENT_VLM',f"请求={counts[0]} 有效={counts[1]} 校验/请求失败={counts[2]} 过期={counts[3]} 超时={counts[4]} 等待={bool(counts[5])} provider={vlm.get('provider_error') or '正常'} token={vlm.get('provider_usage',{}).get('total_tokens','未知')}",sim=sim)
        seg=room.get('segmentation_backend',{})
        segmentation=(seg.get('source'),seg.get('error'))
        if seg and segmentation!=getattr(self,'segmentation',None):
            self.segmentation=segmentation
            self.events.emit('SEGMENT',f"来源={seg.get('source')} ROSE2区={seg.get('regions_from_rose2',0)} provisional={seg.get('provisional_regions',0)} 异常={seg.get('error') or '无'}",sim=sim)
        diagnostic=str(s.get('diagnostic') or '')
        blocked=diagnostic if diagnostic.startswith('BLOCKED:') or not s.get('healthy',True) else None
        if blocked:self.events.emit('BLOCKED',blocked,sim=sim,key=('blocked',blocked),interval=15.)
        elif getattr(self,'blocked',None):self.events.emit('RECOVERED','数据/安全门控已恢复，按实际状态继续',sim=sim)
        self.blocked=blocked
        if self.last_progress is None or now-self.last_progress>=self.interval:
            self.last_progress=now
            self.events.emit('PROGRESS',f"{state}/{s.get('navigation_phase')} 观察代理覆盖={number(s.get('visual_coverage_m2'),'m²')} 路程={number(s.get('travel_m'),'m')} MOVE完成={s.get('move_completed',0)} LOOK完成={s.get('look_completed',0)} 当前区域={region}",sim=sim)
            if state=='IDLE' and self.previous is not None and nbv.get('state') not in (None,'IDLE'):
                self.events.emit('WAIT',f"状态={nbv.get('state')} 原因={nbv.get('reason')}；VLM等待={bool(room.get('event_vlm',{}).get('pending',False))}",sim=sim)
            if goal:self.events.emit('TRACK',f"位置误差={number(goal.get('position_error'),'m')} 朝向误差={number(goal.get('yaw_error'),'rad')} 剩余路径段={goal.get('remaining_segments')}",sim=sim,verbose=True)
            self.events.emit('SUMMARY',f"有效观察={s.get('execution_metrics',{}).get('verified_observations',0)} 失败={s.get('nav_failures',0)} 完成区域={room.get('completed_regions',0)} ROSE2响应={seg.get('responses',0)} 异常={seg.get('failures',0)}；{s.get('last_fault') or '无历史执行异常'}",sim=sim)
        self.previous=True


def follow(path):
    """Forward only our curated lines, leaving raw ROS/Gazebo logs on disk."""
    path=Path(path);offset=0
    try:
        while True:
            if path.exists():
                if path.stat().st_size<offset:offset=0
                with path.open(encoding='utf-8',errors='replace') as stream:
                    stream.seek(offset)
                    while True:
                        position=stream.tell();line=stream.readline()
                        if not line or not line.endswith('\n'):
                            stream.seek(position);break
                        if line.startswith(PREFIX):print(safe_text(line.rstrip(),900),flush=True)
                    offset=stream.tell()
            time.sleep(.15)
    except (KeyboardInterrupt,BrokenPipeError):pass


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--follow',required=True);args=parser.parse_args();follow(args.follow)
