#!/usr/bin/env python3
"""Compact actual status evidence. No controls, inferred coverage or fake portals."""
import json,time,signal,argparse
from pathlib import Path
import rclpy
from std_msgs.msg import String
from rclpy.qos import QoSProfile,DurabilityPolicy
parser=argparse.ArgumentParser();parser.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[3]/'log/racer_route_v1');args=parser.parse_args()
ROOT=args.output_root.resolve();ROOT.mkdir(parents=True,exist_ok=True)
rclpy.init();node=rclpy.create_node('coverage_route_evidence');state={};stopping=False

def receive(message):
    d=json.loads(message.data);m=d.get('nbv',{}).get('room_memory',{})
    if not m.get('region_by_region'):return
    mode='racer_route_v1' if 'global_coverage_route' in m else 'baseline'
    s=state.setdefault(mode,dict(counts={},crossings=[],last_saved=-1.,first_stamp=d.get('valid_pair_stamp'),samples=0))
    stamp=d.get('valid_pair_stamp',-1.)
    if stamp<0:return
    if stamp<s.get('last_stamp',stamp)-5.:
        state[mode]=dict(counts={},crossings=[],last_saved=-1.,first_stamp=stamp,samples=0);s=state[mode]
    if s.get('first_stamp',-1.)<0:s['first_stamp']=stamp
    s['last_stamp']=stamp;s['samples']+=1
    physical=[p for p in m.get('portals',[]) if p.get('wall_supported') and p.get('kind')=='measured_geometric_neck' and not p.get('tentative',True)]
    changed=False
    for p in physical:
        pid=p['portal_id'];count=p.get('passed_count',0);old=s['counts'].get(pid,0)
        if count>old:
            direction=p.get('last_direction');source=direction[0] if direction else None
            degree=sum(source in q['rooms'] and q.get('traversable') for q in physical) if source else None
            s['crossings'].append(dict(stamp=stamp,portal=pid,delta=count-old,direction=direction,
                necessary_leaf_return=degree==1 and any((e.get('direction') or [None,None])[-1]==source for e in s['crossings']),
                pose=d.get('pose'),portal_cell=p['cell'],physical=True,traversable=p.get('traversable'),
                classification_basis='actual passed_count increment at validated physical portal; leaf degree for necessary return; other returns require task evidence'))
            changed=True
        s['counts'][pid]=max(old,count)
    if changed or stamp-s['last_saved']>=5.:
        s['last_saved']=stamp
        (ROOT/(mode+'_status.json')).write_text(json.dumps(dict(status=d,observed_since=s['first_stamp'],samples=s['samples'],portal_counts=s['counts'],physical_crossings=s['crossings']),indent=2))

sub=node.create_subscription(String,'/thermalnav/active_status',receive,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
def stop(*_):
    global stopping
    stopping=True
signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
try:
    deadline=time.monotonic()+2400
    while not stopping and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.5)
finally:node.destroy_node();rclpy.try_shutdown()
