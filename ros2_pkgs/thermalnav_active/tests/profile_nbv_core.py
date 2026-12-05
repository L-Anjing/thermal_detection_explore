#!/usr/bin/env python3
"""Full frozen-map planning profile, cold action history; no simulator writes."""
import sys,json,time,cProfile,pstats,copy,resource,argparse
from pathlib import Path
import numpy as np,yaml
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'ros2_pkgs/thermalnav_active/scripts'),str(Path(__file__).parent)]
from footprint_collision import FootprintGrid,RectFootprint
from target_aware import TargetAwareNBV
from test_target_aware import config
from near_field import platform_near_field_config

class FrozenTopology:
    def __call__(self,grid):return False

def fixture(file, backend='python', threads=1):
 f=np.load(file);source=file.parent;rows=[json.loads(l) for l in (source/'actions.decisions.jsonl').open()];stamp=float(f['stamp']);row=min(rows,key=lambda r:abs(r['stamp']-stamp));memory=row['planner']['room_memory'];cfg=config()
 cfg.update(smooth_navigation_enabled=True,thermal_centric_mode='v1_b',region_by_region_enabled=True,stable_region_tracking_enabled=True,efficiency_fix_enabled=True,region_route_mode='racer_route_v1',nbv_backend=backend,nbv_cpp_threads=threads)
 robot=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text());thermal=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml').read_text())
 g=FootprintGrid(float(f['resolution']),len(f['occ']),floor=0.);g.origin=float(f['origin'][0]);g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.));g.covered[:]=f['planner_covered'];g.last_scan=stamp;g.frames=1;g.last_seen[g.covered]=stamp;g.footprint=RectFootprint(robot['robot']);g.near_field_cfg=platform_near_field_config(robot,True,thermal)
 p=TargetAwareNBV(cfg,clock=lambda:stamp,speed=1.2,yaw_rate=1.5);m=p.room_manager;m.topology.labels=f['labels'].copy();m.topology.update=FrozenTopology();m.topology.rooms={int(r['room_id'][1:]):copy.deepcopy(r) for r in memory['rooms']};m.topology.portals=copy.deepcopy(memory['portals'])
 for k in map(int,np.unique(f['labels'][f['labels']>0])):m.topology.rooms.setdefault(k,dict(room_id=f'T{k:04d}',area_m2=float(np.sum(f['labels']==k)*g.res**2),kind='frozen_measured'))
 m.topology.tracker=None
 captured=json.loads(str(f['thermal_model_json']));pose=[*captured['body_pose'],.1565625];origin=np.array(captured['camera_origin']);R=np.array(captured['camera_rotation']);yaw=pose[2];C=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
 g.ground.ready=True;g.ground.normal=np.array(captured['ground_normal']);g.ground.offset=captured['ground_offset'];g.near_field_cfg.update(z_bands=captured['z_bands'],aggregation=captured['aggregation'],min_range_m=captured['min_range_m'])
 views=[(C.T@(origin-np.array([pose[0],pose[1],pose[3]])),C.T@R,np.array(captured['K']),captured['width'],captured['height'])]
 packets=[json.loads(line) for line in (source/'targets.jsonl').open()] if (source/'targets.jsonl').exists() else []
 past=[packet for packet in packets if packet.get('stamp',1e20)<=stamp]
 if past:
  packet=past[-1];camera=dict(offset=views[0][0].tolist(),rotation=views[0][1].tolist(),K=views[0][2].tolist(),width=views[0][3],height=views[0][4],modality='thermal_monocular_lidar',localization_method='lidar_projection')
  p.target_packet=dict(stamp=packet['stamp'],frame='odom',camera=camera,targets=copy.deepcopy(packet['targets']))
 g.navigation_pose=tuple(pose);m.grid=g;m.presence(g,pose)
 return p,g,pose,views

def run(source,output,backend='python',threads=1):
 results=[]
 for file in sorted(source.glob('frame_*.npz')):
  p,g,pose,views=fixture(file,backend,threads);profile=cProfile.Profile();start=time.perf_counter();cpu=time.process_time();profile.enable();v=p.plan(g,pose,views,radius=g.footprint.inscribed);profile.disable();elapsed=time.perf_counter()-start
  stats=pstats.Stats(profile);functions=sorted([dict(function=f'{k[0]}:{k[1]}:{k[2]}',calls=v[1],self_s=v[2],cumulative_s=v[3]) for k,v in stats.stats.items()],key=lambda r:r['cumulative_s'],reverse=True)
  result=dict(file=str(file),backend=backend,threads=threads,wall_s=elapsed,cpu_s=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,details=p.details,selected=dict(cell=v.cell,yaw=v.yaw,utility=v.utility,path=v.path) if v else None,functions=functions[:100]);results.append(result);print(file.name,round(elapsed,3),'s',p.details.get('evaluated'),flush=True)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(results,indent=2));return results
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,default=ROOT/'log/thermal_centric_v1/nbv_v1_b_final');a.add_argument('--output',type=Path,default=ROOT/'log/nbv_cpp/profile_python.json');args=a.parse_args();run(args.source,args.output)
