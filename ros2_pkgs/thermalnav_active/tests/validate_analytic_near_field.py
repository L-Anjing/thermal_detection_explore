#!/usr/bin/env python3
"""Replay real LiDAR BEV + logged thermal TF; independently check seam rays."""
import sys,json,math,argparse
from pathlib import Path
import numpy as np,yaml,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from near_field import platform_near_field_config,coverage_components,body_from_view,ray_entry_distance
from runtime_evidence import measured_visibility
from nbv_planner import predict_visibility
ROOT=Path(__file__).resolve().parents[3]


def seam_check(g,origin,R,K,width,height,body_pose,observed):
 cfg=g.near_field_cfg;model=coverage_components(g,origin,R,K,width,height,body_pose);geo=model['geometry'];yaw=geo['camera_yaw'];half=geo['hfov_rad']/2
 angles=yaw+np.linspace(-half*.999,half*.999,141);entries=ray_entry_distance(g,origin,R,K,width,height,angles);occ=g.occupancy();clear=0;blocked=0;gaps=[];checked=0;ray_records=[]
 for angle,entry in zip(angles,entries):
  if not np.isfinite(entry) or entry+2*g.res>cfg['observation_range_m']:continue
  distance=entry+2*g.res;cells=[]
  for t in np.arange(0.,distance+g.res/40,g.res/40):
   cell=g.cell(origin[:2]+t*np.array([math.cos(angle),math.sin(angle)]))
   if not cells or cells[-1]!=cell:cells.append(cell)
  if any(not g.inside(c) or occ[c[1],c[0]]!=0 for c in cells):blocked+=1;continue
  clear+=1;missing=[c for c in cells if c not in observed];checked+=len(cells)
  gaps.extend(missing);ray_records.append(dict(yaw=float(angle),entry_m=float(entry),cells=len(cells),missing=[list(c) for c in missing]))
 forbidden=[c for c in model['near']|model['far'] if (np.asarray(g.world(c))-origin[:2])@np.array([math.cos(yaw),math.sin(yaw)])<-1e-8]
 nonfree=sum(occ[y,x]!=0 for x,y in observed)
 return dict(clear_rays=clear,blocked_rays_excluded=blocked,checked_cells=checked,gap_cells=[list(c) for c in sorted(set(gaps))],rear_expansion_cells=[list(c) for c in forbidden],nonfree_cells=int(nonfree),rays=ray_records,pass_check=bool(clear>=10 and not gaps and not forbidden and nonfree==0))


def replay(source,out):
 source=source.resolve();out.mkdir(parents=True,exist_ok=True);platform=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text());thermal=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml').read_text());packets=[json.loads(l) for l in (source/'targets.jsonl').read_text().splitlines()];summary=json.loads((source/'summary.json').read_text());camera=platform['thermal_camera'];w,h=camera['width'],camera['height'];fx=w/(2*math.tan(math.radians(camera['horizontal_fov_deg'])/2));K=np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1.]])
 local_R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
 records=[]
 for file in sorted(source.glob('frame_*.npz')):
  f=np.load(file);stamp=float(f['stamp']);p=min(packets,key=lambda p:abs(p['stamp']-stamp));origin=np.asarray(p['camera_origin']);R=np.asarray(p['camera_rotation']);g=Grid(float(f['resolution']),len(f['occ']),floor=0.,ground_method='legacy_height_threshold');g.origin=float(f['origin'][0]);g.log[:]=np.where(f['occ']==0,-3.,np.where(f['occ']==100,3.,0.));g.near_field_cfg=platform_near_field_config(platform,True,thermal)
  captured=json.loads(str(f['thermal_model_json'])) if 'thermal_model_json' in f else None
  ground=summary['metrics']['geometry']['ground_reference'];g.ground.normal=np.array(ground['normal']);g.ground.offset=float(ground['offset'])
  provenance='recorded run final estimated ground plane; not exact historical per-frame plane'
  if captured and captured.get('camera_origin'):
   origin=np.array(captured['camera_origin']);R=np.array(captured['camera_rotation']);K=np.array(captured['K']);w,h=captured['width'],captured['height'];g.ground.normal=np.array(captured['ground_normal']);g.ground.offset=captured['ground_offset'];g.near_field_cfg.update(z_bands=captured['z_bands'],aggregation=captured['aggregation'],min_range_m=captured['min_range_m']);provenance='live valid-frame TF/K and ground plane captured together in near_field_model'
  view=(np.array([camera['position'][k] for k in ('x','y','z')]),local_R,K,w,h);body=captured['body_pose'] if captured and captured.get('body_pose') is not None else body_from_view(origin,R,view);model=coverage_components(g,origin,R,K,w,h,body);actual=measured_visibility(g,origin,R,K,w,h,body_pose=body)
  # Heading views retain actual measured body tilt/optical rotation.
  C=np.array([[math.cos(body[2]),-math.sin(body[2]),0.],[math.sin(body[2]),math.cos(body[2]),0.],[0.,0.,1.]])
  offset=C.T@(origin-np.array([body[0],body[1],0.]));predicted,_=predict_visibility(g,(body[0],body[1],body[2],0.),[(offset,C.T@R,K,w,h)])
  before=g.log.copy();g.observe(actual,0,p['stamp'],origin);np.testing.assert_array_equal(g.log,before)
  check=seam_check(g,origin,R,K,w,h,body,actual);check['actual_prediction_symmetric_difference']=len(actual^predicted);check['pass_check'] &= not (actual^predicted)
  record=dict(map=str(file.relative_to(ROOT)),map_stamp=stamp,thermal_tf_stamp=captured['image_stamp'] if captured else p['stamp'],ground_provenance=provenance,geometry=model['geometry'],check=check);records.append(record)
  occ=g.occupancy();image=np.full((*occ.shape,3),70,np.uint8);image[occ==0]=230;image[occ==100]=15
  for x,y in actual:image[y,x]=(25,145,245)
  for x,y in model['footprint']:image[y,x]=(60,220,60)
  for x,y in model['near']:image[y,x]=(230,180,40)
  for x,y in map(tuple,check['gap_cells']):image[y,x]=(10,10,255)
  x,y=g.cell(origin);radius=math.ceil((model['geometry']['edge_radius_max_m']+1.)/g.res);x0=max(0,x-radius);y0=max(0,y-radius);crop=image[y0:min(g.size,y+radius+1),x0:min(g.size,x+radius+1)][::-1]
  cv2.imwrite(str(out/(file.stem+'.png')),cv2.resize(crop,None,fx=10,fy=10,interpolation=cv2.INTER_NEAREST))
  np.savez_compressed(out/(file.stem+'.npz'),occ=occ,observed=g.covered,near=np.array(sorted(model['near']),int).reshape(-1,2),footprint=np.array(sorted(model['footprint']),int).reshape(-1,2),resolution=g.res,origin=g.origin,camera_origin=origin,camera_rotation=R,K=K)
 result=dict(source=str(source),all_pass=bool(records) and all(r['check']['pass_check'] for r in records),frames=records);(out/'grid_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(all_pass=result['all_pass'],frames=[dict(map=r['map'],clear_rays=r['check']['clear_rays'],gap_cells=len(r['check']['gap_cells']),same_actual_prediction=r['check']['actual_prediction_symmetric_difference'],d_start=r['geometry']['d_start_m'],radius=r['geometry']['radius_m'],edge_max=r['geometry']['edge_radius_max_m']) for r in records])))
 return result

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args();r=replay(args.source,args.output);raise SystemExit(0 if r['all_pass'] else 1)
