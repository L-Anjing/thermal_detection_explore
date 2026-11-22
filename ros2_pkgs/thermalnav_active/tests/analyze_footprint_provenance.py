#!/usr/bin/env python3
"""Offline source/TF checks. Simulator mesh/pose are evaluation-only."""
import io,json,math,sqlite3,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'log/footprint_v351'

def wall_triangles(path=None,model_pose=None):
    path=path or ROOT/'assets/aws_small_house/models/aws_robomaker_residential_HouseWallB_01/meshes/aws_HouseWallB_01_collision.DAE'
    r=ET.parse(path).getroot();ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
    unit=float(r.find('c:asset/c:unit',ns).get('meter'));node=r.find('.//c:visual_scene/c:node',ns)
    M=np.array([float(x) for x in node.find('c:matrix',ns).text.split()]).reshape(4,4)
    mesh=r.find('.//c:geometry/c:mesh',ns);source=next(x for x in mesh.findall('c:source',ns) if 'POSITION' in x.get('id'))
    points=np.array([float(x) for x in source.find('c:float_array',ns).text.split()]).reshape(-1,3)
    points=(np.c_[points,np.ones(len(points))]@M.T)[:,:3]*unit
    poly=mesh.find('c:polylist',ns);stride=max(int(x.get('offset')) for x in poly.findall('c:input',ns))+1
    offset=int(next(x for x in poly.findall('c:input',ns) if x.get('semantic')=='VERTEX').get('offset'))
    indices=np.array([int(x) for x in poly.find('c:p',ns).text.split()]).reshape(-1,stride)[:,offset]
    counts=[int(x) for x in poly.find('c:vcount',ns).text.split()];cursor=0;tri=[]
    for count in counts:
        q=indices[cursor:cursor+count];cursor+=count
        tri.extend([points[[q[0],q[i],q[i+1]]] for i in range(1,count-1)])
    tri=np.array(tri)
    if model_pose is not None:
        tri=tri@Rotation.from_euler('xyz',model_pose[3:]).as_matrix().T+model_pose[:3]
    return tri,str(path)

def mesh_distance(points,triangles):
    values=[]
    for p in points:
        a,b,c=np.moveaxis(triangles,1,0);u=b-a;v=c-a;n=np.cross(u,v);nn=np.sum(n*n,axis=1)
        d=np.sum((p-a)*n,axis=1)/np.maximum(nn,1e-20);projection=p-d[:,None]*n;w=projection-a
        uu=np.sum(u*u,1);uv=np.sum(u*v,1);vv=np.sum(v*v,1);wu=np.sum(w*u,1);wv=np.sum(w*v,1);denom=uu*vv-uv*uv
        s=(wu*vv-wv*uv)/np.maximum(denom,1e-20);t=(wv*uu-wu*uv)/np.maximum(denom,1e-20)
        distance=np.where((s>=0)&(t>=0)&(s+t<=1)&(nn>1e-15),np.linalg.norm(p-projection,axis=1),np.inf)
        for x,y in [(a,b),(b,c),(c,a)]:
            e=y-x;f=np.clip(np.sum((p-x)*e,1)/np.maximum(np.sum(e*e,1),1e-20),0.,1.)
            distance=np.minimum(distance,np.linalg.norm(p-(x+f[:,None]*e),axis=1))
        values.append(float(distance.min()))
    return values

def main():
    db=sqlite3.connect(OUT/'scans.sqlite');rows=db.execute('select stamp,meta,arrays from frames where stamp is not null order by stamp').fetchall()
    alignment=json.loads((OUT/'physical_matched1.json').read_text());R=np.array(alignment['world_from_odom_R']);T=np.array(alignment['world_from_odom_T']);triangles,mesh=wall_triangles()
    world=ET.parse(ROOT/'.runtime/small_house_people.world').getroot()
    door=next(m for m in world.findall('.//world/model') if m.get('name')=='FoldingDoor_01_001')
    door_path=Path(door.findtext('link/collision/geometry/mesh/uri').replace('file://',''))
    door_pose=[float(x) for x in door.findtext('pose').split()]
    door_triangles,_=wall_triangles(door_path,door_pose)
    changes=[];hits=[];tf_errors=[];matched=[];frames=[]
    for stamp,meta,blob in rows:
        m=json.loads(meta);frames.append(m['frames_after'])
        tf=m['tf'].get('odom<-robot0/base',{});lio=m.get('fastlio',{})
        if 'translation' in tf and 'position' in lio and abs(lio['stamp']-stamp)<1e-6:
            tf_errors.append(float(np.linalg.norm(np.array(tf['translation'])-lio['position'])))
        raw=m.get('raw_lidar',{});matched.append(abs(raw.get('delta_s',1e9)))
        if blob is None:continue
        a=np.load(io.BytesIO(blob));x0,y0,x1,y1=m['bounds'];ix=292-x0;iy=252-y0
        if not(0<=ix<x1-x0 and 0<=iy<y1-y0):continue
        before=float(a['log_before'][iy,ix]);after=float(a['log_after'][iy,ix])
        pts=a['nav_input'];cells=np.floor((pts[:,:2]-m['grid_origin'])/m['resolution']).astype(int);selected=(cells==[292,252]).all(1)&a['nav_obstacle'];p=pts[selected]
        if len(p):hits.append(stamp)
        if before==after:continue
        h=p@np.array(m['ground_normal'])-m['ground_offset']
        nearest=cKDTree(a['linefit_input']).query(p) if len(p) else ([],[])
        labels=a['linefit_labels'][nearest[1]].tolist() if len(p) else []
        lidar=m['tf']['odom<-robot0/lidar_link'];raw_points=a.get('raw_lidar',np.empty((0,3)));raw_points=raw_points[np.isfinite(raw_points).all(1)]
        registered=raw_points@Rotation.from_quat(lidar['quaternion']).as_matrix().T+lidar['translation']
        raw_distance=cKDTree(registered).query(p)[0].tolist() if len(p) and len(registered) else []
        changes.append(dict(stamp=stamp,log_before=before,log_after=after,nav_obstacle_points=p.tolist(),height_above_reference=h.tolist(),linefit_labels=labels,raw_to_nav_nearest_m=raw_distance,
                            offline_world_points=(p@R.T+T).tolist(),offline_wall_mesh_distance_m=mesh_distance(p@R.T+T,triangles),offline_folding_door_mesh_distance_m=mesh_distance(p@R.T+T,door_triangles),raw_match=raw,navigation_ground_method=m['navigation_ground_method']))
    # Original ALIGN path used move_yaw, not the later observe_yaw.
    old=ROOT/'log/exploration_value_v35';trace=[json.loads(x) for x in (old/'optimized_actions.execution.jsonl').read_text().splitlines()];begin=next(x for x in trace if x['id']==16 and x['event']=='begin')
    commands=[json.loads(x) for x in (old/'optimized_actions.commands.jsonl').read_text().splitlines()];last=[x for x in commands if 274.024<=x['stamp']<=286.024 and x['phase']=='ALIGN']
    end=last[-1];goal=[-52.+(v+.5)*.2 for v in begin['path'][-1]];move_yaw=math.atan2(goal[1]-end['pose'][1],goal[0]-end['pose'][0])
    result=dict(watched_cell=[292,252],changes=changes,recent_hit_stamps=hits,tf_lio_exact_stamp_samples=len(tf_errors),tf_lio_position_error_max_m=max(tf_errors,default=None),raw_stamp_delta_p95_s=float(np.percentile(matched,95)),processed_frame_gaps=[(a,b) for a,b in zip(frames,frames[1:]) if b-a>1],
                align=dict(observe_yaw=begin['goal_yaw'],move_yaw_at_end=move_yaw,actual_yaw=end['pose'][2],command_wz=end['wz'],last12_yaw_change_rad=end['pose'][2]-last[0]['pose'][2],last12_xy_displacement_m=math.dist(end['pose'][:2],last[0]['pose'][:2]),all_current_footprint_checks_safe=all(x['verified_safe'] for x in last)),
                evaluation_only=dict(mesh=mesh,folding_door_mesh=str(door_path),folding_door_model_pose=door_pose,alignment_stamp=alignment['stamp'],alignment_odom_bracket=alignment['odom_bracket']),
                limits=['Mesh/physical pose are independent offline checks and never fed to mapping/planning.','One matched physical alignment does not certify full-run LIO drift or absence of physical contacts.','V3.5 historical first Occupied time and contact/joint traces remain unavailable; new evidence is a separate run.'])
    (OUT/'provenance.json').write_text(json.dumps(result));print('Cell updates',[(x['stamp'],x['log_before'],x['log_after'],len(x['nav_obstacle_points'])) for x in changes]);print('Exact-stamp TF/LIO max position difference',result['tf_lio_position_error_max_m']);print('Wall mesh distances', [x['offline_wall_mesh_distance_m'] for x in changes]);print('Folding door mesh distances',[x['offline_folding_door_mesh_distance_m'] for x in changes]);print('ALIGN',result['align']);db.close()
if __name__=='__main__':main()
