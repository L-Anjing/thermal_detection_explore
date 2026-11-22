#!/usr/bin/env python3
"""Offline clearance evidence and safe local-test sites; never online input."""
import json,math,sys,xml.etree.ElementTree as E
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'log/align_clearance_v352'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import ray,Grid


def pose_matrix(text):
    p=[float(x) for x in (text or '0 0 0 0 0 0').split()];m=np.eye(4);m[:3,:3]=Rotation.from_euler('xyz',p[3:]).as_matrix();m[:3,3]=p[:3];return m

@lru_cache(maxsize=128)
def dae(path):
    r=E.parse(path).getroot();ns={'c':'http://www.collada.org/2005/11/COLLADASchema'};unit=float(r.find('c:asset/c:unit',ns).get('meter','1'));geometry={}
    for g in r.findall('c:library_geometries/c:geometry',ns):
        mesh=g.find('c:mesh',ns);vert=mesh.find('c:vertices',ns);source=next(x for x in vert.findall('c:input',ns) if x.get('semantic')=='POSITION').get('source')[1:]
        s=next(x for x in mesh.findall('c:source',ns) if x.get('id')==source);stride=int(s.find('c:technique_common/c:accessor',ns).get('stride','3'));points=np.array([float(x) for x in s.find('c:float_array',ns).text.split()]).reshape(-1,stride)[:,:3];tri=[]
        for poly in list(mesh.findall('c:triangles',ns))+list(mesh.findall('c:polylist',ns)):
            stride=max(int(x.get('offset','0')) for x in poly.findall('c:input',ns))+1;offset=int(next(x for x in poly.findall('c:input',ns) if x.get('semantic')=='VERTEX').get('offset','0'));indices=np.array([int(x) for x in poly.find('c:p',ns).text.split()]).reshape(-1,stride)[:,offset];counts=[3]*int(poly.get('count')) if poly.tag.endswith('triangles') else [int(x) for x in poly.find('c:vcount',ns).text.split()];cur=0
            for n in counts:
                q=indices[cur:cur+n];cur+=n;tri.extend(points[[q[0],q[i],q[i+1]]] for i in range(1,n-1))
        geometry[g.get('id')]=np.array(tri)
    result=[]
    def visit(node,parent):
        m=parent.copy()
        for el in node:
            tag=el.tag.rsplit('}',1)[-1]
            if tag=='matrix':m=m@np.array([float(x) for x in el.text.split()]).reshape(4,4)
            elif tag in ('translate','scale','rotate'):
                v=np.array([float(x) for x in el.text.split()]);part=np.eye(4)
                if tag=='translate':part[:3,3]=v
                elif tag=='scale':part[:3,:3]=np.diag(v)
                else:part[:3,:3]=Rotation.from_rotvec(v[:3]/np.linalg.norm(v[:3])*math.radians(v[3])).as_matrix()
                m=m@part
        for el in node.findall('c:instance_geometry',ns):
            t=geometry[el.get('url')[1:]];result.append((t@m[:3,:3].T+m[:3,3])*unit)
        for child in node.findall('c:node',ns):visit(child,m)
    for node in r.findall('c:library_visual_scenes/c:visual_scene/c:node',ns):visit(node,np.eye(4))
    if not result:raise ValueError('no supported mesh geometry '+path)
    return np.concatenate(result)


def primitives(geom):
    box=geom.find('box')
    if box is not None:
        size=np.array([float(x) for x in box.findtext('size').split()]);p=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],[1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])*size/2
        faces=[[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]];return p[np.asarray(faces)]
    cylinder=geom.find('cylinder');sphere=geom.find('sphere');el=cylinder if cylinder is not None else sphere
    if el is None:raise ValueError('unsupported primitive')
    radius=float(el.findtext('radius'));z=[-float(el.findtext('length'))/2,float(el.findtext('length'))/2] if cylinder is not None else [-radius,0.,radius]
    points=[];tri=[]
    if cylinder is not None:
        ring=np.array([[radius*np.cos(a),radius*np.sin(a)] for a in np.linspace(0,2*np.pi,65)[:-1]])
        for i in range(64):
            j=(i+1)%64;a=np.r_[ring[i],z[0]];b=np.r_[ring[j],z[0]];c=np.r_[ring[i],z[1]];d=np.r_[ring[j],z[1]];tri.extend([[a,b,c],[b,d,c],[[0,0,z[0]],b,a],[[0,0,z[1]],c,d]])
    else:
        # A conservative enclosing box for static evaluation of spheres.
        fake=E.fromstring('<geometry><box><size>'+f'{2*radius} {2*radius} {2*radius}'+'</size></box></geometry>');return primitives(fake)
    return np.array(tri)


def scene():
    root=E.parse(ROOT/'.runtime/small_house_people.world').getroot();triangles=[];names=[];floor=[];errors=[]
    for model in root.findall('.//world/model'):
        M=pose_matrix(model.findtext('pose'))
        for link in model.findall('link'):
            L=M@pose_matrix(link.findtext('pose'))
            for col in link.findall('collision'):
                C=L@pose_matrix(col.findtext('pose'));g=col.find('geometry')
                try:
                    mesh=g.find('mesh')
                    if mesh is not None:
                        p=dae(mesh.findtext('uri').replace('file://',''));scale=np.array([float(x) for x in (mesh.findtext('scale') or '1 1 1').split()]);p=p*scale
                    else:p=primitives(g)
                    p=p@C[:3,:3].T+C[:3,3]
                    if 'floor' in model.get('name').lower():floor.append(p);continue
                    p=p[(p[:,:,2].max(1)>=.05)&(p[:,:,2].min(1)<=1.7)]
                    triangles.extend(p);names.extend([model.get('name')]*len(p))
                except Exception as e:errors.append(dict(model=model.get('name'),error=str(e)))
    return np.array(triangles),np.array(names),np.concatenate(floor),errors


def distances(points,triangles):
    t=triangles[:,:,:2];a,b,c=np.moveaxis(t,1,0);u=b-a;v=c-a;den=u[:,0]*v[:,1]-u[:,1]*v[:,0];result=[];indices=[]
    for p in np.asarray(points):
        w=p-a;s=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/np.where(np.abs(den)>1e-12,den,1.);h=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/np.where(np.abs(den)>1e-12,den,1.)
        inside=(np.abs(den)>1e-12)&(s>=-1e-9)&(h>=-1e-9)&(s+h<=1+1e-9);d=np.full(len(t),np.inf);d[inside]=0.
        for x,y in [(a,b),(b,c),(c,a)]:
            e=y-x;f=np.clip(np.sum((p-x)*e,1)/np.maximum(np.sum(e*e,1),1e-20),0.,1.);d=np.minimum(d,np.linalg.norm(p-x-f[:,None]*e,axis=1))
        i=int(np.argmin(d));result.append(float(d[i]));indices.append(i)
    return np.array(result),np.array(indices)


def floor_supported(p,floor,radius=.85):
    # Require the whole disk inside the top floor triangulation. Boundary
    # edges survive triangle-edge cancellation, so holes are not filled.
    from collections import Counter
    top=floor[(np.ptp(floor[:,:,2],axis=1)<.005)&(floor[:,:,2].min(1)>=floor[:,:,2].max()-.005)]
    if not len(top) or distances([p],top)[0][0]>1e-7:return False
    edges=Counter()
    for tri in top:
        for a,b in zip(tri[:,:2],np.roll(tri[:,:2],-1,axis=0)):
            edges[tuple(sorted((tuple(np.round(a,6)),tuple(np.round(b,6)))))]+=1
    boundary=np.array([edge for edge,count in edges.items() if count==1])
    if not len(boundary):return False
    a=boundary[:,0];e=boundary[:,1]-a;t=np.clip(np.sum((p-a)*e,axis=1)/np.maximum(np.sum(e*e,axis=1),1e-20),0.,1.)
    return bool(np.linalg.norm(p-a-t[:,None]*e,axis=1).min()>=radius)


def historical():
    f=ROOT/'log/exploration_value_v35';s=np.load(f/'optimized_actions.commands.room_map.npz');occ=s['occupancy'];res=float(s['resolution']);origin=float(s['origin'])
    # Only retrospectively evaluate the final map. Do not claim it was the
    # planning-time map; full historical epochs were not retained.
    trace=[json.loads(x) for x in (f/'optimized_actions.execution.jsonl').read_text().splitlines()];rows=[]
    from types import SimpleNamespace
    grid=Grid(res,len(occ));grid.origin=origin;grid.log[occ==0]=-3.;grid.log[occ==100]=3.;boundary=CellClearance(grid);observed_obstacles=CellClearance(grid,occupied_only=True)
    for e in trace:
        if e['id'] not in (15,16) or not e.get('path'):continue
        cells=[]
        for a,b in zip(e['path'],e['path'][1:]):cells.extend(ray(a,b))
        world=origin+(np.asarray(cells)+.5)*res
        blocked=np.argwhere(occ!=0)[:,::-1];near=blocked[(np.linalg.norm(blocked-np.array(e['path'][0]),axis=1)*res<16.)]
        rect=np.stack((origin+near*res,origin+(near+1)*res),axis=1)
        def gap(p):return float(np.linalg.norm(np.maximum(0.,np.maximum(rect[:,0]-p,p-rect[:,1])),axis=1).min())
        continuous=profile(SimpleNamespace(path=e['path'],cell=e['path'][-1]),grid,e['pose'],boundary,observed_obstacles)
        rows.append(dict(continuous_profile_on_final_map=continuous,event=e['event'],stamp=e['stamp'],id=e['id'],path=e['path'],final_map_min_cell_boundary_clearance_m=min(map(gap,world)),final_map_goal_clearance_m=gap(world[-1]),basis='retrospective final map, not original planning epoch'))
    begin=next(e for e in trace if e['id']==16 and e['event']=='begin');end=next(e for e in trace if e['id']==16 and e['event']=='cancel')
    decisions=[json.loads(x) for x in (f/'optimized_actions.decisions.jsonl').read_text().splitlines()]
    decision=min(decisions,key=lambda d:abs(d['stamp']-263.));selected=decision['planner']['selected']
    comparable=[v for v in decision['eligible_candidates'] if v['expected_gain_m2']>=.8*selected['expected_gain_m2'] and v['efficiency_m2_per_s']>=.8*selected['efficiency_m2_per_s']]
    return dict(original_decision_263=dict(candidate_count=len(decision['eligible_candidates']),truncated=decision['candidates_truncated'],selected_cell=selected['cell'],selected_gain=selected['expected_gain_m2'],selected_existing_risk=selected['risk'],comparable_cells=[v['cell'] for v in comparable],criterion='at least 80% selected predicted gain and existing efficiency; original alternative polylines unavailable'),paths=rows,align_total_reported_xy_drift_m=math.dist(begin['pose'][:2],end['pose'][:2]),known_trigger_cell_since_scan=256.7,limits=['Historical full candidate A* paths/maps missing except selected/replanned execution traces. No final-map reconstruction is claimed as original decision evidence.'])


class CellClearance:
    def __init__(self,grid,occupied_only=False):
        from scipy.spatial import cKDTree
        self.res=grid.res;self.origin=grid.origin;self.upper=grid.origin+grid.size*grid.res;self.include_unknown=not occupied_only
        occupancy=grid.occupancy();self.cells=np.argwhere(occupancy!=0 if self.include_unknown else occupancy==100)[:,::-1]
        self.centers=self.origin+(self.cells+.5)*self.res;self.tree=cKDTree(self.centers) if len(self.cells) else None
    def evaluate(self,points):
        points=np.asarray(points)
        edge=np.maximum(0.,np.minimum(points-self.origin,self.upper-points).min(axis=1)) if self.include_unknown else np.full(len(points),np.inf)
        if self.tree is None:return edge
        k=min(9,len(self.cells));distance,index=self.tree.query(points,k=k)
        if k==1:distance=distance[:,None];index=index[:,None]
        centers=self.centers[index];delta=np.maximum(np.abs(points[:,None,:]-centers)-self.res/2,0.);best=np.linalg.norm(delta,axis=2).min(1)
        # The nearest square need not have the nearest center. Certify the
        # neighborhood with the half-diagonal bound and expand only if needed.
        for i in np.flatnonzero(distance[:,-1]<=best+self.res/math.sqrt(2)+1e-9):
            ids=self.tree.query_ball_point(points[i],best[i]+self.res/math.sqrt(2)+1e-9)
            best[i]=np.linalg.norm(np.maximum(np.abs(self.centers[ids]-points[i])-self.res/2,0.),axis=1).min()
        return np.minimum(best,edge)


def profile(v,g,pose,clearance,occupied_clearance=None):
    path=[np.array(pose[:2])]+[np.array(g.world(q)) for q in v.path[1:]]
    if len(path)==1:path=[np.array(pose[:2])]
    samples=[]
    for a,b in zip(path,path[1:]):
        n=max(1,math.ceil(np.linalg.norm(b-a)/.02));samples.extend(a+(b-a)*f for f in np.linspace(0.,1.,n+1))
    if not samples:samples=path
    values=clearance.evaluate(samples);goal=clearance.evaluate([g.world(v.cell)])[0];start=clearance.evaluate([pose[:2]])[0]
    output=dict(boundary_basis='Occupied + Unknown (navigation blockage)',path_min_boundary_clearance_sampled_m=float(values.min()),continuous_lower_bound_m=max(0.,float(values.min())-.01),translation_margin_lower_bound_m=max(0.,float(values.min())-.01)-.38,goal_boundary_clearance_m=float(goal),goal_rotation_proxy_margin_m=float(goal)-.4,initial_rotation_proxy_margin_m=float(start)-.4,pose_drift_reserve_certified=False,complete_dynamic_sweep_certified=False)
    if occupied_clearance is not None:
        obstacle=occupied_clearance.evaluate(samples);goal_obstacle=occupied_clearance.evaluate([g.world(v.cell)])[0]
        output.update(occupied_only_path_clearance_sampled_m=float(obstacle.min()) if np.isfinite(obstacle.min()) else None,occupied_only_goal_clearance_m=float(goal_obstacle) if np.isfinite(goal_obstacle) else None)
    return output


def candidates_replay():
    import yaml
    from active_core import Grid
    from intent_exploration import ExplorationPlanner
    cfg=yaml.safe_load((ROOT/'ros2_pkgs/thermalnav_active/config/nbv.yaml').read_text());cfg['hierarchical_enabled']=True;rows=[]
    for f in sorted((ROOT/'log/spatial_visual_v32/dataset').glob('frame_*/snapshot.npz')):
        a=np.load(f);meta=json.loads((f.parent/'sensor.json').read_text());g=Grid(meta['resolution'],meta['size']);g.origin=meta['origin'];g.log[a['occ']==0]=-3.;g.log[a['occ']==100]=3.;g.covered[:]=a['covered'];g.ground.normal=a['normal'];g.ground.offset=float(a['offset']);g.ground.ready=True
        view=meta['view'];views=[(np.array(view[0]),np.array(view[1]),np.array(view[2]),view[3],view[4])];p=ExplorationPlanner(cfg,clock=lambda:meta['stamp']);selected=p.plan(g,a['pose'],views)
        if selected is None:continue
        cc=CellClearance(g);observed_obstacles=CellClearance(g,occupied_only=True);data=[]
        for v in p.candidates:
            data.append(dict(view=v,profile=profile(v,g,a['pose'],cc,observed_obstacles)))
        current=next(d for d in data if d['view'] is selected)
        # Offline Pareto comparison only. No new online cost/filter is installed.
        comparable=[d for d in data if d['view'].components.get('decision_domain','visual_nbv')==selected.components.get('decision_domain','visual_nbv') and d['view'].components['expected_gain_m2']>=.8*selected.components['expected_gain_m2'] and d['view'].components['efficiency_m2_per_s']>=.8*(selected.components['expected_gain_m2']/max(.1,selected.components['time_seconds']))]
        alternative=max(comparable,key=lambda d:d['profile']['continuous_lower_bound_m'])
        def compact(d):
            v=d['view'];return dict(cell=v.cell,yaw=v.yaw,action=v.action,expected_gain_m2=v.components['expected_gain_m2'],efficiency_m2_per_s=(v.components['expected_gain_m2']/max(.1,v.components['time_seconds'])),region_id=v.components['region_id'],kind=v.components.get('decision_domain','visual_nbv'),**d['profile'])
        rows.append(dict(frame=f.parent.name,history_replay='current mainline on frozen maps; not historical strategy reproduction, cooldowns not restored',selected=compact(current),comparable_count=len(comparable),max_clearance_comparable=compact(alternative),clearance_improvement_m=alternative['profile']['continuous_lower_bound_m']-current['profile']['continuous_lower_bound_m'],candidate_count=len(data),frontiers_retained=sum(d['view'].components.get('decision_domain')=='geometry_frontier_transfer' for d in data),candidates=[compact(d) for d in data]))
    return rows


def main():
    OUT.mkdir(exist_ok=True);tri,names,floor,errors=scene();np.savez_compressed(OUT/'scene_collision.npz',triangles=tri,names=names,floor=floor)
    points=np.array([(x,y) for x in np.arange(-2.,8.01,.5) for y in np.arange(-4.,3.01,.5)])
    gap,idx=distances(points,tri);good=[i for i,p in enumerate(points) if gap[i]>=1.20 and floor_supported(p,floor)]
    default=np.array([4.,-1.]);A=min(good,key=lambda i:np.linalg.norm(points[i]-default)) if good else None
    door=tri[names=='FoldingDoor_01_001'];door_gap,_=distances(points,door);b=[i for i in good if 1.2<=door_gap[i]<=2.0]
    B=min(b,key=lambda i:door_gap[i]) if b else None
    sites={k:None if i is None else dict(world_xy=points[i].tolist(),collision_projection_clearance_m=float(gap[i]),nearest_model=str(names[idx[i]]),door_clearance_m=float(door_gap[i]),supported_floor_disk_m=.85,conservative_articulation_radius_bound_m=.75) for k,i in [('A',A),('B',B)]}
    result=dict(sites=sites,scene_errors=errors,historical=historical(),candidate_replay=candidates_replay(),limits=['Scene mesh/GT used only for offline test-site certification, never fed to online navigation.','Projected mesh clearance is conservative over obstacle heights .05..1.7m; supported floor is checked separately.','The .75m articulation bound is geometric, not a measured complete dynamic gait envelope.'])
    (OUT/'clearance.json').write_text(json.dumps(result));print('Scene errors',errors);print('Sites',sites);print('Historical',result['historical'])
if __name__=='__main__':main()
