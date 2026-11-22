"""Bounded candidate-aligned thermal evidence, independent of mapping and control.

Geometry associations are not semantic detections. In particular, contextual
means a visible access-path direction, never a verified room behind a wall.
"""
import copy
import hashlib
import json
import math
from collections import OrderedDict
import cv2
import numpy as np
from active_core import ray
from semantic_core import digest,_object


def project(point,camera):
    p=np.asarray(camera['rotation']).T@(np.asarray(point)-np.asarray(camera['origin']))
    if p[2]<=.15:return None
    uv=np.asarray(camera['K'])@p;u,v=uv[:2]/uv[2]
    if not(6<=u<camera['width']-6 and 6<=v<camera['height']-6):return None
    return float(u),float(v),float(p[2])


def clear_ray(point,camera,occ,meta):
    def cell(p):return tuple(np.floor((np.asarray(p[:2])-meta['origin'])/meta['resolution']).astype(int))
    return all(0<=x<occ.shape[1] and 0<=y<occ.shape[0] and occ[y,x]==0 for x,y in ray(cell(camera['origin']),cell(point)))


def depth_buffer(points,camera):
    h,w=camera['height'],camera['width'];depth=np.full((h,w),np.inf,np.float32)
    if points is None or not len(points):return depth
    local=(np.asarray(points)-np.asarray(camera['origin']))@np.asarray(camera['rotation'])
    local=local[np.all(np.isfinite(local),axis=1)&(local[:,2]>.15)]
    uv=local@np.asarray(camera['K']).T;uv=uv[:,:2]/local[:,2,None]
    valid=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    pixels=uv[valid].astype(int);np.minimum.at(depth,(pixels[:,1],pixels[:,0]),local[valid,2])
    return depth


def depth_check(depth,pixel,direct=False):
    u,v,z=pixel;x,y=int(u),int(v)
    local=depth[max(0,y-2):y+3,max(0,x-2):x+3];values=local[np.isfinite(local)]
    if len(values) and float(values.min())<z-.35:return False
    return bool(len(values) and np.any(np.abs(values-z)<=.35)) if direct else True


class SpatialVisualMemory:
    def __init__(self,max_regions=24,frames_per_region=3,max_age=180.,max_frames=48):
        self.max_regions=max_regions;self.per_region=frames_per_region;self.max_age=max_age;self.max_frames=max_frames
        self.regions=OrderedDict();self.frames=OrderedDict();self.session=None;self.last_stamp=None

    def reset(self,session):self.regions.clear();self.frames.clear();self.session=session;self.last_stamp=None

    def ingest(self,rgb,context,camera,occ,points=None,scan_stamp=None,image_path=None):
        session=context['session_id'];t=float(camera['stamp'])
        if session!=self.session or (self.last_stamp is not None and t<self.last_stamp):self.reset(session)
        valid=abs(t-context['stamp'])<=3. and (scan_stamp is None or abs(t-scan_stamp)<=.2)
        pose=context.get('robot_pose');body=camera.get('body_pose')
        if pose and body:
            valid=valid and math.dist(pose[:2],body[:2])<=.25 and abs(math.atan2(math.sin(pose[2]-body[2]),math.cos(pose[2]-body[2])))<=.18
        frame_id='F_'+digest([session,t,hashlib.sha256(rgb.tobytes()).hexdigest()])
        if not valid:return dict(frame_id=frame_id,valid=False,reason='image_map_scan_or_pose_mismatch',associations=[])
        self.last_stamp=t
        depth=depth_buffer(points,camera);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);rows=[]
        frame=dict(frame_id=frame_id,stamp=t,camera=copy.deepcopy(camera),image_path=image_path,rgb=rgb.copy(),map_version=context['map_version'])
        self.frames[frame_id]=frame;self.frames.move_to_end(frame_id)
        for region in context['regions']:
            association=None;world=region.get('world')
            if world:
                # Surface support at the actual safe observation position.
                target=[world[0],world[1],world[2]+.02];pixel=project(target,camera)
                if pixel and clear_ray(target,camera,occ,context['grid']) and depth_check(depth,pixel,True):
                    association=dict(evidence_type='direct',world=target,pixel=list(pixel[:2]),basis='measured visible support at candidate position; not whole-region visibility')
            if association is None:
                # Check real A* access waypoints, not a straight goal bearing.
                # A visible path context is NOT an automatically detected door.
                options=[]
                for point in region.get('path',[]):
                    if math.dist(point[:2],camera['origin'][:2])<1.2:continue
                    # Stored access path is ground+0.12m. Anchor the visible
                    # ground support, not an unsupported point at chest height.
                    target=[point[0],point[1],point[2]-.10];pixel=project(target,camera)
                    if not pixel or not clear_ray(target,camera,occ,context['grid']) or not depth_check(depth,pixel,True):continue
                    u,v=map(int,pixel[:2]);patch=gray[max(0,v-32):v+33,max(0,u-40):u+41]
                    if patch.size<100 or float(patch.std())<4. or np.mean(cv2.Canny(patch,30,90)>0)<.01:continue
                    options.append((math.dist(point[:2],camera['origin'][:2]),target,pixel))
                if options:
                    _,target,pixel=max(options,key=lambda a:a[0])
                    association=dict(evidence_type='contextual',world=target,pixel=list(pixel[:2]),basis='measured visible A* access-path support plus surrounding thermal context; hidden candidate/room NOT observed')
            if association:
                association.update(region_id=region['id'],candidate_id=region.get('candidate_id'),frame_id=frame_id,stamp=t,scan_stamp=scan_stamp,source_map_version=context['map_version'],depth_available=bool(np.isfinite(depth).any()),geometry_signature=region['geometry_signature'],candidate_world=region.get('world'),valid=True)
                rows.append(association);entries=self.regions.setdefault(region['id'],[])
                entries[:]=[e for e in entries if e['frame_id']!=frame_id]
                entries.append(association);entries[:]=entries[-self.per_region:];self.regions.move_to_end(region['id'])
        while len(self.regions)>self.max_regions:self.regions.popitem(last=False)
        while len(self.frames)>self.max_frames:self.frames.popitem(last=False)
        return dict(frame_id=frame_id,valid=True,reason='geometrically_checked_not_semantically_verified',associations=rows)

    def retrieve(self,region,now,occ,meta):
        kept=[]
        for e in self.regions.get(region['id'],[]):
            f=self.frames.get(e['frame_id'])
            if not f or not 0<=now-e['stamp']<=self.max_age:continue
            same=region.get('world') and math.dist(e['world'][:2],region['world'][:2])<=.25
            through_path=any(math.dist(e['world'][:2],p[:2])<=.4 for p in region.get('path',[]))
            if not((e['evidence_type']=='direct' and same) or through_path) or not clear_ray(e['world'],f['camera'],occ,meta):continue
            entry=copy.deepcopy(e)
            if entry['evidence_type']=='direct' and not same:
                entry.update(evidence_type='contextual',basis='historical measured access support on current A* path; current candidate/room NOT directly observed')
            entry.update(current_geometry_signature=region['geometry_signature'],geometry_revalidated=region['geometry_signature']!=e['geometry_signature'])
            kept.append(entry)
        return sorted(kept,key=lambda e:(e['evidence_type']=='direct',e['stamp']),reverse=True)[:self.per_region]

    def decision(self,context,camera,occ):
        regions=copy.deepcopy(context['regions']);images=[]
        for region in regions:
            region['evidence']=self.retrieve(region,float(camera['stamp']),occ,context['grid'])
            region['evidence_type']=region['evidence'][0]['evidence_type'] if region['evidence'] else 'unavailable'
            for e in region['evidence'][:1]:
                frame=self.frames[e['frame_id']];rgb=frame['rgb'];u,v=map(int,e['pixel'])
                x0,y0=max(0,u-64),max(0,v-96);x1,y1=min(rgb.shape[1],u+65),min(rgb.shape[0],v+53)
                crop=rgb[y0:y1,x0:x1].copy()
                cv2.circle(crop,(u-x0,v-y0),4,(0,255,255),1)
                label=region['id']+' / '+e['frame_id']+' / '+e['evidence_type']
                images.append(dict(label=label,region_id=region['id'],frame_id=e['frame_id'],roi=[x0,y0,x1,y1],rgb=crop))
        for region in regions:
            for evidence in region['evidence']:
                evidence['shared_with']=[other['id'] for other in regions if other['id']!=region['id'] and any(e['frame_id']==evidence['frame_id'] and math.dist(e['pixel'],evidence['pixel'])<24. for e in other['evidence'])]
        return dict(regions=regions,images=images,history=context.get('search_history',[]),target_summary=context.get('target_summary','Unique target count unavailable; do not stop on one visible person.'))


def validate_selection(content,regions):
    d=json.loads(content,object_pairs_hook=_object,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))
    if not isinstance(d,dict) or set(d)!={'selected_region_id','reason','evidence_type','confidence','evidence_refs'}:raise ValueError('selection_schema')
    if not isinstance(d['reason'],str) or len(d['reason'])>400:raise ValueError('selection_reason')
    if d['confidence'] not in ('low','medium','high'):raise ValueError('confidence_label')
    refs=d['evidence_refs']
    if not isinstance(refs,list) or len(refs)>3 or any(not isinstance(v,str) for v in refs):raise ValueError('evidence_refs')
    if d['selected_region_id'] is None:
        if d['evidence_type']!='unavailable' or d['confidence']!='low' or refs:raise ValueError('uncertain_schema')
        return d
    matches=[r for r in regions if r['id']==d['selected_region_id']]
    if len(matches)!=1:raise ValueError('unknown_region_id')
    if d['evidence_type'] not in ('direct','contextual') or not refs:raise ValueError('unsupported_evidence')
    supported={e['frame_id'] for e in matches[0].get('evidence',[]) if e.get('valid') and e['evidence_type']==d['evidence_type']}
    if not set(refs)<=supported:raise ValueError('wrong_region_or_frame_evidence')
    return d


def selection_prompt(context,decision):
    # World coordinates stay in the local audit record. Model gets explicit
    # relative geometry and candidate-specific evidence, not coordinate output.
    rows=[]
    for r in decision['regions']:
        rows.append({k:r.get(k) for k in ('id','candidate_id','distance_m','bearing_rad','path_m','predicted_gain_m2','observed_fraction','history','evidence_type')})
        rows[-1]['evidence']=[{k:e[k] for k in ('frame_id','stamp','evidence_type','basis','shared_with') if k in e} for e in r.get('evidence',[])[:3]]
    history=[]
    for row in decision.get('history',[])[-4:]:
        if not isinstance(row,dict):continue
        summary={k:row[k] for k in ('region_id','action','success','effective','actual_gain_m2','sim_elapsed','reason') if k in row}
        if 'reason' in summary:summary['reason']=str(summary['reason'])[:160]
        history.append(summary)
    return dict(task=context['task'],map_version=context['map_version'],regions=rows,history=history,target_summary=decision['target_summary'])
