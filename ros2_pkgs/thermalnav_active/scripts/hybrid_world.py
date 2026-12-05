"""Sensor-only sparse 3D search world; independent of the 2D navigation map.

Single-target joint distribution: absent + unallocated support + site/posture/size.
No simulator imports, semantic labels, target count or evaluator input.
"""
import importlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict,deque
from search_belief import novel_view


def native():
    try:return importlib.import_module('_thermalnav_world3d')
    except ImportError:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'build/thermalnav_active'))
        return importlib.import_module('_thermalnav_world3d')


def entropy(p):
    p=np.clip(p,1e-15,1-1e-15)
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def utility(mass,pd,false_positive=.01):
    """Binary detection-event MI in nats, including absent/unallocated states.

    Unallocated mass has no predicted observability. This is a conservative
    finite-support approximation, not entropy of a continuous location density.
    """
    mass=np.asarray(mass);pd=np.asarray(pd);r=false_positive+(1-false_positive)*pd
    rest=max(0.,1-float(mass.sum()))
    expected=float(mass@r+rest*false_positive)
    return dict(detection_gain=float(mass@pd),information_gain=float(entropy(expected)-mass@entropy(r)-rest*entropy(false_positive)))


def query(world,hypotheses,camera,cfg,model=None):
    # Metrics: FOV, transmitted/visible surface, any occupied ray, any unknown
    # ray, effective projected area, range, azimuth, query ms. Occupied/unknown
    # events can overlap; these diagnostic marginals are not a partition.
    start=time.perf_counter();model=model or cfg.get('model','geometry')
    origin,R,K,width,height=camera
    if not len(hypotheses):return np.empty(0),np.empty((0,8)),0.
    prob=model in ('probabilistic','geometry','thermal_proxy')
    metrics=world.visibility(origin,R,K,width,height,hypotheses,int(cfg.get('surface_samples',4)),prob,float(cfg.get('range_m',12.)))
    distance=metrics[:,5];base=float(cfg.get('pd_max',.8))
    if model in ('2d_constant','2d_distance_decay'):
        # Constant/distance-only PD ablation inside the 3D frustum. The existing
        # 2D shadow remains the actual
        # occupancy-aware 2D baseline in planner diagnostics.
        pd=base*metrics[:,0]
        if model=='2d_distance_decay':pd*=np.exp(-distance/float(cfg.get('distance_scale_m',10.)))
    elif model in ('deterministic','probabilistic'):pd=base*metrics[:,1]
    elif model in ('geometry','thermal_proxy'):
        pd=base*metrics[:,1]*np.exp(-distance/float(cfg.get('distance_scale_m',10.)))
        pd*=1-np.exp(-metrics[:,4]/float(cfg.get('area_scale_px',400.)))
        pd*=float(cfg.get('side_floor',.5))+(1-float(cfg.get('side_floor',.5)))*np.cos(metrics[:,6])**2
        if model=='thermal_proxy':
            # Background is measured at support sites. Unknown target intensity
            # is a configured distribution in raw sensor units, never GT heat.
            support=hypotheses[:,:3].copy();support[:,2]-=hypotheses[:,5]/2+world.stats()['resolution']/2
            heat=world.values(support);valid=heat[:,5]>0
            sigma=np.sqrt(heat[:,4]+float(cfg.get('target_heat_std',4000.))**2+float(cfg.get('heat_noise_std',1000.))**2)
            contrast=np.abs(float(cfg.get('target_heat_mean',40000.))-heat[:,3])/sigma
            pd[valid]*=1-np.exp(-.5*contrast[valid]**2)
    else:raise ValueError('unknown hybrid observation model '+model)
    return np.clip(pd,0,1),metrics,(time.perf_counter()-start)*1000


def fuse_thermal(world,points,scan_stamp,image,cfg):
    """Only synchronized measured endpoints, depth-buffered and ray-checked."""
    if abs(scan_stamp-image['stamp'])>float(cfg.get('sync_s',.1)):return 0
    pixels=np.asarray(image['image']);origin,R,K,width,height=image['camera']
    if pixels.shape!=(height,width) or pixels.dtype!=np.uint16:return 0
    points=np.asarray(points);opt=(points-origin)@R
    mask=np.isfinite(opt).all(axis=1)&(opt[:,2]>.05)
    points=points[mask];opt=opt[mask]
    if not len(points):return 0
    # CameraInfo must describe rectified input. Nonzero distortion is rejected
    # by the runtime rather than silently projecting a distorted image with K.
    uv=opt@K.T;uv=np.floor(uv[:,:2]/uv[:,2:]).astype(int)
    mask=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    points,opt,uv=points[mask],opt[mask],uv[mask]
    order=np.argsort(opt[:,2]);nearest={};samples={};res=world.stats()['resolution']
    depth_tolerance=float(cfg.get('depth_tolerance_m',res*1.5))
    for j in order:
        u,v=uv[j];z=opt[j,2];pixel=(int(u),int(v))
        if pixel not in nearest:nearest[pixel]=z
        if z-nearest[pixel]>depth_tolerance or pixels[v,u]==0:continue
        ray=world.trace(origin,points[j])
        if not ray['visible']:continue
        key=tuple(np.floor(points[j]/res).astype(int))
        samples.setdefault(key,[]).append(float(pixels[v,u]))
    if not samples:return 0
    p=np.array([(np.array(k)+.5)*res for k in samples])
    return world.fuse(p,np.array([np.mean(v) for v in samples.values()]),image['stamp'])


POSTURES=(('standing',(.45,.30,1.70)),('sitting',(.55,.55,1.10)),('lying',(1.70,.55,.35)),('uncertain',(.80,.80,.85)))
class StructuredBelief:
    def __init__(self,cfg):
        self.cfg=cfg
        if not 0<=float(cfg.get('false_positive',.01))<1:raise ValueError('false positive probability')
        if float(cfg.get('unseen_support_area_m2',100.))<=0:raise ValueError('support prior area')
        prior=float(cfg.get('existence_prior',.5))
        if not 0<prior<1:raise ValueError('existence prior')
        self.absent=1-prior;self.unallocated=prior;self.hyp=np.empty((0,7));self.mass=np.empty(0)
        self.C=np.empty(0);self.E=np.empty(0);self.labels=[];self.sites=set();self.pending={};self.history=[];self.opportunities=[];self.last={};self.accepted=set();self.repeat_keys=set()
    def add_support(self,world,delta):
        spacing=float(self.cfg.get('support_spacing_m',1.));res=world.stats()['resolution']
        # Upward horizontal measured surfaces: a horizontal 3x3 occupied patch
        # and observed clearance above it. No target-specific semantic input.
        keys=delta[delta[:,3]>=math.log(.65/.35),:3].astype(int)
        for k in keys:
            p=(k+.5)*res
            if not float(self.cfg.get('support_min_z',-.2))<=p[2]<=float(self.cfg.get('support_max_z',1.1)):continue
            site=tuple(np.floor(p/spacing).astype(int))
            if site in self.sites:continue
            patch=np.array([p+np.array([x*res,y*res,0]) for x in (-1,0,1) for y in (-1,0,1)])
            above=p+np.array([0,0,res*2])
            if np.count_nonzero(world.values(patch)[:,0]>=.65)<7 or world.values(above[None,:])[0,0]>.35:continue
            self.sites.add(site)
            allocated=min(self.unallocated,self.unallocated*spacing**2/float(self.cfg.get('unseen_support_area_m2',100.)))
            self.unallocated-=allocated
            weights=np.asarray(self.cfg.get('posture_prior',[.4,.25,.25,.1]),float);weights/=weights.sum()
            sizes=self.cfg.get('size_scales',[.85,1.15]);yaws=self.cfg.get('yaw_samples',[0.,math.pi/2])
            rows=[];mass=[]
            for i,(label,shape) in enumerate(POSTURES):
                for scale in sizes:
                    for yaw in yaws:
                        size=np.array(shape)*scale;center=p+[0,0,res/2+size[2]/2]
                        rows.append([*center,*size,yaw]);mass.append(allocated*weights[i]/len(sizes)/len(yaws));self.labels.append(label)
            self.hyp=np.vstack((self.hyp,rows));self.mass=np.r_[self.mass,mass];self.C=np.r_[self.C,np.zeros(len(rows))];self.E=np.r_[self.E,np.zeros(len(rows))]
    def observe(self,world,image):
        origin,R,*_=image['camera'];key=(image['stamp'],image['frame'])
        timeout=float(self.cfg.get('timeout_s',1.))
        self.pending={k:v for k,v in self.pending.items() if image['stamp']-k[0]<=timeout}
        if key in self.pending or key in self.accepted:return
        repeated=not novel_view(origin,R,self.history,float(self.cfg.get('novel_translation_m',.5)),math.radians(float(self.cfg.get('novel_rotation_deg',15.))))
        pd,metrics,ms=query(world,self.hyp,image['camera'],self.cfg)
        if novel_view(origin,R,self.opportunities,float(self.cfg.get('novel_translation_m',.5)),math.radians(float(self.cfg.get('novel_rotation_deg',15.)))):
            self.C+=pd;self.opportunities.append((np.array(origin),np.array(R)))
        self.pending[key]=(pd,np.array(origin),np.array(R))
        if repeated:self.repeat_keys.add(key)
        self.repeat_keys.intersection_update(self.pending)
        self.last=dict(status='opportunity',visibility_ms=ms)
    def detection(self,packet,now):
        key=(packet.get('image_stamp'),packet.get('optical_frame'));status=packet.get('status')
        if not isinstance(key[0],(int,float)) or not 0<=now-key[0]<=float(self.cfg.get('timeout_s',1.)):
            self.last=dict(status=status,reason='expired',belief_changed=False);return 'expired'
        if key not in self.pending or key in self.accepted:return 'unmatched_or_duplicate'
        if status not in ('valid_no_detection','detected'):
            self.last=dict(status=status,belief_changed=False);return 'retryable_failure'
        if key in self.repeat_keys:
            self.last=dict(status=status,reason='duplicate_view',belief_changed=False,localized=False)
            self.pending.pop(key);self.repeat_keys.discard(key);self.accepted.add(key);return 'duplicate_view'
        pd,origin,R=self.pending[key];f=float(self.cfg.get('false_positive',.01))
        if status=='valid_no_detection':like=(1-f)*(1-pd);outside=absent=1-f
        else:
            reports=packet.get('detections',[])
            localized=next((d for d in reports if 'position' in d and 'covariance' in d and d.get('frame_id',d.get('frame'))==self.cfg.get('world_frame','odom')),None)
            if localized is None:
                # A valid binary positive event changes existence through its
                # likelihood, without inventing a measurement or covariance.
                like=f+(1-f)*pd;outside=absent=f
            else:
                try:z=np.asarray(localized['position'],float);cov=np.asarray(localized['covariance'],float).reshape(3,3)
                except (ValueError,TypeError):
                    self.last=dict(status='detected',localized=False,belief_changed=False,reason='invalid_localization');return 'invalid_localization'
                if z.shape!=(3,) or not np.isfinite(z).all() or not np.isfinite(cov).all() or not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0:
                    self.last=dict(status='detected',localized=False,belief_changed=False,reason='invalid_localization');return 'invalid_localization'
                cov=cov+np.eye(3)*float(self.cfg.get('position_model_std_m',.4))**2
                d=self.hyp[:,:3]-z;density=np.exp(-.5*np.einsum('ni,ij,nj->n',d,np.linalg.inv(cov),d))/math.sqrt((2*math.pi)**3*np.linalg.det(cov))
                clutter=1/float(self.cfg.get('clutter_volume_m3',1000.));like=f*clutter+(1-f)*pd*density;absent=outside=f*clutter
        norm=float(self.mass@like+self.absent*absent+self.unallocated*outside)
        if norm<=0 or not np.isfinite(norm):return 'impossible_event'
        self.mass*=like/norm;self.absent*=absent/norm;self.unallocated*=outside/norm;self.E+=pd
        self.accepted.add(key);self.pending.pop(key);self.history.append((origin,R))
        self.last=dict(image_stamp=key[0],measurement=localized if status=='detected' else None,status=status,localized=status=='detected' and localized is not None if status=='detected' else False,belief_changed=True,existence=1-self.absent)
        return 'accepted'
    def snapshot(self):
        return dict(hyp=self.hyp,mass=self.mass,C=self.C,E=self.E,absent=self.absent,unallocated=self.unallocated,history=self.history,labels=self.labels,last=self.last)


class Journal:
    """Immutable changed-cell chunks, shared by mapping and NBV processes.

    Each solve reads only chunks newer than its cached version. Run-scoped files
    are working map storage, not logs; remove the run directory after shutdown.
    """
    def __init__(self,path):self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.index=0
    def write(self,world,belief,delta):
        self.index+=1;p=self.path/f'{self.index:08d}.npz'
        if len(delta):delta=delta[np.lexsort((delta[:,2],delta[:,1],delta[:,0]))]
        np.savez_compressed(p,delta=delta,**{k:v for k,v in belief.snapshot().items() if k in ('hyp','mass','C','E','absent','unallocated')})
        return dict(directory=str(self.path),index=self.index,version=world.stats()['version'],resolution=world.stats()['resolution'],history=belief.history)

_CACHE={}
def load_snapshot(ref,threads=4):
    path=ref['directory'];entry=_CACHE.get(path)
    if entry is None or entry[1]>ref['index']:
        entry=[native().World3D(ref['resolution'],threads),0,None];_CACHE.clear();_CACHE[path]=entry
    for index in range(entry[1]+1,ref['index']+1):
        with np.load(Path(path)/f'{index:08d}.npz') as data:
            entry[0].apply(data['delta'],ref['version']);entry[2]={k:data[k].copy() for k in ('hyp','mass','C','E','absent','unallocated')}
        entry[1]=index
    return entry[0],entry[2]

_WORK=None
_TIMES=defaultdict(lambda:deque(maxlen=512))
_OUTCOMES=Counter()
def update(cfg,path,scan,images,packets,now,display):
    global _WORK
    if _WORK is None:_WORK=(native().World3D(float(cfg.get('resolution_m',.1)),int(cfg.get('threads',4))),StructuredBelief(cfg),Journal(path),None,[])
    world,belief,journal,last_scan,waiting=_WORK;timing={};start=time.perf_counter()
    if scan is not None:
        points,origin,stamp=scan;world.integrate(points,origin,stamp,float(cfg.get('min_range_m',.25)),float(cfg.get('range_m',12.)));last_scan=scan
    timing['occupancy_ms']=(time.perf_counter()-start)*1000
    delta=world.delta();start=time.perf_counter()
    if cfg.get('belief',True):belief.add_support(world,delta)
    timing['support_ms']=(time.perf_counter()-start)*1000;timing['thermal_ms']=0.;timing['visibility_ms']=0.;fused=0
    for image in images:
        source=image.get('scan') or last_scan
        start=time.perf_counter()
        if cfg.get('thermal',True) and source is not None:fused+=fuse_thermal(world,source[0],source[2],image,cfg)
        timing['thermal_ms']+=(time.perf_counter()-start)*1000;start=time.perf_counter()
        if cfg.get('belief',True):belief.observe(world,image)
        timing['visibility_ms']+=(time.perf_counter()-start)*1000
    timing['thermal_and_visibility_ms']=timing['thermal_ms']+timing['visibility_ms'];start=time.perf_counter()
    packets=waiting+packets
    waiting=[];outcomes=[]
    if cfg.get('belief',True) and cfg.get('update_belief',True):
        for p in packets:
            outcome=belief.detection(p,now);outcomes.append(outcome)
            if outcome=='accepted':_OUTCOMES['accepted_'+p['status']]+=1
            if outcome=='unmatched_or_duplicate' and (p.get('image_stamp'),p.get('optical_frame')) not in belief.accepted and 0<=now-p.get('image_stamp',-1)<=float(cfg.get('timeout_s',1.)):waiting.append(p)
    waiting=waiting[-64:]
    timing['belief_ms']=(time.perf_counter()-start)*1000
    delta=np.vstack((delta,world.delta()));ref=journal.write(world,belief,delta)
    bounds=[(delta[:,:3].min(axis=0)*cfg.get('resolution_m',.1)).tolist(),((delta[:,:3].max(axis=0)+1)*cfg.get('resolution_m',.1)).tolist()] if len(delta) else None
    visual=None
    if display and last_scan is not None:
        visual=dict(surface=world.occupied(last_scan[1],float(cfg.get('display_range_m',15)),int(cfg.get('display_stride',2))),hyp=belief.hyp,mass=belief.mass,C=belief.C,E=belief.E)
    _OUTCOMES.update(outcomes)
    for key,ms in timing.items():
        if (key=='occupancy_ms' and scan is not None) or (key in ('thermal_ms','visibility_ms') and images) or (key=='belief_ms' and packets):_TIMES[key].append(ms)
    performance={key:dict(p50_ms=float(np.percentile(v,50)),p95_ms=float(np.percentile(v,95)),count=len(v)) for key,v in _TIMES.items() if v}
    _WORK=(world,belief,journal,last_scan,waiting)
    return dict(ref=ref,stats=dict(world.stats(),**timing,thermal_fused=fused,changed_bounds=bounds,belief_states=len(belief.mass),existence=1-belief.absent,last_observation=belief.last,outcomes=outcomes,outcome_counts=dict(_OUTCOMES),performance=performance,snapshot_index=ref['index'],thermal_source=cfg.get('thermal_source','synthetic_l16_raw'),observation_model_uncalibrated=True),visual=visual)
