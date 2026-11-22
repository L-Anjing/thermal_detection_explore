"""Single-flight ROSE2 proposals: simulation scheduling, wall-clock deadlines."""
import time,uuid,os,hashlib
from pathlib import Path
import numpy as np,cv2

class ROSE2Bridge:
    def __init__(self,cfg):
        self.cfg=cfg;self.directory=Path(cfg['rose2_bridge_directory']);self.inputs=self.directory/'inputs';self.results=self.directory/'results';self.inputs.mkdir(parents=True,exist_ok=True);self.results.mkdir(parents=True,exist_ok=True)
        self.session=uuid.uuid4().hex;self.version=0;self.received=0;self.sent_at=-1e9;self.sent_sim=-1e9;self.checked_sim=-1e9;self.sent_hash=None;self.sent_occ=None;self.sent_frame=None;self.pending=False;self.expired=False;self.raw=None;self.accepted_occ=None;self.accepted_sim=-1.;self.portal_event=False
        self.stats=dict(requests=0,responses=0,failures=0,stale=0,timeouts=0,skipped_unchanged=0,source='provisional_known_free',error='waiting for measured geometry',clock='simulation',update_interval_s=cfg.get('rose2_update_interval_s',10.))
    def notify_portal(self):self.portal_event=True
    def update(self,grid,occ):
        changed=False;path=self.results/'response.npz';sim=float(grid.last_scan);wall=time.monotonic()
        if self.pending and not self.expired and wall-self.sent_at>self.cfg.get('rose2_timeout_wall_s',30.):
            self.expired=True;self.stats['timeouts']+=1;self.stats['error']='ROSE2 timeout; retaining last valid topology'
        if path.exists():
            try:
                with np.load(path,allow_pickle=False) as d:
                    version=int(d['version'])
                    if str(d['session'].item())==self.session and version>self.received:
                        self.received=version;self.stats['responses']+=1
                        if not self.pending or version!=self.version:
                            self.stats['stale']+=1
                        else:
                            self.pending=False
                            coordinates=(d['labels'].shape==occ.shape and abs(float(d['resolution'])-grid.res)<1e-7 and np.allclose(d['origin'],[grid.origin,grid.origin]) and str(d['frame_id'].item())=='odom')
                            if not coordinates:raise ValueError('ROSE2 coordinate mismatch')
                            binding=(abs(float(d['stamp'])-self.sent_sim)<1e-6 and ('map_version' not in d or int(d['map_version'])==self.sent_frame) and ('map_hash' not in d or str(d['map_hash'].item())==self.sent_hash))
                            old_obstacles=(self.sent_occ==0)&(occ==100)
                            structural_change=float(old_obstacles.sum())/max(1,np.count_nonzero(self.sent_occ==0))
                            stale=self.expired or not binding or sim-self.sent_sim>self.cfg.get('rose2_result_max_age_sim_s',30.) or structural_change>self.cfg.get('rose2_max_obstacle_change_fraction',.05)
                            self.stats.update(seconds=float(d['seconds']),raw_rooms=int(d['raw_rooms']),source_stamp=float(d['stamp']),request_map_version=self.sent_frame)
                            if stale:self.stats['stale']+=1;self.stats['error']='stale or mismatched proposal; retaining last valid topology'
                            elif bool(d['success']):
                                self.raw=d['labels'].copy();self.accepted_occ=self.sent_occ.copy();self.accepted_sim=self.sent_sim;self.stats.update(source='rose2',error='');changed=True
                            else:self.stats['failures']+=1;self.stats['error']=str(d['error'].item())
            except (ValueError,OSError,KeyError) as error:self.stats['error']=type(error).__name__+': '+str(error)
        interval=self.cfg.get('rose2_update_interval_s',10.);minimum=self.cfg.get('rose2_min_update_interval_s',5.)
        due=sim-self.sent_sim>=interval
        new_free=0. if self.sent_occ is None else float(np.count_nonzero((occ==0)&(self.sent_occ!=0))*grid.res**2)
        early=(new_free>=self.cfg.get('rose2_new_free_area_m2',4.) or self.portal_event) and sim-self.sent_sim>=minimum
        if not self.pending and (due or early) and sim-self.checked_sim>=minimum:
            self.checked_sim=sim;digest=hashlib.sha256(occ.tobytes()).hexdigest()
            if digest==self.sent_hash:self.stats['skipped_unchanged']+=1
            elif np.count_nonzero(occ==0)<12 or np.count_nonzero(occ==100)<3:
                self.stats['error']='waiting for occupied/free geometric support'
            else:
                self.version+=1;tmp=self.inputs/'request.tmp.npz'
                np.savez_compressed(tmp,session=self.session,version=self.version,map_version=grid.frames,map_hash=digest,occ=occ.copy(),resolution=grid.res,origin=[grid.origin,grid.origin],frame_id='odom',stamp=sim)
                os.replace(tmp,self.inputs/'request.npz');self.pending=True;self.expired=False;self.sent_at=wall;self.sent_sim=sim;self.sent_hash=digest;self.sent_occ=occ.copy();self.sent_frame=grid.frames;self.portal_event=False;self.stats['requests']+=1
                self.stats.update(last_trigger='new_free_or_portal' if early and not due else 'periodic',new_free_area_m2=new_free)
        raw=np.where(occ==0,self.raw,0) if self.raw is not None else np.zeros_like(occ,np.int32)
        labels=np.zeros_like(raw,np.int32);kinds={};number=0;minimum_area=self.cfg.get('room_min_provisional_area_m2',.5)/grid.res**2
        for key in np.unique(raw[raw>0]):
            n,cc,sizes,_=cv2.connectedComponentsWithStats((raw==key).astype(np.uint8),connectivity=4)
            for k in range(1,n):
                if sizes[k,cv2.CC_STAT_AREA]<minimum_area:continue
                number+=1;labels[cc==k]=number;kinds[number]='rose2_observed_component'
        n,cc,sizes,_=cv2.connectedComponentsWithStats(((occ==0)&(labels==0)).astype(np.uint8),connectivity=4)
        for k in range(1,n):
            if sizes[k,cv2.CC_STAT_AREA]<minimum_area:continue
            number+=1;labels[cc==k]=number;kinds[number]='provisional_unassigned_known_free'
        assert not np.any(labels[occ!=0])
        self.stats.update(pending=self.pending,regions_from_rose2=sum(v.startswith('rose2') for v in kinds.values()),provisional_regions=sum(v.startswith('provisional') for v in kinds.values()),nonfree_label_cells=0,version=self.received)
        return labels,kinds,changed
