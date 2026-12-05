"""Add bounded target inspection to the existing NBV. No control/map writes."""
import copy
import math
import time
import cv2
import numpy as np
from active_core import ray, wrap
from intent_exploration import ExplorationPlanner
from nbv_planner import NBVViewpoint


def yaw_rotation(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def inspection_gain(grid, body_pose, camera, targets, now, cfg):
    if not camera or (not camera.get('right') and camera.get('modality')!='thermal_monocular_lidar'):
        return 0., []
    native=getattr(grid,'_nbv_native',None)
    if native is not None:return native.inspect(body_pose,camera,targets,now,cfg)
    C=yaw_rotation(body_pose[2])@np.array(camera.get('tilt',np.eye(3)))
    origin=np.array([body_pose[0],body_pose[1],body_pose[3]])+C@np.array(camera['offset'])
    rotation=C@np.array(camera['rotation']);K=np.array(camera['K'])
    occ=grid.occupancy();start=grid.cell(origin);terms=[]
    if not grid.inside(start):
        return 0., []
    for target in targets:
        if target.get('position') is None or not target.get('needs_inspection',True):
            continue
        age=now-target.get('last_position_stamp',-1e9)
        if not 0<=age<=cfg.get('target_max_age_seconds',60.):
            continue
        point=np.array(target['position']);delta=point-origin;distance=float(np.linalg.norm(delta))
        if not cfg.get('inspection_min_range_m',.8)<distance<cfg.get('inspection_max_range_m',8.):
            continue
        visible=True
        for eye in ((camera,) if camera.get('modality')=='thermal_monocular_lidar' else (camera,camera['right'])):
            eye_C=yaw_rotation(body_pose[2])@np.array(eye.get('tilt',np.eye(3)))
            eye_origin=np.array([body_pose[0],body_pose[1],body_pose[3]])+eye_C@np.array(eye['offset'])
            eye_rotation=eye_C@np.array(eye['rotation']);eye_K=np.array(eye['K'],float)
            optical=eye_rotation.T@(point-eye_origin)
            if optical[2]<=.1:
                visible=False;break
            projected,_=cv2.projectPoints(optical.reshape(1,3),np.zeros(3),np.zeros(3),eye_K,np.array(eye.get('distortion',[]),float))
            u,v=projected[0,0]
            if not 3<u<eye['width']-3 or not 3<v<eye['height']-3:
                visible=False;break
            eye_start=grid.cell(eye_origin);end=grid.cell(point)
            if not grid.inside(eye_start) or not grid.inside(end) or any(occ[y,x]!=0 for x,y in list(ray(eye_start,end))[:-1]):
                visible=False;break
        if not visible:continue
        direction=(origin-point)/distance
        angles=[]
        for view in target.get('views',[]):
            previous=np.array(view['origin'])-point if 'origin' in view else np.array(view['direction'])
            previous/=max(1e-9,np.linalg.norm(previous))
            angles.append(math.acos(float(np.clip(direction@previous,-1,1))))
        novelty=min(1.,min(angles)/.6) if angles else 1.
        covariance=np.array(target['covariance'])
        sigma=math.sqrt(max(0.,float(np.linalg.eigvalsh(covariance).max())))
        uncertainty=.35+.65*min(1.,sigma/cfg.get('target_reliable_sigma_m',.8))
        remaining=max(0.,1-target.get('inspection_count',0)/cfg.get('target_required_views',3))
        freshness=math.exp(-age/cfg.get('target_max_age_seconds',60.))
        weight=float(np.clip(target['confidence'],0.,1.))*uncertainty*remaining*freshness
        preferred=cfg.get('inspection_preferred_range_m',3.)
        quality=math.exp(-.5*((distance-preferred)/2.5)**2)
        # Disparity-limited observation quality from actual calibrated baseline.
        quality*=min(1.,4./distance) if camera.get('modality')=='thermal_monocular_lidar' else min(1.,float(camera['baseline_m'])*K[0,0]/max(1.,distance*4.))
        value=weight*quality*novelty
        terms.append(dict(target_id=target['target_id'],weight=weight,visibility=1.,stereo_visibility=bool(camera.get("right")),observation_modality=camera.get("modality","thermal_stereo"),quality=quality,
                          novelty=novelty,uncertainty_sigma_m=sigma,remaining=remaining,gain=value))
    return sum(t['gain'] for t in terms),terms


class TargetAwareNBV(ExplorationPlanner):
    def __init__(self,config,**kwargs):
        super().__init__(config,**kwargs)
        self.target_packet=None;self.target_receive_rejections=0
        self.target_grid=None;self.target_pose=None;self.extra_count=0
        self.version='target_aware_engineering_v1'
        self.motion_state=(0.,0.);self.thermal_cache={}
        from thermal_centric import MODES
        if self.cfg.get('thermal_centric_mode','baseline') not in MODES:raise ValueError('invalid thermal_centric_mode')
        if self.cfg.get('region_by_region_enabled',False):
            from region_exploration import RegionExploration
            self.cfg.setdefault('region_logical_radius_m',8.)
            self.room_manager=RegionExploration(self.cfg,self.clock)

    def accept_targets(self,packet):
        now=self.clock()
        if packet.get('frame')!='odom' or not 0<=now-float(packet.get('stamp',-1e9))<=self.cfg.get('target_packet_max_age_seconds',3.):
            self.target_receive_rejections+=1;return False
        if self.target_packet and packet['stamp']<=self.target_packet['stamp']:
            return False
        camera=packet.get('camera',{})
        try:
            for eye in ((camera,) if camera.get('modality')=='thermal_monocular_lidar' else (camera,camera['right'])):
                assert np.array(eye['rotation']).shape==(3,3) and np.array(eye['K']).shape==(3,3)
                assert np.array(eye['offset']).shape==(3,)
                assert all(np.isfinite(np.array(eye[k])).all() for k in ('offset','rotation','K'))
                assert eye['K'][0][0]>0 and eye['K'][1][1]>0 and eye['width']>0 and eye['height']>0
                if 'tilt' in eye:
                    assert np.array(eye['tilt']).shape==(3,3) and np.isfinite(eye['tilt']).all()
                assert np.isfinite(eye.get('distortion',[])).all()
            if camera.get('modality')=='thermal_monocular_lidar':assert camera.get('localization_method')=='lidar_projection'
            else:assert .01<float(camera['baseline_m'])<1
            assert len(packet['targets'])<=64
            for t in packet['targets']:
                assert 0<=float(t['confidence'])<=1 and 0<=int(t['inspection_count'])<=self.cfg.get('target_required_views',3)
                assert np.isfinite(t['last_seen'])
                if t['position'] is not None:
                    assert np.array(t['position']).shape==(3,) and np.isfinite(t['position']).all()
                    cov=np.array(t['covariance']);assert cov.shape==(3,3) and np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min()>=0
                    assert np.isfinite(t['last_position_stamp']) and t['last_position_stamp']<=packet['stamp']+.01
                for view in t['views']:
                    d=np.array(view['direction']);assert d.shape==(3,) and np.isfinite(d).all() and abs(np.linalg.norm(d)-1)<.01
        except (AssertionError,KeyError,ValueError,TypeError):
            self.target_receive_rejections+=1;return False
        self.target_packet=copy.deepcopy(packet);return True

    def target_inputs(self):
        p=self.target_packet
        if not p or not 0<=self.clock()-p['stamp']<=self.cfg.get('target_packet_max_age_seconds',3.):
            return None,[]
        return p['camera'],p['targets']

    def plan(self,grid,pose,camera_views,policy='exploration',radius=.38):
        backend=self.cfg.get('nbv_backend','python')
        if backend not in ('python','cpp'):raise ValueError('nbv_backend must be python or cpp')
        if backend=='python':return self._plan(grid,pose,camera_views,policy,radius)
        from cpp_nbv import CppSnapshot
        context=CppSnapshot(grid,camera_views,int(self.cfg.get('nbv_cpp_threads',4)),self.room_manager)
        context.cancelled=getattr(self,'cancelled',None)
        grid._nbv_native=context
        try:
            result=self._plan(grid,pose,camera_views,policy,radius)
            if self.cfg.get('detection_shadow',{}).get('enabled',False):
                from detection_shadow import rank_candidates
                try:self.details['detection_shadow']=rank_candidates(self,grid,pose,camera_views)
                except Exception as error:
                    from cpp_nbv import PlanningCancelled
                    if isinstance(error,PlanningCancelled):raise
                    self.details['detection_shadow']=dict(enabled=True,state='ERROR',error=str(error))
            if self.cfg.get('hybrid_world',{}).get('enabled',False) and self.cfg['hybrid_world'].get('shadow',True):
                from hybrid_shadow import rank_candidates as rank_hybrid
                try:self.details['hybrid_shadow']=rank_hybrid(self,grid,pose,camera_views)
                except Exception as error:
                    from cpp_nbv import PlanningCancelled
                    if isinstance(error,PlanningCancelled):raise
                    self.details['hybrid_shadow']=dict(state='ERROR',error=str(error),shadow_mode=True)
            return result
        finally:
            self.details['cpp_core']=dict(context.stats)
            del grid._nbv_native

    def _plan(self,grid,pose,camera_views,policy='exploration',radius=.38):
        started=time.perf_counter();self.thermal_cache={}
        if getattr(grid,'footprint',None) is not None:grid.navigation_pose=tuple(pose)
        self.target_grid=grid;self.target_pose=pose;self.extra_count=0;self.original_views=camera_views
        m=self.room_manager
        if getattr(grid,'footprint',None) is not None and not grid.footprint.pose_free(grid,pose):
            self.state='MAP_INSUFFICIENT';self.reason='actual rectangular footprint lacks measured Free clearance';return None
        if self.cfg.get('region_by_region_enabled',False):
            m.grid=grid
            camera,targets=self.target_inputs();m.set_targets(targets,camera is not None)
        result=super().plan(grid,pose,camera_views,policy,radius)
        if self.cfg.get('region_by_region_enabled',False):
            if self.cfg.get('efficiency_fix_enabled',False) and result is None and m.reason.startswith('GLOBAL_STALLED'):
                self.state='GLOBAL_STALLED';self.reason=m.reason
            if result is None and self.state=='COMPLETE_LOCAL' and any(r.get('status')!='COMPLETED' for r in m.memory.values()):
                self.state='STALLED';self.reason='region memory still contains unresolved coverage/frontiers/targets'
        self.details['nbv_computation_ms']=(time.perf_counter()-started)*1000.
        return result



    def refresh_region_memory(self,grid,pose):
        """Keep executed observation/geometry memory current during long MOVE/LOOK."""
        if not self.cfg.get('region_by_region_enabled',False):return
        from nbv_planner import frontier_clusters
        m=self.room_manager;camera,targets=self.target_inputs()
        m.set_targets(targets,camera is not None)
        m.presence(grid,pose)
        safe=grid.safe(self.cfg.get('room_footprint_radius_m',.38));start=grid.cell(pose)
        reachable=np.zeros(safe.shape,bool)
        if grid.inside(start) and safe[start[1],start[0]]:
            _,labels=cv2.connectedComponents(safe.astype(np.uint8),8);reachable=labels==labels[start[1],start[0]]
        m.update(grid,reachable,frontier_clusters(grid.occupancy(),self.cfg['min_cluster_cells']))
        m.presence(grid,pose)

    def inspect(self,grid,pose,cell,yaw):
        camera,targets=self.target_inputs()
        if self.cfg.get('efficiency_fix_enabled',False):
            targets=[t for t in targets if self.room_manager.inspection_tasks.get(t['target_id'],{}).get('state') in ('ACTIVE_UNRESOLVED','REVISIT_REQUIRED')]
        gain,terms=inspection_gain(grid,self.observation_pose(grid,pose,cell,yaw),camera,targets,self.clock(),self.cfg)
        if self.cfg.get('region_by_region_enabled',False):
            gain=sum(t['gain'] for t in terms)
        return gain,terms

    def score(self,v,grid,pose,clearance,radius):
        accepted=super().score(v,grid,pose,clearance,radius)
        raw,terms=self.inspect(grid,pose,v.cell,v.yaw)
        normalized=raw/(raw+self.cfg.get('inspection_scale',1.))
        weighted=self.cfg.get('inspection_weight',1.2)*normalized
        v.utility+=weighted
        v.components.update(exploration_gain_m2=v.components['expected_gain_m2'],
            normalized_exploration_gain=v.components['gain'],inspection_gain=raw,
            normalized_inspection_gain=normalized,weighted_inspection_gain=weighted,
            inspection_terms=terms,geometry_score=v.components['score'],score=v.utility,
            target_aware_mode=True,geometry_accepted=bool(accepted))
        inspection_ok=(raw>=self.cfg.get('min_inspection_gain',.04) and
                       raw/v.components['time_seconds']>=self.cfg.get('min_inspection_per_second',.0005))
        model=getattr(grid,'footprint',None)
        footprint_ok=model is None or model.route_free(grid,v.path,pose,v.yaw)
        v.components['rectangular_footprint_safe']=bool(footprint_ok)
        if not footprint_ok:v.components['geometry_accepted']=False
        if self.cfg.get('thermal_centric_mode','baseline')!='baseline':
            from thermal_centric import rank
            return bool(rank(self,v,grid,pose,raw) and footprint_ok)
        return (accepted or inspection_ok) and v.utility>self.cfg['min_score'] and footprint_ok

    def _yaws(self,grid,c,pose,cluster,views,occ):
        result=super()._yaws(grid,c,pose,cluster,views,occ)
        camera,targets=self.target_inputs()
        if camera:
            forward=(np.array(camera.get('tilt',np.eye(3)))@np.array(camera['rotation']))[:,2]
            offset_angle=math.atan2(forward[1],forward[0])
            native=getattr(grid,'_nbv_native',None)
            if native is not None:
                result+=native.engine.target_yaws(c,[t['position'] for t in targets if t['position'] is not None and t['needs_inspection']],offset_angle)
                return result
            x,y=grid.world(c)
            for t in targets:
                if t['position'] is not None and t['needs_inspection']:
                    result.append(wrap(math.atan2(t['position'][1]-y,t['position'][0]-x)-offset_angle))
        return result

    def augment_candidates(self,grid,pose,reachable,goal_safe,clusters,occ,safe,clearance,radius):
        camera,targets=self.target_inputs()
        if not camera or any(v.components.get('inspection_gain',0.)>=self.cfg.get('min_inspection_gain',.04) for v in self.candidates):
            return
        start=grid.cell(pose);used={v.cell for v in self.candidates};proposals=[]
        native=getattr(grid,'_nbv_native',None)
        if native is not None:
            forward=(np.array(camera.get('tilt',np.eye(3)))@np.array(camera['rotation']))[:,2]
            offset=math.atan2(forward[1],forward[0]);angles=np.linspace(-math.pi,math.pi,12,endpoint=False)
            samples=np.c_[angles,np.cos(angles),np.sin(angles)].tolist()
            for c,yaw in native.engine.inspection_positions([t['position'] for t in targets if t['position'] is not None and t['needs_inspection']],reachable,goal_safe,list(used),samples,offset):
                c=tuple(c);gain,_=self.inspect(grid,pose,c,yaw)
                if gain>=self.cfg.get('min_inspection_gain',.04):proposals.append((gain/(1+math.dist(c,start)*grid.res),c,yaw))
        else:
            for t in targets:
                if t['position'] is None or not t['needs_inspection']:
                    continue
                p=t['position']
                for distance in (2.,3.5,5.):
                    for angle in np.linspace(-math.pi,math.pi,12,endpoint=False):
                        c=grid.cell((p[0]+distance*math.cos(angle),p[1]+distance*math.sin(angle)))
                        if c in used or not grid.inside(c) or not reachable[c[1],c[0]] or not goal_safe[c[1],c[0]]:
                            continue
                        used.add(c);x,y=grid.world(c)
                        forward=(np.array(camera.get('tilt',np.eye(3)))@np.array(camera['rotation']))[:,2]
                        yaw=wrap(math.atan2(p[1]-y,p[0]-x)-math.atan2(forward[1],forward[0]))
                        gain,_=self.inspect(grid,pose,c,yaw)
                        if gain>=self.cfg.get('min_inspection_gain',.04):
                            proposals.append((gain/(1+math.dist(c,start)*grid.res),c,yaw))
        for _,c,yaw in sorted(proposals,reverse=True)[:self.cfg.get('target_extra_positions',8)]:
            route_safe=goal_safe if goal_safe[start[1],start[0]] else safe
            path=self.plan_path(grid,start,c,route_safe)
            if not path and route_safe is not safe:path=self.plan_path(grid,start,c,safe)
            if not path or self.entry_blocked(grid,pose,path):continue
            v=NBVViewpoint(c,yaw,set(),path,'LOOK' if c==start else 'MOVE')
            if self.is_cooled(v,grid):continue
            v._visibility,endpoint=self.execution_visibility(grid,pose,v,self.original_views,occ)
            accepted=self.score(v,grid,pose,clearance,radius)
            v.components.update(candidate_source='target_inspection',decision_domain='target_inspection',gain_scope='remaining_path_union')
            if accepted:self.candidates.append(v);self.extra_count+=1

    def execution_visibility(self,grid,pose,v,views,occ=None,transit=None):
        self.original_views=views
        result,endpoint=super().execution_visibility(grid,pose,v,views,occ,transit)
        if self.cfg.get('thermal_centric_mode','baseline')!='baseline':
            weights=dict(self.thermal_cache.get(tuple(map(tuple,v.path)),({},set(),set()))[0])
            weights.update({c:1. for c in endpoint[0]})
            v._thermal_weights=weights
        return result,endpoint

    def transit_visibility(self,grid,pose,path,views,occ):
        if self.cfg.get('thermal_centric_mode','baseline')=='baseline':return super().transit_visibility(grid,pose,path,views,occ)
        from thermal_centric import adaptive_samples
        from nbv_planner import predict_visibility
        key=tuple(map(tuple,path))
        if key not in self.thermal_cache:
            weights={};unknown=set();native=getattr(grid,'_nbv_native',None);groups=[];unseen_groups=[];qualities=[]
            if self.cfg.get('transit_observations',True):
                for xy,yaw,quality in adaptive_samples(grid,path,self.cfg):
                    known,unseen=predict_visibility(grid,self.observation_pose_xy(grid,pose,*xy,yaw),views,self.cfg['observation_range'],occ)
                    if native is not None:groups.append(known);unseen_groups.append(unseen);qualities.append(quality)
                    else:
                        for c in known:weights[c]=max(weights.get(c,0.),quality)
                        unknown.update(unseen)
            if native is not None:weights,_,unknown=native.merge_visibility({},groups,unseen_groups,qualities)
            self.thermal_cache[key]=(weights,set(weights),unknown-set(weights))
        _,known,unknown=self.thermal_cache[key]
        return known,unknown

    def select_candidate(self,default,grid,pose):
        route=getattr(self.room_manager,'coverage_route',None)
        if route:route.bind(self,grid,pose)
        if self.cfg.get('thermal_centric_mode','baseline')=='v1_b':
            from thermal_centric import exit_lookahead
            exit_lookahead(self,grid,pose)
            self.candidates.sort(key=lambda v:v.utility,reverse=True)
        # Preserve the exact baseline when no usable target is present.
        baseline=super().select_candidate(default,grid,pose)
        if self.cfg.get('region_by_region_enabled',False):
            if baseline is None:return None
            pool=self.room_manager.groups.get(self.room_manager.topology.at(baseline.cell),[])
            geometry=[v for v in pool if v.components.get('geometry_accepted',False)]
            without_inspection=max(geometry,key=lambda v:v.components['geometry_score']) if geometry else None
            baseline.components.update(selection_changed_by_inspection=without_inspection is not baseline,
                geometry_best_cell=list(without_inspection.cell) if without_inspection else None,
                geometry_best_yaw=without_inspection.yaw if without_inspection else None,
                comparison_scope='same_selected_region_candidate_set_without_inspection_weight',
                selection_reason='region_local_exploration_plus_normalized_thermal_inspection')
            if self.cfg.get('thermal_centric_mode','baseline')!='baseline':
                baseline.components.update(selection_changed_by_inspection=None,comparison_scope='legacy_geometry_counterfactual_not_causal_inspection_ablation',selection_reason='unified_thermal_target_future_motion_utility')
            return baseline
        relevant=[v for v in self.candidates if v.components.get('inspection_gain',0.)>=self.cfg.get('min_inspection_gain',.04)]
        if not relevant:return baseline
        selected=max(self.candidates,key=lambda v:v.utility)
        geometric=[v for v in self.candidates if v.components.get('geometry_accepted',False)]
        counterfactual=max(geometric,key=lambda v:v.components['geometry_score']) if geometric else None
        selected.components['selection_changed_by_inspection']=counterfactual is not selected
        selected.components['geometry_best_cell']=list(counterfactual.cell) if counterfactual else None
        selected.components['geometry_best_yaw']=counterfactual.yaw if counterfactual else None
        selected.components['comparison_scope']='same_candidate_set_without_inspection_weight_not_an_independent_rollout'
        selected.components['selection_reason']='exploration_plus_normalized_thermal_inspection'
        return selected

    def evidence(self):
        _,targets=self.target_inputs()
        return {t['target_id']:t['inspection_count'] for t in targets}

    def begin(self,v,grid,pose):
        super().begin(v,grid,pose)
        self.active['target_evidence_before']=self.evidence()

    def feedback(self,v,grid,success,reason=''):
        before=self.active.get('target_evidence_before',{}) if self.active else {}
        after=self.evidence()
        delta=sum(max(0,count-before.get(key,0)) for key,count in after.items())
        previous_pause=self.stalled_until
        super().feedback(v,grid,success,reason)
        if delta>0:
            # Geometric coverage can be zero for a productive inspection.
            self.no_gain_streak=0
            if self.stalled_until>previous_pause:
                self.stalled_until=previous_pause
                self.metrics['stagnations']=max(0,self.metrics['stagnations']-1)
            if success:
                record=self.history.get(self.key(v))
                if record:record.update(until=self.clock()+4.,zero=0,low_yield=0)
        self.last_result.update(predicted_inspection_gain=v.components.get('inspection_gain',0.),
            actual_new_target_view_evidence=delta,target_evidence_before=before,target_evidence_after=after,
            weighted_exploration_gain=v.components.get('weighted_gain',0.),
            weighted_inspection_gain=v.components.get('weighted_inspection_gain',0.),
            target_inspection_action=v.components.get('inspection_gain',0.)>=self.cfg.get('min_inspection_gain',.04),
            selection_changed_by_inspection=v.components.get('selection_changed_by_inspection',False))
        if self.cfg.get('region_by_region_enabled',False) and self.room_manager.events:
            self.room_manager.events[-1]['target_progress']=delta

        route=getattr(self.room_manager,'coverage_route',None)
        if route:route.feedback(v.components.get('coverage_task_id'),self.last_result)

    def invalidated(self,v,grid,pose,views,path=None):
        if self.cfg.get('nbv_backend','python')!='cpp':return self._invalidated(v,grid,pose,views,path)
        from cpp_nbv import CppSnapshot
        context=CppSnapshot(grid,views,1,self.room_manager);grid._nbv_native=context;self.thermal_cache={}
        try:return self._invalidated(v,grid,pose,views,path)
        finally:del grid._nbv_native

    def _invalidated(self,v,grid,pose,views,path=None):
        if self.cfg.get('thermal_centric_mode','baseline')!='baseline':self.thermal_cache={}
        reason=super().invalidated(v,grid,pose,views,path)
        if reason=='candidate invalidated: expected coverage already observed or occluded':
            gain,_=self.inspect(grid,pose,v.cell,v.yaw)
            if gain>=self.cfg.get('min_inspection_gain',.04):return ''
        if self.cfg.get('efficiency_fix_enabled',False) and reason=='candidate invalidated: expected coverage already observed or occluded' and self.active:
            # Require persistent exhaustion on distinct committed map frames.
            if v.action=='LOOK':return ''
            now=self.clock();probe=self.active.get('exhaustion_commitment')
            if probe is None:
                self.active['exhaustion_commitment']=(now,grid.frames);return ''
            if now-probe[0]<1. or grid.frames<=probe[1]:return ''
            acquired=max(0,grid.visual_new-self.active['new'])*grid.res**2
            if acquired>=self.cfg['min_actual_gain_m2']:
                return 'productive_preemption: remaining coverage acquired en route'
        elif self.active:self.active.pop('exhaustion_commitment',None)
        return reason

    def diagnostics(self):
        d=super().diagnostics();_,targets=self.target_inputs()
        bridge=getattr(self.room_manager.topology,'segmenter',None)
        if bridge is not None:
            d['room_memory']['segmentation']='rose2_with_explicit_provisional_components'
            d['room_memory']['segmentation_backend']=dict(bridge.stats)
        d['target_aware']=dict(enabled=True,tracked_targets=len(targets),extra_candidates=self.extra_count,
            rejected_packets=self.target_receive_rejections,position_frame='odom',paper_exact_reproduction=False)
        return d
