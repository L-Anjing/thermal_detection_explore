"""Small evidence-only target memory in odom. Prediction never writes here."""
import copy
import math
import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


class TargetMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = {}
        self.next_id = 1
        self.last_stamp = -1.
        self.ambiguous = 0

    def update(self, observations, origin, rotation, stamp):
        if stamp <= self.last_stamp:
            return []
        self.last_stamp = stamp
        origin, rotation = np.asarray(origin, float), np.asarray(rotation, float)
        # Retain identities longer than planning eligibility, but bound memory.
        self.tracks = {k:t for k,t in self.tracks.items() if stamp-t['last_seen'] < 300.}
        used = set()
        updated = []
        observations=sorted(observations,key=lambda o:(o['position'] is None,-o.get('bbox',[0,0,0,0])[2]*o.get('bbox',[0,0,0,0])[3]))
        for observation in observations:
            if not np.isfinite(observation.get('confidence', 0.)):
                continue
            point = observation['position']
            point = None if point is None else origin + rotation @ np.asarray(point, float)
            direction = unit(rotation @ np.asarray(observation['bearing'], float))
            observation = copy.deepcopy(observation)
            if point is not None:
                observation['covariance'] = (rotation @ np.asarray(observation['covariance'], float) @ rotation.T).tolist()
            if not np.isfinite(direction).all() or (point is not None and not np.isfinite(point).all()):
                continue
            if point is not None and any(self.tracks[k]['position'] is not None and
                np.linalg.norm(point[:2]-np.array(self.tracks[k]['position'])[:2])<.5 and
                abs(point[2]-self.tracks[k]['position'][2])<1.3 for k in used):
                continue
            candidates = []
            for key, track in self.tracks.items():
                if key in used:
                    continue
                old = track['position']
                if point is not None and old is not None:
                    delta = point-np.array(old)
                    # Partial torso/head visibility shifts surface centroid Z;
                    # it is not evidence of a second person at the same XY.
                    cov = np.array(track['covariance'])+np.array(observation['covariance'])+np.diag([.08**2,.08**2,.35**2])
                    gate=min(self.cfg.get('target_uncertain_association_max_m',2.5),max(self.cfg.get('target_association_distance_m',1.),2*math.sqrt(float(np.linalg.eigvalsh(cov).max()))))
                    if np.linalg.norm(delta) < gate and delta @ np.linalg.solve(cov, delta) < 16.:
                        candidates.append((float(np.linalg.norm(delta)), key))
                else:
                    if point is not None and old is None:
                        ray=unit(point-np.array(track['observer_origin']))
                        measured=np.array(track['bearing'])
                    else:
                        ray = unit(np.array(old)-origin) if old is not None else np.array(track['bearing'])
                        measured=direction
                    angle = math.acos(float(np.clip(ray@measured, -1, 1)))
                    baseline = np.linalg.norm(origin-np.array(track['observer_origin']))
                    if angle < .1 and (old is not None or point is not None or baseline < .5):
                        candidates.append((angle*5+(3. if old is None else 0.), key))
            candidates.sort()
            if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.15:
                self.ambiguous += 1
                continue
            if candidates:
                key = candidates[0][1]
                track = self.tracks[key]
            else:
                # A torso/head split in the same image must not spawn a second
                # person record at the same vertical column. Prefer the larger
                # supported component; never count the fragment as a new view.
                if point is not None and any(self.tracks[k]['position'] is not None and
                    np.linalg.norm(point[:2]-np.array(self.tracks[k]['position'])[:2])<.5 and
                    abs(point[2]-self.tracks[k]['position'][2])<1.3 for k in used):
                    continue
                if len(self.tracks) >= 64:
                    continue
                key = f'TH{self.next_id:04d}'
                self.next_id += 1
                track = dict(target_id=key, position=None, covariance=None, state='uncertain',
                    human_confirmed=False, classification='suspected_person', evidence_count=0,
                    stereo_observations=0, lidar_observations=0, position_observations=0, inspection_count=0, views=[], first_seen=stamp,
                    confidence=0., last_position_stamp=None)
                self.tracks[key] = track
            used.add(key)
            track.update(last_seen=stamp, observer_origin=origin.tolist(), bearing=direction.tolist(),
                         confidence=float(.7*track['confidence']+.3*observation['confidence']) if track['evidence_count'] else float(observation['confidence']))
            track['evidence_count'] += 1
            track['last_evidence'] = {k:copy.deepcopy(v) for k,v in observation.items() if k not in ('position','covariance','bearing')}
            if point is not None:
                cov = np.array(observation['covariance'], float)
                if cov.shape != (3,3) or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() < 0:
                    continue
                if track['position'] is not None:
                    old = np.array(track['position']);delta=point-old
                    point=.7*old+.3*point
                    # Conservative correlated-frame fusion; no 1/N collapse.
                    cov=.7*np.array(track['covariance'])+.3*cov+.21*np.outer(delta,delta)
                cov += np.eye(3)*.0025
                track.update(position=point.tolist(), covariance=cov.tolist(), last_position_stamp=stamp)
                track['position_observations'] += 1
                track['lidar_observations' if observation.get('localization_method')=='lidar_projection' else 'stereo_observations'] += 1
                sigma=math.sqrt(float(np.linalg.eigvalsh(cov).max()))
                track['state']='localized_candidate' if sigma<self.cfg.get('target_reliable_sigma_m', .8) and track['position_observations']>=2 else 'uncertain'
                view_direction=unit(origin-point)
                view=dict(stamp=stamp, origin=origin.tolist(), direction=view_direction.tolist(), sigma_m=sigma)
                novel=all(math.acos(float(np.clip(view_direction@unit(np.array(v['origin'])-point),-1,1)))>=.3 or
                          np.linalg.norm(origin-np.array(v['origin']))>=.8 for v in track['views'])
                distance=np.linalg.norm(point-origin)
                if novel and sigma<self.cfg.get('target_reliable_sigma_m', .8) and .8<distance<7. and observation['confidence']>=.5:
                    track['views']=(track['views']+[view])[-16:]
                    track['inspection_count']=min(self.cfg.get('target_required_views',3),track['inspection_count']+1)
            track['needs_inspection']=track['inspection_count']<self.cfg.get('target_required_views',3)
            updated.append(key)
        return updated

    def snapshot(self, stamp):
        tracks=copy.deepcopy(list(self.tracks.values()))
        return dict(frame='odom', stamp=float(stamp), targets=tracks, ambiguous_associations=self.ambiguous,
                    independent_suspected_targets=sum(t['position'] is not None for t in tracks),
                    bearing_only_tracks=sum(t['position'] is None for t in tracks),
                    total_observation_tracks=len(tracks),human_confirmed_count=0,
                    reliable_localized_targets=sum(t['state']=='localized_candidate' for t in tracks))
