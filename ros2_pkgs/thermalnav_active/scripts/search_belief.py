"""Shadow-only, uncalibrated Bernoulli search maps; no planner dependencies.

Inspired by BAMOS likelihood/non-detection separation and VLFM's independent
world-aligned observation layer. This is NOT BAMOS's normalized location/size
posterior or probabilistic 3D transmittance. Visibility is conservative 2D BEV.
"""
from collections import OrderedDict, deque, Counter
import copy
import math
import time
import numpy as np
from runtime_evidence import measured_visibility


def novel_view(origin, rotation, history, translation, angle):
    """Same full-pose novelty rule for measured and predicted observations."""
    for old_origin, old_rotation in history:
        if np.linalg.norm(origin-old_origin) >= translation:
            continue
        cosine = float(np.clip((np.trace(old_rotation.T@rotation)-1)/2,-1,1))
        if math.acos(cosine) < angle:
            return False
    return True


class SearchBeliefMap:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        if not cfg.get('shadow_mode', True):
            raise ValueError('Stage 1 supports shadow_mode only')
        self.prior = float(cfg.get('prior', .1))
        self.base = float(cfg.get('p_base', .4))
        self.mode = cfg.get('model', 'distance_decay')
        self.range = float(cfg.get('max_range_m', 7.))
        self.decay = float(cfg.get('decay_length_m', 4.))
        self.translation = float(cfg.get('translation_m', .75))
        self.rotation = float(cfg.get('rotation_rad', .35))
        self.timeout = float(cfg.get('detection_timeout_s', 1.))
        if not all(math.isfinite(v) for v in (self.prior,self.base,self.range,self.decay,self.translation,self.rotation,self.timeout)):
            raise ValueError('search parameters must be finite')
        if not 0 <= self.prior <= 1 or not 0 <= self.base <= 1:
            raise ValueError('probabilities must be in [0,1]')
        if min(self.range,self.decay,self.translation,self.rotation,self.timeout) <= 0 or self.mode not in ('constant','distance_decay'):
            raise ValueError('invalid search observation model')
        self.reference_res = float(cfg.get('prior_reference_resolution_m', .2))
        if not math.isfinite(self.reference_res) or self.reference_res <= 0:
            raise ValueError('prior reference resolution must be positive')
        self.cell_prior = self.prior
        self.evidence = self.belief = self.executed_evidence = None
        self.geometry = None
        self.viewpoints = []  # Retained for the run, never expire and re-credit revisits.
        self.detector_viewpoints = []
        self.last_image_stamps = {}
        self.outcomes = Counter()
        self.last_result = None
        self.pending = OrderedDict()
        self.times = deque(maxlen=512)
        self.accepted = self.negative_updates = self.repeated = 0

    def sync(self, grid):
        """Reindex history in world coordinates, without touching Grid or regions.

        Current Grid is fixed-size. Aligned expansion/recentering is supported;
        resolution or subcell-origin changes require an explicit new map epoch.
        """
        new = (grid.size, float(grid.origin), float(grid.res))
        if self.geometry == new:
            return
        evidence = np.zeros((grid.size,grid.size),np.float32)
        self.cell_prior = (1. if self.prior == 1. else
                           -math.expm1(math.log1p(-self.prior)*(grid.res/self.reference_res)**2))
        belief = np.full_like(evidence,self.cell_prior)
        executed = np.zeros_like(evidence)
        if self.geometry is not None:
            size, origin, res = self.geometry
            shift = (origin-grid.origin)/res
            if not math.isclose(res,grid.res) or not math.isclose(shift,round(shift),abs_tol=1e-6):
                raise ValueError('search map requires unchanged resolution and cell-aligned origin')
            shift = round(shift)
            lo, hi = max(0,-shift), min(size,grid.size-shift)
            if hi > lo:
                src = np.s_[lo:hi,lo:hi]; dst = np.s_[lo+shift:hi+shift,lo+shift:hi+shift]
                evidence[dst] = self.evidence[src]; belief[dst] = self.belief[src]; executed[dst] = self.executed_evidence[src]
        self.evidence, self.belief, self.executed_evidence, self.geometry = evidence, belief, executed, new

    def probability(self, distance):
        factor = 1. if self.mode == 'constant' else np.exp(-np.asarray(distance)/self.decay)
        return np.clip(self.base*factor,0.,1.)

    def observe(self, grid, origin, rotation, K, width, height, stamp, frame):
        """Only called after native image validation and image-time TF succeeded."""
        begin = time.perf_counter()
        self.sync(grid)
        origin, rotation, K = np.asarray(origin),np.asarray(rotation),np.asarray(K)
        if not math.isfinite(stamp) or stamp <= 0 or not frame or width <= 0 or height <= 0:
            return False
        if origin.shape != (3,) or rotation.shape != (3,3) or K.shape != (3,3):
            return False
        if not all(np.isfinite(a).all() for a in (origin,rotation,K)) or min(K[0,0],K[1,1]) <= 0:
            return False
        if stamp <= self.last_image_stamps.get(frame,-math.inf):
            return False
        self.last_image_stamps[frame] = stamp
        novel = novel_view(origin,rotation,self.viewpoints,self.translation,self.rotation)
        retry = self.cfg.get('execution_tracking',False) and novel_view(origin,rotation,self.detector_viewpoints,self.translation,self.rotation)
        if not novel:
            self.repeated += 1
            if not retry:
                self.times.append((time.perf_counter()-begin)*1000)
                return False
        # The shared coverage implementation's inferred near/footprint cells are
        # deliberately disabled here; only calibrated three-height frustum rays.
        view = copy.copy(grid); view.near_field_cfg = {'enabled':False}
        cells = measured_visibility(view,origin,rotation,K,width,height,self.range)
        if not cells:
            self.times.append((time.perf_counter()-begin)*1000)
            return False
        xy = np.asarray(sorted(cells),dtype=np.int64); x,y = xy.T
        world = grid.origin+(xy+.5)*grid.res
        pd = np.asarray(self.probability(np.linalg.norm(world-origin[:2],axis=1)))
        pd = np.broadcast_to(pd,(len(x),)).copy()
        old = self.evidence[y,x].astype(np.float64)
        if novel:
            self.evidence[y,x] = np.clip(old+(1-old)*pd,0,1)
            self.viewpoints.append((origin.copy(),rotation.copy()))
        key = (float(stamp),str(frame))
        self.pending[key] = dict(world=world,pd=pd,origin=origin.copy(),rotation=rotation.copy(),received=time.monotonic())
        while len(self.pending) > 32:
            self.pending.popitem(last=False)
        self.accepted += int(novel)
        self.times.append((time.perf_counter()-begin)*1000)
        return novel

    def detection(self, grid, packet, now, mock=False):
        """Explicit result for an accepted, validated image. Missing != negative.

        Wire schema: source, status, image_stamp, optical_frame. Only status
        valid_no_detection reduces belief; detected/error/timeout do not. Mock
        packets use a separate gated topic and can never claim a real source.
        """
        if mock and not self.cfg.get('mock_enabled',False):
            return False
        if packet.get('source') != ('mock' if mock else 'real_detector'):
            return False
        stamp = packet.get('image_stamp')
        if not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or not math.isfinite(now):
            return False
        key = (float(stamp),packet.get('optical_frame'))
        observation = self.pending.get(key)
        if observation is None:
            self.outcomes['unmatched_or_duplicate'] += 1
            return False
        if not 0 <= now-stamp <= self.timeout or time.monotonic()-observation['received'] > self.timeout:
            self.pending.pop(key)
            self.outcomes['expired'] += 1
            return False
        if packet.get('status') not in ('valid_no_detection','detected','error','timeout','invalid'):
            return False
        self.pending.pop(key)
        self.outcomes[packet['status']] += 1
        self.last_result = dict(status=packet['status'],source=packet['source'],image_stamp=stamp,
                                localization='reported_measurement_not_fused' if packet.get('detections') else 'none')
        if packet['status'] not in ('detected','valid_no_detection'):
            return False
        if not novel_view(observation['origin'],observation['rotation'],self.detector_viewpoints,self.translation,self.rotation):
            self.outcomes['duplicate_view'] += 1
            return False
        self.detector_viewpoints.append((observation['origin'],observation['rotation']))
        self.sync(grid)
        xy = np.floor((observation['world']-grid.origin)/grid.res).astype(int)
        good = np.all((xy>=0)&(xy<grid.size),axis=1)
        xy,pd = xy[good],observation['pd'][good]
        if not len(xy):return False
        x,y = xy.T; free = grid.occupancy()[y,x] == 0
        x,y,pd = x[free],y[free],pd[free]
        old_evidence = self.executed_evidence[y,x].astype(np.float64)
        self.executed_evidence[y,x] = np.clip(old_evidence+(1-old_evidence)*pd,0,1)
        # Positive event (including a noisy mock centroid) is retained explicitly.
        # No calibrated localization likelihood or association exists in Stage 2.
        if packet['status'] == 'detected':
            return False
        old = self.belief[y,x].astype(np.float64); denominator = 1-old*pd
        # b=1, PD=1 and no detection is impossible under this model. Preserve
        # the prior at those cells rather than turn 0/0 into a false certainty.
        updated = old.copy()
        np.divide(old*(1-pd),denominator,out=updated,where=denominator>0)
        self.belief[y,x] = np.clip(updated,0,1)
        self.negative_updates += 1
        return True

    def snapshot(self, grid):
        """Only robot belief and executed camera history cross the planner boundary."""
        self.sync(grid)
        return dict(belief=self.belief.copy(),geometry=self.geometry,
                    viewpoints=[(o.copy(),r.copy()) for o,r in self.detector_viewpoints])

    def region_summary(self, grid, labels):
        """Read-only aggregation; region ID changes cannot own/reset cell history."""
        self.sync(grid)
        free = grid.occupancy() == 0
        return {int(k):float(self.evidence[(labels==k)&free].mean())
                for k in np.unique(labels[free]) if k>0 and np.any((labels==k)&free)}

    def display(self, grid):
        """RViz costmap palette: 1..98 probability, 100 obstacle, -1 unknown.

        Encoding deliberately reserves zero (transparent) and obstacle states;
        this display is not a planning occupancy map. Use arrays for probabilities.
        """
        self.sync(grid); occ = grid.occupancy(); result = []
        for layer in (self.evidence,self.belief):
            out = np.rint(1+97*layer).astype(np.int8)
            out[occ==100] = 100; out[occ<0] = -1
            result.append(out)
        return result

    def diagnostic(self):
        return dict(shadow_mode=True,model='uncalibrated_2d_'+self.mode,
                    mock_enabled=bool(self.cfg.get('mock_enabled',False)),accepted=self.accepted,
                    negative_updates=self.negative_updates,repeated=self.repeated,
                    update_ms_p50_p95=np.percentile(self.times,[50,95]).tolist() if self.times else [],
                    evidence_semantics='potential_observation_opportunity_not_detector_execution',
                    executed_views=len(self.detector_viewpoints),outcomes=dict(self.outcomes),last_result=self.last_result,
                    executed_evidence_sum=0. if self.executed_evidence is None else float(self.executed_evidence.sum()),
                    prior_reference_resolution_m=self.reference_res,cell_prior=self.cell_prior,
                    belief_semantics='independent_spatial_proxy_not_person_count',
                    layer_bytes=0 if self.evidence is None else self.evidence.nbytes+self.belief.nbytes+self.executed_evidence.nbytes,
                    retained_viewpoints=len(self.viewpoints),pending_results=len(self.pending))
