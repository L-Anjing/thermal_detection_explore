"""Calibrated thermal silhouette stereo. No scene identities or world truth.

Uniform hot surfaces have no trustworthy interior texture. Correspondence uses
multiple left/right silhouette edges on epipolar rows, rejects asymmetric
occlusion and ambiguity, and reports a visible-surface centroid, not body origin.
Detector callable accepts Kelvin and can later be replaced by a thermal model.
"""
import math
import cv2
import numpy as np
from thermal_core import detect_hot_regions


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


class StereoTargetLocalizer:
    def __init__(self, cfg, detector=detect_hot_regions):
        self.cfg = cfg
        self.detector = detector
        self.calibration = None

    def rectify(self, left, right, K1, D1, K2, D2, R, t):
        """R,t transform left optical coordinates into right optical coordinates."""
        size = left.shape[::-1]
        if left.shape != right.shape or left.ndim != 2:
            raise ValueError('thermal stereo requires equal single-channel images')
        t = np.asarray(t, float).reshape(3)
        if not .01 < np.linalg.norm(t) < 1.:
            raise ValueError('invalid measured stereo baseline')
        signature = (size, *(np.asarray(a).tobytes() for a in (K1, D1, K2, D2, R, t)))
        if self.calibration is None or self.calibration[0] != signature:
            r1, r2, p1, p2, Q, _, _ = cv2.stereoRectify(np.asarray(K1, float), np.asarray(D1, float),
                np.asarray(K2, float), np.asarray(D2, float), size, np.asarray(R, float), t,
                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
            # Horizontal rectified stereo only; vertical rigs need a different matcher.
            if p2[0, 3] >= -1e-6 or abs(p2[1, 3]) > 1e-6:
                raise ValueError('expected left/right horizontal stereo orientation')
            maps = [cv2.initUndistortRectifyMap(K, D, rr, pp[:, :3], size, cv2.CV_32FC1)
                    for K, D, rr, pp in ((K1, D1, r1, p1), (K2, D2, r2, p2))]
            self.calibration = signature, r1, p1, p2, Q, maps
        _, r1, p1, p2, Q, maps = self.calibration
        images = [cv2.remap(image.astype(np.float32), *mapping, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                  for image, mapping in zip((left, right), maps)]
        return images, r1, p1, p2, Q

    @staticmethod
    def rows(box, mask):
        x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
        out = {}
        for row in range(y, y+h):
            xs = np.flatnonzero(mask[row, x:x+w]) + x
            if len(xs) >= 3:
                out[row] = (float(xs[0]), float(xs[-1]))
        return out

    def process(self, left_kelvin, right_kelvin, K1, D1, K2, D2, R, t):
        (left, right), r1, p1, p2, Q = self.rectify(left_kelvin, right_kelvin, K1, D1, K2, D2, R, t)
        settings = dict(threshold=self.cfg.get('threshold_kelvin', 300.15),
                        min_area=self.cfg.get('min_area', 18), min_height=self.cfg.get('min_height', 6))
        lb, lm = self.detector(left, **settings)
        rb, rm = self.detector(right, **settings)
        lr = [self.rows(b, lm) for b in lb]
        rr = [self.rows(b, rm) for b in rb]
        matches = {}
        fx, fy, cx, cy = p1[0, 0], p1[1, 1], p1[0, 2], p1[1, 2]
        baseline = abs(p2[0, 3]/p2[0, 0])
        zmin, zmax = self.cfg.get('target_min_depth_m', .7), self.cfg.get('target_max_depth_m', 10.)
        for i, a in enumerate(lr):
            for j, b in enumerate(rr):
                common = sorted(set(a) & set(b))
                if len(common) < max(6, .65*max(len(a), len(b))):
                    continue
                ds = np.array([[a[y][0]-b[y][0], a[y][1]-b[y][1]] for y in common])
                valid = (np.min(ds, axis=1) > max(.8, fx*baseline/zmax)) & (np.max(ds, axis=1) < fx*baseline/zmin)
                valid &= np.abs(ds[:, 0]-ds[:, 1]) <= self.cfg.get('stereo_edge_tolerance_px', 2.)
                if valid.sum() < max(6, .75*len(common)):
                    continue
                disparity = float(np.median(ds[valid]))
                residual = float(np.median(np.abs(ds[valid]-disparity)))
                if residual > 1.:
                    continue
                # Both silhouettes, not just a single box-center disparity.
                points = [(sum(a[y])/2, y, float(np.mean(d))) for y, d, ok in zip(common, ds, valid) if ok]
                shape_error = float(np.mean(np.abs(ds[valid, 0]-ds[valid, 1])))
                matches[i, j] = dict(points=points, disparity=disparity, residual=residual,
                    cost=shape_error + 2*(1-valid.sum()/max(len(a), len(b))), support=int(valid.sum()))
        observations = []
        for i, box in enumerate(lb):
            x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
            direction = unit(r1.T @ np.array([(x+w/2-cx)/fx, (y+h/2-cy)/fy, 1.]))
            observation = dict(position=None, covariance=None, bearing=direction.tolist(), confidence=float(box['score']),
                bbox=[x, y, w, h], detector='radiometric_upright_hot_component', classification='suspected_person',
                human_confirmed=False, reason='no_consistent_stereo_match', support=0)
            observation.update(mean_kelvin=box['mean_kelvin'],peak_kelvin=box['peak_kelvin'],temperature_source='calibrated_native_L16_rectified')
            choices = sorted(((m['cost'], j, m) for (ii, j), m in matches.items() if ii == i), key=lambda q:q[0])
            if choices:
                cost, j, match = choices[0]
                reverse = sorted((m['cost'], ii) for (ii, jj), m in matches.items() if jj == j)
                unique = (len(choices) == 1 or choices[1][0]-cost > .3) and reverse[0][1] == i
                unique &= len(reverse) == 1 or reverse[1][0]-cost > .3
                if unique:
                    pixels = np.array(match['points'], float)
                    homogeneous = np.c_[pixels, np.ones(len(pixels))] @ Q.T
                    points = homogeneous[:, :3]/homogeneous[:, 3, None]
                    rectified = np.median(points, axis=0)
                    position = r1.T @ rectified
                    z = rectified[2]
                    # Pixel uncertainty has a floor; repeated uniform edges are correlated.
                    sd = max(.75, 1.4826*match['residual'])
                    d = match['disparity']
                    J = np.array([[z/fx, 0., -rectified[0]/d], [0., z/fy, -rectified[1]/d], [0., 0., -z/d]])
                    covariance = r1.T @ J @ np.diag([1., 1., sd*sd]) @ J.T @ r1
                    if np.isfinite(position).all() and zmin <= z <= zmax:
                        observation.update(position=position.tolist(), covariance=covariance.tolist(),
                            confidence=float(min(box['score'], rb[j]['score'])*min(1., match['support']/12)),
                            reason='multirow_bidirectional_silhouette_stereo', support=match['support'],
                            disparity_px=d, disparity_sigma_px=sd, depth_m=float(z),
                            position_semantics='median_visible_hot_surface_not_person_body_origin')
            observations.append(observation)
        return observations
