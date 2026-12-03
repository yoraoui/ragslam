"""Frame-to-frame visual odometry: the motion prior when there is no wheel odometry
(handheld video, datasets). ORB matches between consecutive frames are lifted to 3-D
with the previous frame's (metric) depth, then PnP-RANSAC gives the relative pose.
G-ICP against the Gaussian map refines it afterwards (pipeline._track). The pipeline
only uses relative motion between consecutive priors, so VO drift is not fed back.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import inv_T


class VisualOdometry:
    def __init__(self, n_features: int = 1500, min_inliers: int = 25, ratio: float = 0.8):
        self.orb = cv2.ORB_create(n_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.min_inliers = min_inliers
        self.ratio = ratio
        self.prev = None                      # (kps, desc, depth)
        self.T = np.eye(4)                    # world <- camera
        self.last_rel = np.eye(4)
        self.last_info = {}

    def step(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, dict]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kps, desc = self.orb.detectAndCompute(gray, None)
        info = {'ok': False, 'inliers': 0}
        if self.prev is not None and desc is not None and self.prev[1] is not None and len(kps) > 10:
            pk, pd, pdepth = self.prev
            ms = self.bf.knnMatch(pd, desc, k=2)
            good = [m[0] for m in ms if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
            obj, img = [], []
            for m in good:
                u, v = pk[m.queryIdx].pt
                z = pdepth[int(v), int(u)]
                if z > 0.1:
                    obj.append([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
                    img.append(kps[m.trainIdx].pt)
            if len(obj) >= self.min_inliers:
                ok, rvec, tvec, inl = cv2.solvePnPRansac(
                    np.float32(obj), np.float32(img), K, None, iterationsCount=200,
                    reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and inl is not None and len(inl) >= self.min_inliers:
                    R, _ = cv2.Rodrigues(rvec)
                    T_cur_prev = np.eye(4)
                    T_cur_prev[:3, :3], T_cur_prev[:3, 3] = R, tvec.ravel()
                    rel = inv_T(T_cur_prev)               # prev <- cur
                    if np.linalg.norm(rel[:3, 3]) < 0.5:  # reject absurd jumps (>0.5 m per frame)
                        self.last_rel = rel
                        info = {'ok': True, 'inliers': int(len(inl)), 'matches': len(good)}
        rel = self.last_rel                               # on failure: constant velocity
        self.T = self.T @ rel
        self.prev = (kps, desc, depth)
        self.last_info = info
        return self.T.copy(), info
