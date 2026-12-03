"""Generalized-ICP (Segal et al., 2009) between the current frame's source Gaussians
and the map Gaussians, used for pose tracking (Mem-LangGS-SLAM tracking step).

Each point carries a 3x3 covariance. For a frame these come from k-NN neighbourhoods;
for the map they are the Gaussians' own covariances. Both are regularised to the
"plane-to-plane" form (eigenvalues 1, 1, eps) as in the original paper.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import skew, so3_exp


def knn_covariances(pts: np.ndarray, k: int = 10, eps: float = 1e-3,
                    tree: cKDTree | None = None) -> np.ndarray:
    """Local surface covariance of each point from its k nearest neighbours."""
    tree = tree or cKDTree(pts)
    k = min(k, len(pts))
    _, idx = tree.query(pts, k=k)
    nb = pts[idx]                                   # (N,k,3)
    nb = nb - nb.mean(1, keepdims=True)
    C = np.einsum('nki,nkj->nij', nb, nb) / max(k - 1, 1)
    return regularize(C, eps)


def regularize(C: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Plane-to-plane form: keep the eigenvectors, set eigenvalues to (eps, 1, 1), i.e.
    uncertain along the surface and certain along its normal."""
    w, V = np.linalg.eigh(C)                        # ascending eigenvalues
    D = np.array([eps, 1.0, 1.0])
    return np.einsum('nij,j,nkj->nik', V, D, V)


def gicp(src: np.ndarray, src_cov: np.ndarray, dst: np.ndarray, dst_cov: np.ndarray,
         T_init: np.ndarray, max_iter: int = 20, max_corr_dist: float = 0.3,
         tol: float = 1e-5, dst_tree: cKDTree | None = None):
    """Estimate T (4x4) so that T @ src ~ dst.

    Returns (T, info) where info has 'fitness' (inlier ratio), 'rmse', 'iters'.
    """
    T = T_init.copy()
    tree = dst_tree or cKDTree(dst)
    info = {'fitness': 0.0, 'rmse': np.inf, 'iters': 0}
    for it in range(max_iter):
        R, t = T[:3, :3], T[:3, 3]
        p = src @ R.T + t                                   # source in the map frame
        # correspondences: nearest map point within max_corr_dist (inf = no match)
        d, j = tree.query(p, k=1, distance_upper_bound=max_corr_dist)
        m = np.isfinite(d)
        info['fitness'] = float(m.mean()) if len(m) else 0.0
        if m.sum() < 10:
            break
        p_m, q_m = p[m], dst[j[m]]
        Cs = R @ src_cov[m] @ R.T
        # G-ICP weight: inverse of the combined (map + rotated source) covariance
        M = np.linalg.inv(dst_cov[j[m]] + Cs + 1e-6 * np.eye(3))      # (n,3,3)
        r = q_m - p_m                                                  # (n,3)
        # left perturbation: p' = p + w x p + v  ->  dr/dw = skew(p), dr/dv = -I
        J = np.zeros((len(p_m), 3, 6))
        J[:, 0, 1], J[:, 0, 2] = -p_m[:, 2], p_m[:, 1]
        J[:, 1, 0], J[:, 1, 2] = p_m[:, 2], -p_m[:, 0]
        J[:, 2, 0], J[:, 2, 1] = -p_m[:, 1], p_m[:, 0]
        J[:, :, 3:] = -np.eye(3)
        # Gauss-Newton normal equations  H xi = -g  over the 6-DoF twist xi = (w, v)
        JtM = np.einsum('nki,nkj->nij', J, M)                          # (n,6,3)
        H = np.einsum('nij,njk->ik', JtM, J)
        g = np.einsum('nij,nj->i', JtM, r)
        try:
            xi = -np.linalg.solve(H + 1e-6 * np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        # apply the update on the left (world-frame perturbation)
        dT = np.eye(4)
        dT[:3, :3] = so3_exp(xi[:3])
        dT[:3, 3] = xi[3:]
        T = dT @ T
        info['rmse'] = float(np.sqrt(np.mean(np.sum(r * r, 1))))
        info['iters'] = it + 1
        if np.linalg.norm(xi) < tol:
            break
    return T, info


__all__ = ['gicp', 'knn_covariances', 'regularize', 'skew']
