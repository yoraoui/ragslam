#!/usr/bin/env python3
"""Plot estimated vs ground-truth TUM trajectories (x-y after Umeyama alignment).

  python scripts/plot_tum.py ~/datasets/tum/rgbd_dataset_freiburg1_desk \
      tumseed_vo_noicp_0:VO tumseed_vo_icp_0:VO+G-ICP --out results/tum/fr1_desk_traj.png
"""
import argparse
import os

import cv2
import numpy as np

from ragslam.eval.datasets import TUM
from ragslam.geometry import inv_T


def umeyama(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    U, _, Vt = np.linalg.svd((gt - mu_g).T @ (est - mu_e))
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return est @ R.T + (mu_g - R @ mu_e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('runs', nargs='+', help='session[:label]')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ds = TUM(a.root)
    T0 = ds.frames[0][3]
    gt = np.array([(inv_T(T0) @ f[3])[:3, 3] for f in ds.frames])
    curves = [('ground truth', gt, (0, 0, 0))]
    colors = [(40, 120, 255), (60, 170, 60), (200, 80, 40), (160, 60, 160)]
    for k, r in enumerate(a.runs):
        name, label = (r.split(':') + [r])[:2]
        tr = np.loadtxt(os.path.expanduser(f'~/.ragslam/{name}/trajectory_tum.txt'), ndmin=2)[:, 1:4]
        n = min(len(tr), len(gt))
        al = umeyama(tr[:n], gt[:n])
        ate = np.sqrt(np.mean(np.sum((al - gt[:n]) ** 2, 1)))
        curves.append((f'{label} (ATE {ate * 100:.1f} cm)', al, colors[k % len(colors)]))
    allp = np.vstack([c[1][:, :2] for c in curves])
    lo, hi = allp.min(0) - 0.1, allp.max(0) + 0.1
    W = 700
    s = (W - 40) / max(hi - lo)
    H = int((hi[1] - lo[1]) * s) + 120
    img = np.full((H, W, 3), 255, np.uint8)
    to = lambda p: (int(20 + (p[0] - lo[0]) * s), int(H - 100 - (p[1] - lo[1]) * s))  # noqa: E731
    for i, (label, c, col) in enumerate(curves):
        pts = np.array([to(p) for p in c[:, :2]], np.int32)
        cv2.polylines(img, [pts], False, col, 2 if i else 3, cv2.LINE_AA)
        cv2.putText(img, label, (20, H - 75 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    cv2.putText(img, f'TUM {os.path.basename(a.root.rstrip("/"))}: x-y (m), aligned', (20, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cv2.imwrite(a.out, img)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
