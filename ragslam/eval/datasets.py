"""Benchmark loaders: TUM-RGBD (tracking) and Replica (NICE-SLAM/SplaTAM layout)."""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from ..geometry import make_T, quat_to_rot

TUM_K = {  # from the TUM-RGBD website (ROS default intrinsics are 525/319.5/239.5)
    'freiburg1': (517.3, 516.5, 318.6, 255.3),
    'freiburg2': (520.9, 521.0, 325.1, 249.7),
    'freiburg3': (535.4, 539.2, 320.1, 247.6),
}


def _read_list(path):
    out = []
    with open(path) as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            p = line.split()
            out.append((float(p[0]), p[1:]))
    return out


def _assoc(a, b, max_dt=0.02):
    tb = np.array([t for t, _ in b])
    res = []
    for t, v in a:
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) < max_dt:
            res.append((t, v, b[j][1]))
    return res


class TUM:
    def __init__(self, root: str, stride: int = 1, max_frames: int | None = None):
        self.root = root
        name = os.path.basename(root.rstrip('/'))
        fx, fy, cx, cy = next((v for k, v in TUM_K.items() if k in name), (525.0, 525.0, 319.5, 239.5))
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        rgb = _read_list(os.path.join(root, 'rgb.txt'))
        dep = _read_list(os.path.join(root, 'depth.txt'))
        gt = _read_list(os.path.join(root, 'groundtruth.txt'))
        pairs = _assoc(rgb, dep)
        gt_t = np.array([t for t, _ in gt])
        self.frames = []
        for t, r, d in pairs[::stride]:
            j = int(np.argmin(np.abs(gt_t - t)))
            g = None
            if abs(gt_t[j] - t) < 0.02:
                v = list(map(float, gt[j][1]))
                g = make_T(quat_to_rot(v[3:7]), v[:3])
            self.frames.append((t, os.path.join(root, r[0]), os.path.join(root, d[0]), g))
        if max_frames:
            self.frames = self.frames[:max_frames]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        t, r, d, g = self.frames[i]
        rgb = cv2.cvtColor(cv2.imread(r), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(d, cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        return {'t': t, 'rgb': rgb, 'depth': depth, 'K': self.K, 'T_gt': g}


class Replica:
    """<root>/results/frame%06d.jpg, depth%06d.png (scale 6553.5), <root>/traj.txt (4x4 c2w rows)."""

    def __init__(self, root: str, stride: int = 1, max_frames: int | None = None,
                 K=(600.0, 600.0, 599.5, 339.5), fps: float = 30.0):
        self.rgb = sorted(glob.glob(os.path.join(root, 'results', 'frame*.jpg')))
        self.dep = sorted(glob.glob(os.path.join(root, 'results', 'depth*.png')))
        poses = np.loadtxt(os.path.join(root, 'traj.txt')).reshape(-1, 4, 4)
        idx = list(range(0, len(self.rgb), stride))[:max_frames]
        self.items = [(i, self.rgb[i], self.dep[i], poses[i]) for i in idx]
        fx, fy, cx, cy = K
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.fps = fps

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, r, d, g = self.items[k]
        rgb = cv2.cvtColor(cv2.imread(r), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(d, cv2.IMREAD_UNCHANGED).astype(np.float32) / 6553.5
        return {'t': i / self.fps, 'rgb': rgb, 'depth': depth, 'K': self.K, 'T_gt': g}


def load(kind: str, root: str, **kw):
    return {'tum': TUM, 'replica': Replica}[kind](root, **kw)
