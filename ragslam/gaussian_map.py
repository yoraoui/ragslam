"""Language-embedded 3D Gaussian map: the robot's *cognitive map*.

Each Gaussian i has mean mu_i, scale s_i, rotation q_i, colour c_i, opacity o_i and a
D-dim language feature f_i (CLIP/LSeg space), plus lifelong bookkeeping: number of
observations, last time seen, consecutive "free-space" misses and the id of the
episodic-memory entry that created or last confirmed it (link map <-> memory).

Densification is gated by a voxel hash (one Gaussian per voxel): pixels that land in
an occupied voxel *update* the existing Gaussian (running mean of colour/feature);
the others create new Gaussians. This plays the role of SplaTAM's silhouette mask.
Free-space carving removes Gaussians that the current depth shows to be gone, which is
what lets the map follow a changing environment. How aggressively it carves is set
by the episodic memory (see pipeline.py: memory-guided update).
"""
from __future__ import annotations

import numpy as np

from .geometry import backproject, inv_T, project, quat_to_rot, transform


class GaussianMap:
    def __init__(self, feat_dim: int = 512, voxel_size: float = 0.05, capacity: int = 65536):
        self.D = feat_dim
        self.voxel = voxel_size
        self.n = 0
        self._alloc(capacity)
        self.vox: dict[tuple, int] = {}

    # ------------------------------------------------------------------ storage
    def _alloc(self, cap: int):
        def grow(name, shape, dtype, fill=0):
            new = np.full((cap,) + shape, fill, dtype=dtype)
            old = getattr(self, name, None)
            if old is not None:
                new[: self.n] = old[: self.n]
            setattr(self, name, new)
        grow('means', (3,), np.float32)
        grow('log_scales', (3,), np.float32)
        grow('quats', (4,), np.float32)
        grow('colors', (3,), np.float32)
        grow('opacity', (), np.float32)
        grow('feats', (self.D,), np.float16)
        grow('n_obs', (), np.int32)
        grow('misses', (), np.int32)
        grow('last_seen', (), np.float64)
        grow('episode', (), np.int64, -1)
        self.cap = cap

    def _ensure(self, extra: int):
        if self.n + extra > self.cap:
            cap = self.cap
            while self.n + extra > cap:
                cap *= 2
            self._alloc(cap)

    def __len__(self):
        return self.n

    def _key(self, p):
        return tuple(np.floor(p / self.voxel).astype(np.int64))

    # ------------------------------------------------------------------ access
    def covariances(self, idx=None) -> np.ndarray:
        idx = np.arange(self.n) if idx is None else idx
        R = np.stack([quat_to_rot(q) for q in self.quats[idx]]) if len(idx) else np.zeros((0, 3, 3))
        S2 = np.exp(2 * self.log_scales[idx])
        return np.einsum('nij,nj,nkj->nik', R, S2, R)

    def local_indices(self, center: np.ndarray, radius: float) -> np.ndarray:
        d = np.linalg.norm(self.means[: self.n] - center, axis=1)
        return np.nonzero(d < radius)[0]

    # ------------------------------------------------------------------ update
    def integrate(self, T_wc: np.ndarray, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
                  feat_map: np.ndarray | None, t: float, episode_id: int = -1,
                  stride: int = 3, max_depth: float = 5.0, add_new: bool = True,
                  new_mask: np.ndarray | None = None) -> dict:
        """Fuse one RGB-D(-F) frame. feat_map: (D,h,w) float, sampled at pixel centres.

        new_mask: (H,W) bool, pixels allowed to create new Gaussians (silhouette of the
        unexplained part of the view); None = all. Returns stats: n_new, n_updated.
        """
        # back-project the depth pixels to 3-D, camera frame -> world frame
        pts_c, uv = backproject(depth, K, stride=stride, max_d=max_depth)
        if len(pts_c) == 0:
            return {'n_new': 0, 'n_updated': 0}
        pts_w = transform(T_wc, pts_c).astype(np.float32)
        cols = rgb[uv[:, 1], uv[:, 0]].astype(np.float32) / 255.0
        feats = self._sample_feats(feat_map, uv, depth.shape) if feat_map is not None else None
        # initial scale: pixel footprint at that depth (SplaTAM-style), but at least half a
        # voxel. With one Gaussian per voxel, smaller splats would leave holes between them.
        radius = np.maximum(pts_c[:, 2] * stride / K[0, 0], 0.5 * self.voxel).astype(np.float32)

        can_add = np.ones(len(pts_w), bool) if new_mask is None else new_mask[uv[:, 1], uv[:, 0]]
        keys = np.floor(pts_w / self.voxel).astype(np.int64)     # voxel index of each point
        # one sample per voxel within the frame
        _, first = np.unique(keys, axis=0, return_index=True)
        n_new = n_upd = 0
        new_rows = []
        for i in first:
            k = tuple(keys[i])
            j = self.vox.get(k)
            if j is not None:
                # voxel already holds a Gaussian: running-mean update (the weight is
                # capped at 20 so the map can still adapt), refresh lifelong counters
                w = min(self.n_obs[j], 20)
                a = 1.0 / (w + 1)
                self.means[j] = (1 - a) * self.means[j] + a * pts_w[i]
                self.colors[j] = (1 - a) * self.colors[j] + a * cols[i]
                if feats is not None:
                    f = (1 - a) * self.feats[j].astype(np.float32) + a * feats[i]
                    self.feats[j] = f / (np.linalg.norm(f) + 1e-8)
                self.n_obs[j] += 1
                self.misses[j] = 0
                self.last_seen[j] = t
                self.opacity[j] = min(1.0, self.opacity[j] + 0.1)
                if episode_id >= 0:
                    self.episode[j] = episode_id
                n_upd += 1
            elif add_new and can_add[i]:
                new_rows.append(i)
        if new_rows:
            # GS initialisation: geometry from depth, colour from RGB, language feature
            # from the VLM map, isotropic scale = pixel footprint, identity rotation
            r = np.asarray(new_rows)
            m = len(r)
            self._ensure(m)
            s = slice(self.n, self.n + m)
            self.means[s] = pts_w[r]
            self.log_scales[s] = np.log(np.maximum(radius[r], 1e-3))[:, None].repeat(3, 1)
            self.quats[s] = np.array([0, 0, 0, 1], np.float32)
            self.colors[s] = cols[r]
            self.opacity[s] = 0.7
            self.feats[s] = feats[r] if feats is not None else 0
            self.n_obs[s] = 1
            self.misses[s] = 0
            self.last_seen[s] = t
            self.episode[s] = episode_id
            for off, i in enumerate(r):
                self.vox[tuple(keys[i])] = self.n + off
            self.n += m
            n_new = m
        return {'n_new': n_new, 'n_updated': n_upd}

    @staticmethod
    def _sample_feats(feat_map, uv, shape):
        try:
            import torch
            import torch.nn.functional as F
            if torch.cuda.is_available():
                H, W = shape
                fm = torch.as_tensor(feat_map, device='cuda', dtype=torch.float16)[None]
                g = torch.as_tensor(np.stack([(uv[:, 0] + 0.5) / W * 2 - 1, (uv[:, 1] + 0.5) / H * 2 - 1], 1),
                                    device='cuda', dtype=torch.float16)[None, None]
                f = F.grid_sample(fm, g, mode='bilinear', padding_mode='border', align_corners=False)
                f = F.normalize(f[0, :, 0].T.float(), dim=1)
                return f.cpu().numpy()
        except ImportError:
            pass
        D, h, w = feat_map.shape
        H, W = shape
        fx = np.clip(((uv[:, 0] + 0.5) * w / W - 0.5), 0, w - 1)
        fy = np.clip(((uv[:, 1] + 0.5) * h / H - 0.5), 0, h - 1)
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        ax, ay = (fx - x0)[:, None], (fy - y0)[:, None]
        fm = feat_map.transpose(1, 2, 0)
        f = ((1 - ax) * (1 - ay) * fm[y0, x0] + ax * (1 - ay) * fm[y0, x1]
             + (1 - ax) * ay * fm[y1, x0] + ax * ay * fm[y1, x1])
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)

    def coverage(self, T_wc: np.ndarray, depth: np.ndarray, K: np.ndarray,
                 margin: float = 0.1, stride: int = 4, return_mask: bool = False):
        """Fraction of valid depth pixels already explained by the map (silhouette).
        With return_mask, also the full-resolution (H,W) bool mask of explained pixels."""
        if self.n == 0:
            return (0.0, np.zeros(depth.shape, bool)) if return_mask else 0.0
        H, W = depth.shape
        # render a z-buffer of the map's Gaussian centres into the current view ...
        T_cw = inv_T(T_wc)
        pc = transform(T_cw, self.means[: self.n])
        uv, z = project(pc, K)
        u, v = (uv[:, 0] / stride).astype(int), (uv[:, 1] / stride).astype(int)
        h, w = (H + stride - 1) // stride, (W + stride - 1) // stride
        m = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        zbuf = np.full((h, w), 1e6, np.float32)
        np.minimum.at(zbuf, (v[m], u[m]), z[m].astype(np.float32))
        d = depth[::stride, ::stride][:h, :w]
        # a Gaussian covers ~voxel*f/z pixels: splat its footprint with a min-filter
        dv = d[np.isfinite(d) & (d > 0.1)]
        if len(dv):
            r = int(np.ceil(self.voxel * K[0, 0] / (stride * float(np.median(dv))) / 2))
            if r > 0:
                import cv2
                zbuf = cv2.erode(zbuf, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        valid = np.isfinite(d) & (d > 0.1)
        # ... a pixel is "explained" when the map surface lies at the observed depth
        hit = valid & (np.abs(zbuf - d) < margin + 0.05 * d)
        cov = float(hit.sum() / valid.sum()) if valid.sum() else 0.0
        if not return_mask:
            return cov
        import cv2
        full = cv2.resize(hit.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        return cov, full

    def carve(self, T_wc: np.ndarray, depth: np.ndarray, K: np.ndarray, t: float,
              margin: float = 0.15, max_misses: int = 3, max_depth: float = 4.0) -> int:
        """Free-space carving. A Gaussian that projects inside the image *in front of*
        the observed surface (by > margin) is in free space now: count a miss.
        Gaussians with >= max_misses consecutive misses are removed. Returns #removed."""
        if self.n == 0:
            return 0
        H, W = depth.shape
        pc = transform(inv_T(T_wc), self.means[: self.n])
        uv, z = project(pc, K)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        m = (z > 0.2) & (z < max_depth) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(m)[0]
        d = depth[v[idx], u[idx]]
        ok = np.isfinite(d) & (d > 0.1)
        # the camera now sees *through* these Gaussians (they lie in front of the
        # observed surface): evidence that the object has moved away
        free = idx[ok & (z[idx] < d - margin - 0.05 * d)]
        self.misses[free] += 1
        dead = free[self.misses[free] >= max_misses]
        if len(dead):
            self.remove(dead)
        return len(dead)

    def remove(self, idx: np.ndarray):
        keep = np.ones(self.n, bool)
        keep[idx] = False
        k = np.nonzero(keep)[0]
        for name in ('means', 'log_scales', 'quats', 'colors', 'opacity', 'feats',
                     'n_obs', 'misses', 'last_seen', 'episode'):
            arr = getattr(self, name)
            arr[: len(k)] = arr[k]
        self.n = len(k)
        self._rebuild_vox()

    def _rebuild_vox(self):
        keys = np.floor(self.means[: self.n] / self.voxel).astype(np.int64)
        self.vox = {tuple(k): i for i, k in enumerate(keys)}

    # ------------------------------------------------------------------ language
    def relevancy(self, text_emb: np.ndarray, neg_embs: np.ndarray | None = None,
                  temp: float = 10.0) -> np.ndarray:
        """LERF-style relevancy of every Gaussian to a text query, in [0,1]."""
        f = self.feats[: self.n].astype(np.float32)
        pos = f @ text_emb                                     # cosine to the query
        if neg_embs is None or len(neg_embs) == 0:
            return (pos + 1) / 2
        neg = f @ neg_embs.T                                   # (N,M)
        # min over canonical phrases of softmax(pos, neg_j)
        r = 1.0 / (1.0 + np.exp(-temp * (pos[:, None] - neg)))
        return r.min(1)

    def locate(self, text_emb: np.ndarray, neg_embs: np.ndarray | None = None,
               top_frac: float = 0.005, min_pts: int = 10, cluster_r: float = 0.5):
        """Return (position, score, idx) of the most relevant region, or None."""
        if self.n < min_pts:
            return None
        rel = self.relevancy(text_emb, neg_embs)
        k = max(min_pts, int(self.n * top_frac))
        top = np.argpartition(-rel, k - 1)[:k]
        best = top[np.argmax(rel[top])]
        near = top[np.linalg.norm(self.means[top] - self.means[best], axis=1) < cluster_r]
        w = rel[near]
        pos = (self.means[near] * w[:, None]).sum(0) / w.sum()
        return pos, float(rel[near].mean()), near

    # ------------------------------------------------------------------ io
    def state_dict(self) -> dict:
        n = self.n
        return {k: getattr(self, k)[:n].copy() for k in
                ('means', 'log_scales', 'quats', 'colors', 'opacity', 'feats',
                 'n_obs', 'misses', 'last_seen', 'episode')} | {'voxel': self.voxel, 'D': self.D}

    def save(self, path: str):
        """Atomic: a kill during the write never leaves a truncated map behind."""
        import os
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, **self.state_dict())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> 'GaussianMap':
        z = np.load(path)
        g = cls(int(z['D']), float(z['voxel']), capacity=max(1024, 2 * len(z['means'])))
        n = len(z['means'])
        for k in ('means', 'log_scales', 'quats', 'colors', 'opacity', 'feats',
                  'n_obs', 'misses', 'last_seen', 'episode'):
            getattr(g, k)[:n] = z[k]
        g.n = n
        g._rebuild_vox()
        return g

    def export_ply(self, path: str):
        n = self.n
        import os
        c = (np.clip(self.colors[:n], 0, 1) * 255).astype(np.uint8)
        final, path = path, path + '.tmp'
        with open(path, 'wb') as fh:
            fh.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\n'
                      'property float x\nproperty float y\nproperty float z\n'
                      'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                      'end_header\n').encode())
            rec = np.zeros(n, dtype=[('p', '<f4', 3), ('c', 'u1', 3)])
            rec['p'], rec['c'] = self.means[:n], c
            fh.write(rec.tobytes())
        os.replace(path, final)
