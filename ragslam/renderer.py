"""Differentiable 3D Gaussian splatting in pure PyTorch (EWA projection + front-to-back
alpha compositing), used for (i) the mapping step: refining colour, opacity, geometry
and the language-feature field of the Gaussians on recent keyframes; and (ii) evaluation
(PSNR/SSIM of re-rendered views).

It is dense (pixels x Gaussians), not tile-based, so it is meant for low resolution and
a local window of Gaussians. That is enough for the TurtleBot's 250x250 preview stream.
If gsplat is installed (it needs nvcc), swap `render` for `gsplat.rasterization`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def render(means, log_scales, quats, colors, opac_logit, T_cw, K, H, W, feats=None,
           pix: torch.Tensor | None = None, bg: float = 0.0, chunk: int = 4096):
    """Render colour, depth, alpha (and features) at pixel centres `pix` (P,2) or full image.

    T_cw: (4,4) world->camera. K: (3,3) for the (H,W) image. Returns dict of (P,C) tensors.
    """
    dev = means.device
    # 1) world -> camera, keep Gaussians in front of the camera
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    pc = means @ R.T + t
    z = pc[:, 2]
    vis = z > 0.05
    pc, z = pc[vis], z[vis]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * pc[:, 0] / z + cx
    v = fy * pc[:, 1] / z + cy
    # 2) project means; 3D covariance -> 2D (EWA): Sigma2 = J W Sigma W^T J^T, with J the
    #    Jacobian of the perspective projection; +0.3 px^2 low-pass as in 3DGS
    Rg = quat_to_rotmat(quats[vis])
    S = torch.exp(log_scales[vis])
    M = Rg * S[:, None, :]
    cov3 = M @ M.transpose(1, 2)
    J = torch.zeros(len(z), 2, 3, device=dev)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * pc[:, 0] / z ** 2
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * pc[:, 1] / z ** 2
    JW = J @ R
    cov2 = JW @ cov3 @ JW.transpose(1, 2) + 0.3 * torch.eye(2, device=dev)
    det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] ** 2
    inv = torch.stack([cov2[:, 1, 1], -cov2[:, 0, 1], cov2[:, 0, 0]], -1) / det[:, None].clamp_min(1e-8)
    radius = 3 * torch.sqrt(torch.maximum(cov2[:, 0, 0], cov2[:, 1, 1]))
    on = (u + radius > 0) & (u - radius < W) & (v + radius > 0) & (v - radius < H)
    # 3) sort front-to-back for alpha compositing
    order = torch.argsort(z[on])
    sel = torch.nonzero(on)[:, 0][order]
    u, v, z, inv = u[sel], v[sel], z[sel], inv[sel]
    idx_all = torch.nonzero(vis)[:, 0][sel]
    col = colors[idx_all]
    op = torch.sigmoid(opac_logit[idx_all])
    fe = feats[idx_all] if feats is not None else None

    if pix is None:
        ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
        pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1).float() + 0.5
    outs = {'rgb': [], 'depth': [], 'alpha': []}
    if fe is not None:
        outs['feat'] = []
    for s in range(0, len(pix), chunk):
        p = pix[s:s + chunk]
        dx = p[:, None, 0] - u[None]
        dy = p[:, None, 1] - v[None]
        power = -0.5 * (inv[None, :, 0] * dx * dx + 2 * inv[None, :, 1] * dx * dy + inv[None, :, 2] * dy * dy)
        # 4) per-pixel alpha of each Gaussian, transmittance T_i = prod_{j<i} (1 - a_j),
        #    colour = sum_i a_i T_i c_i (and the same weights for depth and features)
        a = (op[None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
        a = torch.where(power < -8, torch.zeros_like(a), a)
        Tr = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1]], 1), 1)
        w = a * Tr
        acc = w.sum(1, keepdim=True)
        outs['rgb'].append(w @ col + (1 - acc) * bg)
        outs['depth'].append((w @ z[:, None]) / acc.clamp_min(1e-6))
        outs['alpha'].append(acc)
        if fe is not None:
            outs['feat'].append(w @ fe)
    return {k: torch.cat(v, 0) for k, v in outs.items()}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


class Refiner:
    """Mapping optimisation over a sliding window of keyframes (SplaTAM/LangGS-style).

    Optimises the Gaussians visible in the window w.r.t. L1 colour + depth losses and,
    when features are present, a cosine loss to the dense VLM feature maps (this
    distils the language field into the Gaussians, as in LangGS-SLAM).
    """

    def __init__(self, device: str = 'cuda', res: int = 64, n_pix: int = 1024, lr: float = 5e-3,
                 w_depth: float = 0.5, w_feat: float = 0.2, max_gaussians: int = 8000):
        self.dev = device
        self.res = res
        self.n_pix = n_pix
        self.lr = lr
        self.w_depth = w_depth
        self.w_feat = w_feat
        self.max_g = max_gaussians

    def refine(self, gmap, keyframes: list, iters: int = 10) -> dict:
        """keyframes: list of dicts with T_wc, rgb (H,W,3 uint8), depth (H,W), K, feat (D,h,w) or None."""
        if gmap.n < 50 or not keyframes or iters <= 0:
            return {}
        # Gaussians near the window's cameras
        cams = np.stack([k['T_wc'][:3, 3] for k in keyframes])
        d = np.min(np.linalg.norm(gmap.means[:gmap.n, None] - cams[None], axis=2), axis=1)
        idx = np.nonzero(d < 4.0)[0]
        if len(idx) > self.max_g:
            idx = np.sort(np.random.choice(idx, self.max_g, replace=False))
        if len(idx) < 50:
            return {}
        dev = self.dev
        P = {
            'means': torch.tensor(gmap.means[idx], device=dev, requires_grad=True),
            'log_scales': torch.tensor(gmap.log_scales[idx], device=dev, requires_grad=True),
            'quats': torch.tensor(gmap.quats[idx], device=dev, requires_grad=True),
            'colors': torch.tensor(gmap.colors[idx], device=dev, requires_grad=True),
            'opac': torch.tensor(np.log(np.clip(gmap.opacity[idx], 1e-3, 1 - 1e-3)
                                        / (1 - np.clip(gmap.opacity[idx], 1e-3, 1 - 1e-3))),
                                 device=dev, dtype=torch.float32, requires_grad=True),
        }
        use_feat = self.w_feat > 0 and keyframes[0].get('feat') is not None
        if use_feat:
            P['feats'] = torch.tensor(gmap.feats[idx].astype(np.float32), device=dev, requires_grad=True)
        lrs = {'means': self.lr * 0.1, 'log_scales': self.lr, 'quats': self.lr, 'colors': self.lr,
               'opac': self.lr * 5, 'feats': self.lr}
        opt = torch.optim.Adam([{'params': [v], 'lr': lrs[k]} for k, v in P.items()])
        kf_t = [self._prep(k, use_feat) for k in keyframes]
        last = 0.0
        for it in range(iters):
            kf = kf_t[it % len(kf_t)]
            sel = torch.randint(0, len(kf['pix']), (min(self.n_pix, len(kf['pix'])),), device=dev)
            out = render(P['means'], P['log_scales'], P['quats'], P['colors'], P['opac'],
                         kf['T_cw'], kf['K'], kf['H'], kf['W'], feats=P.get('feats'), pix=kf['pix'][sel])
            loss = (out['rgb'] - kf['rgb'][sel]).abs().mean()
            dm = kf['depth'][sel] > 0.1
            if dm.any():
                loss = loss + self.w_depth * (out['depth'][dm] - kf['depth'][sel][dm]).abs().mean()
            if use_feat:
                loss = loss + self.w_feat * (1 - F.cosine_similarity(out['feat'], kf['feat'][sel], dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            last = loss.detach().item()
        with torch.no_grad():
            gmap.means[idx] = P['means'].cpu().numpy()
            gmap.log_scales[idx] = P['log_scales'].clamp(-7, 0).cpu().numpy()
            gmap.quats[idx] = F.normalize(P['quats'], dim=-1).cpu().numpy()
            gmap.colors[idx] = P['colors'].clamp(0, 1).cpu().numpy()
            gmap.opacity[idx] = torch.sigmoid(P['opac']).cpu().numpy()
            if use_feat:
                gmap.feats[idx] = F.normalize(P['feats'], dim=-1).cpu().numpy().astype(np.float16)
        return {'loss': last, 'n_gaussians': len(idx)}

    def _prep(self, k, use_feat):
        H, W = k['rgb'].shape[:2]
        s = self.res / max(H, W)
        h, w = max(8, int(round(H * s))), max(8, int(round(W * s)))
        K = k['K'].copy()
        K[0] *= w / W
        K[1] *= h / H
        rgb = torch.tensor(k['rgb'], device=self.dev).permute(2, 0, 1)[None].float() / 255
        rgb = F.interpolate(rgb, (h, w), mode='area')[0].permute(1, 2, 0).reshape(-1, 3)
        dep = torch.tensor(np.nan_to_num(k['depth']), device=self.dev, dtype=torch.float32)[None, None]
        dep = F.interpolate(dep, (h, w), mode='nearest')[0, 0].reshape(-1, 1)
        ys, xs = torch.meshgrid(torch.arange(h, device=self.dev), torch.arange(w, device=self.dev), indexing='ij')
        out = {'rgb': rgb, 'depth': dep, 'H': h, 'W': w,
               'pix': torch.stack([xs.reshape(-1), ys.reshape(-1)], -1).float() + 0.5,
               'K': torch.tensor(K, device=self.dev, dtype=torch.float32),
               'T_cw': torch.tensor(np.linalg.inv(k['T_wc']), device=self.dev, dtype=torch.float32)}
        if use_feat and k.get('feat') is not None:
            f = torch.tensor(k['feat'], device=self.dev, dtype=torch.float32)[None]
            f = F.interpolate(f, (h, w), mode='bilinear', align_corners=False)[0]
            out['feat'] = F.normalize(f.reshape(f.shape[0], -1).T, dim=-1)
        return out
