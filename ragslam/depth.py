"""Depth for the RGB-D pipeline.

The TurtleBot 4's stock OAK-D config publishes only the 250x250 RGB preview, so two
sources are supported:

* ``topic``: a real depth image (e.g. after enabling stereo depth on the OAK-D Pro);
  handled by the ROS node, nothing to do here.
* ``mono``: metric monocular depth (Depth Anything V2, indoor metric head) whose scale
  is corrected online with the 2-D lidar: scan points are projected into the image
  and the median ratio lidar_z / predicted_z is tracked with an EMA.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import project


class MonoDepth:
    def __init__(self, model_name: str = 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf',
                 device: str | None = None, input_size: int = 518, scale_ema: float = 0.9):
        from transformers import AutoModelForDepthEstimation
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name).to(self.device).eval()
        self.input_size = input_size - input_size % 14
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.scale = 1.0
        self.scale_ema = scale_ema
        self.scale_samples = 0

    @torch.no_grad()
    def predict(self, rgb: np.ndarray) -> np.ndarray:
        H, W = rgb.shape[:2]
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bicubic', align_corners=False)
        x = (x - self.mean) / self.std
        d = self.model(pixel_values=x).predicted_depth                   # (1,h,w) meters
        d = F.interpolate(d[:, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0]
        return d.float().cpu().numpy() * self.scale

    def correct_scale(self, depth: np.ndarray, scan_pts_cam: np.ndarray, K: np.ndarray,
                      min_pts: int = 15) -> bool:
        """Update the scale from lidar points expressed in the camera optical frame.

        ``depth`` must be the *already scaled* prediction for this frame. It is
        rescaled in place. Returns True if the scale was updated.
        """
        if scan_pts_cam is None or len(scan_pts_cam) == 0:
            return False
        H, W = depth.shape
        uv, z = project(scan_pts_cam, K)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        m = (z > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if m.sum() < min_pts:
            return False
        pred = depth[v[m], u[m]]
        ok = pred > 0.1
        if ok.sum() < min_pts:
            return False
        ratio = float(np.median(z[m][ok] / pred[ok]))
        if not (0.3 < ratio < 3.0):
            return False
        new_scale = self.scale * ratio
        a = self.scale_ema if self.scale_samples > 0 else 0.0
        updated = a * self.scale + (1 - a) * new_scale
        depth *= updated / self.scale
        self.scale = updated
        self.scale_samples += 1
        return True


def scan_to_points(ranges: np.ndarray, angle_min: float, angle_inc: float,
                   range_min: float, range_max: float) -> np.ndarray:
    """LaserScan -> (N,3) points in the laser frame."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
    m = np.isfinite(r) & (r > range_min) & (r < range_max)
    r, a = r[m], a[m]
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], axis=1)
