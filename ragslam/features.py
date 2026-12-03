"""Dense vision-language features (the LSeg role in the proposal).

Default backend: CLIP ViT-B/32 (512-d, same space and size as LSeg's features), made
dense with the MaskCLIP trick: in the last transformer block, use each patch token's
value projection (skipping the query-key attention), then apply the post-layernorm
and the visual projection. This yields a per-patch embedding in CLIP's joint
image-text space, so pixels can be compared directly against text queries.

To use LSeg instead, subclass `DenseFeatureEncoder` and set `features.backend` to your
class path (see README).
"""
from __future__ import annotations

import importlib

import numpy as np
import torch
import torch.nn.functional as F


class DenseFeatureEncoder:
    dim: int = 512

    def dense(self, rgb: np.ndarray) -> torch.Tensor:
        """rgb (H,W,3) uint8 -> (D, h, w) L2-normalised feature map on self.device."""
        raise NotImplementedError

    def image_embedding(self, rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def text_embedding(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class ClipDenseEncoder(DenseFeatureEncoder):
    def __init__(self, model_name: str = 'openai/clip-vit-base-patch32',
                 device: str | None = None, image_size: int = 448):
        from transformers import CLIPModel, CLIPTokenizer
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == 'cuda':
            self.model = self.model.half()
        self.tok = CLIPTokenizer.from_pretrained(model_name)
        vc = self.model.config.vision_config
        self.patch = vc.patch_size
        self.native = vc.image_size
        self.image_size = image_size
        self.dim = self.model.config.projection_dim
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)

    def _prep(self, rgb: np.ndarray, size: int) -> torch.Tensor:
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        return x.to(self.model.dtype)

    def _pos_embed(self, n_side: int) -> torch.Tensor:
        pe = self.model.vision_model.embeddings.position_embedding.weight      # (1+g*g, C)
        cls, grid = pe[:1], pe[1:]
        g = int(round(grid.shape[0] ** 0.5))
        if g == n_side:
            return pe
        grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2).float()
        grid = F.interpolate(grid, size=(n_side, n_side), mode='bicubic', align_corners=False)
        grid = grid.permute(0, 2, 3, 1).reshape(n_side * n_side, -1).to(pe.dtype)
        return torch.cat([cls, grid], 0)

    @torch.no_grad()
    def dense(self, rgb: np.ndarray) -> torch.Tensor:
        vm = self.model.vision_model
        x = self._prep(rgb, self.image_size)
        n = self.image_size // self.patch
        emb = vm.embeddings
        patches = emb.patch_embedding(x).flatten(2).transpose(1, 2)            # (1,n*n,C)
        cls = emb.class_embedding.view(1, 1, -1).expand(1, 1, -1)
        h = torch.cat([cls, patches], 1) + self._pos_embed(n)[None]
        h = vm.pre_layrnorm(h)
        layers = vm.encoder.layers
        for layer in layers[:-1]:
            out = layer(h, None, None) if _needs_masks(layer) else layer(h)
            h = out[0] if isinstance(out, tuple) else out
        last = layers[-1]
        # MaskCLIP: value path only in the last block
        y = last.layer_norm1(h)
        v = last.self_attn.out_proj(last.self_attn.v_proj(y))
        h = h + v
        h = h + last.mlp(last.layer_norm2(h))
        h = vm.post_layernorm(h[:, 1:])
        f = self.model.visual_projection(h)                                   # (1,n*n,D)
        f = F.normalize(f.float(), dim=-1)
        return f[0].T.reshape(self.dim, n, n)

    @torch.no_grad()
    def image_embedding(self, rgb: np.ndarray) -> np.ndarray:
        x = self._prep(rgb, self.native)
        e = self.model.get_image_features(pixel_values=x)
        e = getattr(e, 'pooler_output', e)
        return F.normalize(e.float(), dim=-1)[0].cpu().numpy()

    @torch.no_grad()
    def text_embedding(self, texts: list[str]) -> np.ndarray:
        t = self.tok(texts, padding=True, return_tensors='pt').to(self.device)
        e = self.model.get_text_features(**t)
        e = getattr(e, 'pooler_output', e)
        return F.normalize(e.float(), dim=-1).cpu().numpy()


def _needs_masks(layer) -> bool:
    import inspect
    try:
        params = list(inspect.signature(layer.forward).parameters)
    except (TypeError, ValueError):
        return False
    return len(params) >= 3 and params[1] == 'attention_mask'


def build_encoder(backend: str = 'clip', **kw) -> DenseFeatureEncoder:
    if backend == 'clip':
        return ClipDenseEncoder(**kw)
    mod, cls = backend.rsplit('.', 1)
    return getattr(importlib.import_module(mod), cls)(**kw)
