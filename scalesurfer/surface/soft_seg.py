"""Soft segmentation channels: the volume model's grouped probabilities as the surface network's segmentation input.

The surface network reads the segmentation as ``N_SEG_CHANNELS`` channels (``data.segmentation_channels``: one per
label group, "other non-zero", hemisphere sign). From argmax labels they are a boundary quantised to voxel faces; from
the softmax (each group's channel = the summed probability of its classes, hemisphere = P(left) - P(right)) they keep
the volume model's sub-voxel boundary and its uncertainty. The same function and quantisation serve the training cache
(scripts/training/build_soft_seg_cache.py) and inference, so a model sees the same input in both.

Payload (``data.soft_seg_volume`` reads it): ``{"origin": (3,) int64, "probs": (6, d, h, w) uint8 (probability x 255),
"hemi": (d, h, w) int8 ((P_left - P_right) x 127)}`` over the bounding box of non-background probability.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import SEG_CHANNEL_GROUPS
from .template import LEFT_HEMI_LABELS, RIGHT_HEMI_LABELS


def group_matrix(class_values: np.ndarray) -> torch.Tensor:
    """(8, n_classes) 0/1 rows: the label groups, "other non-zero", left, right (hemisphere = left - right)."""
    class_values = np.asarray(class_values)
    rows = [np.isin(class_values, g) for g in SEG_CHANNEL_GROUPS]
    covered = np.any(rows, axis=0)
    rows.append((class_values > 0) & ~covered)
    rows.append(np.isin(class_values, LEFT_HEMI_LABELS))
    rows.append(np.isin(class_values, RIGHT_HEMI_LABELS))
    return torch.as_tensor(np.stack(rows).astype(np.float32))


@torch.inference_mode()
def grouped_probabilities(model, x: torch.Tensor, G: torch.Tensor, chunk: int = 1 << 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Volume model (TransUNet3D) on x (1, 1, D, H, W), z-scored -> grouped probabilities (8, D, H, W) float16 and
    argmax class indices (D, H, W). The softmax is taken in float32 over all classes, chunk by chunk."""
    feat = model.forward_features(x)
    _, _, d, h, w = feat.shape
    flat = feat.flatten(2)
    n = d * h * w
    G = G.to(x.device)
    out = torch.empty((G.shape[0], n), dtype=torch.float16, device=x.device)
    arg = torch.empty(n, dtype=torch.int64, device=x.device)
    W = model.classifier.weight[:, :, None]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        z = F.conv1d(model._token_norm_dense_flat_chunk(flat[:, :, s:e]), W, model.classifier.bias)[0]   # (K, m)
        p = z.float().softmax(0)
        out[:, s:e] = (G @ p).half()
        arg[s:e] = z.argmax(0)
    return out.reshape(-1, d, h, w), arg.reshape(d, h, w)


def to_payload(P: torch.Tensor) -> dict:
    """Grouped probabilities (8, D, H, W) -> the quantised, bounding-boxed payload (on the CPU)."""
    probs = P[:6].float()
    hemi = P[6].float() - P[7].float()
    idx = torch.nonzero(probs.amax(0) > (1.0 / 255))
    if len(idx) == 0:
        lo, hi = np.zeros(3, dtype=np.int64), np.ones(3, dtype=np.int64)
    else:
        lo = idx.min(0).values.cpu().numpy(); hi = idx.max(0).values.cpu().numpy() + 1
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    return {
        "origin": torch.as_tensor(lo, dtype=torch.int64),
        "probs": (probs[(slice(None), *sl)] * 255).round().clamp(0, 255).to(torch.uint8).cpu().contiguous(),
        "hemi": (hemi[sl] * 127).round().clamp(-127, 127).to(torch.int8).cpu().contiguous(),
    }


def soft_seg_payload(model, t1: torch.Tensor, class_values: np.ndarray) -> dict:
    """Conformed T1 (D, H, W), raw intensities -> soft segmentation payload, z-scored exactly as for the cached
    argmax segmentation (whole-volume mean and std)."""
    device = next(model.parameters()).device
    x = t1.float()
    x = ((x - x.mean()) / x.std().clamp_min(1e-6))[None, None].to(device)
    P, _ = grouped_probabilities(model, x, group_matrix(class_values))
    return to_payload(P)


__all__ = ["group_matrix", "grouped_probabilities", "soft_seg_payload", "to_payload"]
