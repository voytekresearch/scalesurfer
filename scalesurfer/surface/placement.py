"""Anatomical template placement: an affine from segmentation-label centroids.

The fsaverage template lives in fsaverage's tkr space. The extent placement of ``template.py`` fits only a
per-axis scale and shift to the hemisphere's bounding box, so a pitched or rolled head leaves the template
on the brain surface but slid along it (template vertex i lands 9-15 mm from its FreeSurfer correspondence
on the first OpenNeuro subjects, and every label inherited from fsaverage moves with it). Here the affine
(rotation, scale, shear, shift) is the weighted least-squares fit between the centroids of the ~100
aparc+aseg labels in fsaverage (``templates/fsaverage_label_centroids.npz``) and the same labels in the
subject's predicted segmentation: corresponding anatomy, so the fit is the best linear alignment of the
brain. On those subjects it leaves 4.2-5.0 mm to the correspondence, 0.5 mm from the best possible affine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .geometry import vox2tkr_affine

CENTROIDS_PATH = Path(__file__).resolve().parent / "templates" / "fsaverage_label_centroids.npz"
_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def build_fsaverage_centroids(freesurfer_home: str | Path, out: Path = CENTROIDS_PATH, min_voxels: int = 50) -> Path:
    """Label centroids of fsaverage's aparc+aseg in fsaverage tkr (surface) coordinates."""
    import nibabel as nib

    img = nib.load(str(Path(freesurfer_home) / "subjects" / "fsaverage" / "mri" / "aparc+aseg.mgz"))
    lab = torch.as_tensor(np.asarray(img.dataobj).astype(np.int64))
    labels, xyz, counts = label_centroids(lab)
    keep = (labels > 0) & (counts >= min_voxels)
    tkr = vox2tkr_affine(img)
    xyz_tkr = xyz[keep] @ tkr[:3, :3].T + tkr[:3, 3]
    np.savez(out, labels=labels[keep], xyz=xyz_tkr.astype(np.float64), counts=counts[keep])
    return out


def label_centroids(seg: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(labels, centroid voxel coordinates (L, 3), voxel counts) of every label in an integer volume."""
    seg = seg.long()
    flat = seg.reshape(-1)
    labels, inv = torch.unique(flat, return_inverse=True)
    grids = torch.meshgrid(*(torch.arange(n, device=seg.device, dtype=torch.float64) for n in seg.shape), indexing="ij")
    counts = torch.bincount(inv, minlength=len(labels)).double()
    xyz = torch.stack([torch.bincount(inv, weights=g.reshape(-1), minlength=len(labels)) for g in grids], 1) / counts[:, None]
    return labels.cpu().numpy(), xyz.cpu().numpy(), counts.cpu().numpy()


def _template_centroids(path: Path = CENTROIDS_PATH) -> tuple[np.ndarray, np.ndarray]:
    key = str(path)
    if key not in _CACHE:
        d = np.load(path)
        _CACHE[key] = (d["labels"].astype(np.int64), d["xyz"].astype(np.float64))
    return _CACHE[key]


def centroid_affine(seg_fs: torch.Tensor, *, min_voxels: int = 50, path: Path = CENTROIDS_PATH) -> np.ndarray:
    """4x4 affine mapping fsaverage tkr coordinates to the RAS-voxel frame of ``seg_fs`` (FreeSurfer label ids)."""
    t_labels, t_xyz = _template_centroids(path)
    labels, xyz, counts = label_centroids(seg_fs)
    lut = {int(l): i for i, l in enumerate(t_labels)}
    rows = [(lut[int(l)], i) for i, l in enumerate(labels) if int(l) in lut and counts[i] >= min_voxels]
    if len(rows) < 12:
        raise ValueError(f"only {len(rows)} labels shared with the fsaverage centroid table")
    ti, si = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    w = np.sqrt(np.sqrt(counts[si]))  # sqrt(count) weighting of squared residuals
    X = np.c_[t_xyz[ti], np.ones(len(ti))] * w[:, None]
    Y = xyz[si] * w[:, None]
    M, *_ = np.linalg.lstsq(X, Y, rcond=None)
    A = np.eye(4)
    A[:3, :4] = M.T
    return A


__all__ = ["CENTROIDS_PATH", "build_fsaverage_centroids", "centroid_affine", "label_centroids"]
