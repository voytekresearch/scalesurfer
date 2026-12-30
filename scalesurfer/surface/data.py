"""Datasets, input-channel construction, cropping and augmentation for surface training.

Training samples come from a tensor root (``<root>/<subject>/mri/orig.pt``, conformed T1) and a
surface cache (``<cache>/<subject>/``: the FS8 volume model's ``aparc+aseg_pred.pt`` and the
ground-truth ``surfaces.pt``, written by ``scripts/training/build_surface_cache.py``). Defaults are
under ``data/`` (see ``DATA_ROOT``); the layout is described in ``docs/training.md``.
"""

from __future__ import annotations

import os

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .geometry import SURFACE_NAMES, vertex_incident_faces
from .template import HEMIS, LEFT_HEMI_LABELS, RIGHT_HEMI_LABELS, SurfaceTemplate, hemisphere_voxel_coords


REPO_ROOT = Path(__file__).resolve().parents[2]
# Training-data folder: the clone's ``data/`` unless SCALESURFER_DATA_DIR is set (needed when the package is
# installed from a wheel, where REPO_ROOT is site-packages). Inference never reads these defaults.
DATA_ROOT = Path(os.environ.get("SCALESURFER_DATA_DIR", REPO_ROOT / "data")).expanduser()
DEFAULT_TENSORS_ROOT = DATA_ROOT / "tensors_gcloud"
DEFAULT_CACHE_ROOT = DATA_ROOT / "surface_cache"
DEFAULT_FS_ROOT = DATA_ROOT / "fs8_freesurfer_stats_cache"

# Label groups turned into soft input channels (order matters: see N_SEG_CHANNELS).
WHITE_MATTER_LABELS = (2, 41, 251, 252, 253, 254, 255, 77)
CORTEX_LABELS = (3, 42, *range(1000, 1036), *range(2000, 2036))
SUBCORTICAL_GM_LABELS = (10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60)
CSF_LABELS = (4, 5, 14, 15, 24, 31, 43, 44, 63, 72)
INFRATENTORIAL_LABELS = (7, 8, 16, 46, 47)
SEG_CHANNEL_GROUPS = (
    WHITE_MATTER_LABELS,
    CORTEX_LABELS,
    SUBCORTICAL_GM_LABELS,
    CSF_LABELS,
    INFRATENTORIAL_LABELS,
)
N_SEG_CHANNELS = len(SEG_CHANNEL_GROUPS) + 2  # + "other non-zero" + hemisphere sign
N_INPUT_CHANNELS = 1 + N_SEG_CHANNELS
CEREBRUM_LABELS = tuple(sorted(set(LEFT_HEMI_LABELS) | set(RIGHT_HEMI_LABELS)))


def _isin(seg: torch.Tensor, labels) -> torch.Tensor:
    return torch.isin(seg, torch.as_tensor(labels, dtype=seg.dtype, device=seg.device))


def segmentation_channels(seg: torch.Tensor) -> torch.Tensor:
    """Turn an integer aparc+aseg volume (..., D, H, W) into ``N_SEG_CHANNELS`` float channels."""
    seg = seg.to(torch.int64)
    channels = [_isin(seg, group).float() for group in SEG_CHANNEL_GROUPS]
    covered = torch.stack(channels).sum(0) > 0
    channels.append(((seg > 0) & ~covered).float())
    hemi = _isin(seg, LEFT_HEMI_LABELS).float() - _isin(seg, RIGHT_HEMI_LABELS).float()
    channels.append(hemi)
    return torch.stack(channels, dim=0)


def soft_seg_volume(soft: dict, shape, device=None, dtype=torch.float16) -> torch.Tensor:
    """(N_SEG_CHANNELS, *shape) soft segmentation channels from a ``soft_seg.pt`` payload
    (scripts/training/build_soft_seg_cache.py): the label-group probabilities and "other non-zero" (uint8, x255) and the
    hemisphere sign P(left) - P(right) (int8, x127), in ``segmentation_channels`` order, stored over a bounding box at
    ``origin``; 0 outside it (background), as the one-hot channels are."""
    out = torch.zeros((N_SEG_CHANNELS, *[int(v) for v in shape]), dtype=dtype, device=device)
    o = [int(v) for v in soft["origin"]]
    probs, hemi = soft["probs"], soft["hemi"]
    sl = tuple(slice(o[i], o[i] + int(probs.shape[1 + i])) for i in range(3))
    out[(slice(0, N_SEG_CHANNELS - 1), *sl)] = (probs.to(device).float() / 255.0).to(dtype)
    out[(N_SEG_CHANNELS - 1, *sl)] = (hemi.to(device).float() / 127.0).to(dtype)
    return out


def zscore(volume: torch.Tensor) -> torch.Tensor:
    volume = volume.float()
    return (volume - volume.mean()) / volume.std().clamp_min(1e-6)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a (D, H, W) volume, sigma in voxels, zero padding."""
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    y = x[None, None]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
        y = F.conv3d(F.pad(y, pad), k.reshape(shape))
    return y[0, 0]


def tissue_normalised_t1(t1: torch.Tensor, seg: torch.Tensor, sigma_mm: float = 4.0) -> torch.Tensor:
    """T1 rescaled so local white matter = 1 and local cortex = 0.

    FreeSurfer places its surfaces on bias-corrected intensities normalised to a fixed white-matter level, so its
    boundary is a fixed level of the *locally* normalised image. Our T1 is the raw conformed image with one global
    z-score, so the same level sits at different raw intensities across the brain, and the surface model shows it:
    its signed white offset follows the local white-matter brightness (diagnostic 18). Local means are Gaussian-
    weighted over the segmentation's white matter and cortex (normalised convolution, computed at half resolution);
    far from either tissue they fall back to the global means.
    """
    t1 = t1.float()
    wm = _isin(seg, WHITE_MATTER_LABELS).float()
    gm = _isin(seg, CORTEX_LABELS).float()
    w_glob = (t1 * wm).sum() / wm.sum().clamp_min(1.0)
    g_glob = (t1 * gm).sum() / gm.sum().clamp_min(1.0)
    half = lambda v: F.avg_pool3d(v[None, None], 2, ceil_mode=True)[0, 0]
    t1h, wmh, gmh = half(t1), half(wm), half(gm)
    s, eps = sigma_mm / 2.0, 1e-2
    w_loc = (_blur(t1h * wmh, s) + eps * w_glob) / (_blur(wmh, s) + eps)
    g_loc = (_blur(t1h * gmh, s) + eps * g_glob) / (_blur(gmh, s) + eps)
    up = lambda v: F.interpolate(v[None, None], size=t1.shape, mode="trilinear", align_corners=False)[0, 0]
    w_loc, g_loc = up(w_loc), up(g_loc)
    contrast = (w_loc - g_loc).clamp_min(0.05 * float(w_glob.clamp_min(1e-3)))
    return ((t1 - g_loc) / contrast).clamp(-3.0, 3.0)


def build_input_volume(t1: torch.Tensor, seg: torch.Tensor, tissue_norm: bool = False, soft: torch.Tensor | None = None) -> torch.Tensor:
    """(C, D, H, W) network input from a z-scored T1 and integer segmentation; with ``tissue_norm`` a last channel
    holds the locally tissue-normalised T1 (``tissue_normalised_t1``). With ``soft`` ((N_SEG_CHANNELS, D, H, W), the
    volume model's grouped probabilities, ``soft_seg_volume``) the segmentation channels are those instead of the
    one-hot channels of ``seg``."""
    chans = [zscore(t1)[None], soft.float() if soft is not None else segmentation_channels(seg)]
    if tissue_norm:
        chans.append(tissue_normalised_t1(t1, seg)[None])
    return torch.cat(chans, dim=0)


def brain_center(seg: torch.Tensor) -> np.ndarray:
    coords = torch.nonzero(_isin(seg, CEREBRUM_LABELS), as_tuple=False).float()
    if coords.shape[0] == 0:
        return np.array(seg.shape, dtype=np.float64) / 2.0
    return coords.mean(0).cpu().numpy().astype(np.float64)


def crop_origin_for_center(center: np.ndarray, crop_shape, volume_shape) -> np.ndarray:
    origin = np.rint(np.asarray(center, dtype=np.float64) - np.asarray(crop_shape, dtype=np.float64) / 2.0)
    upper = np.asarray(volume_shape, dtype=np.float64) - np.asarray(crop_shape, dtype=np.float64)
    return np.clip(origin, 0.0, np.maximum(upper, 0.0))


# --------------------------------------------------------------------------- #
# Split handling
# --------------------------------------------------------------------------- #
def subject_id_from_tensor_path(path: str | Path) -> str:
    return Path(path).resolve().parent.parent.name


def surface_split(
    tensors_root: str | Path = DEFAULT_TENSORS_ROOT,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    *,
    seed: int = 1337,
    ratios=(0.8, 0.1, 0.1),
) -> dict[str, list[str]]:
    """Train/val/test subject ids: the FS8 volume split restricted to cached subjects."""
    from scalesurfer.experiments import build_v8_split_from_root

    split = build_v8_split_from_root(tensors_root=Path(tensors_root), seed=seed, ratios=ratios)
    cache_root = Path(cache_root)

    def _ok(sid: str) -> bool:
        return (cache_root / sid / "surfaces.pt").exists() and (cache_root / sid / "aparc+aseg_pred.pt").exists()

    out = {}
    for key in ("train", "val", "test"):
        ids = [subject_id_from_tensor_path(p) for p in split[f"x_{key}"]]
        out[key] = [sid for sid in ids if _ok(sid)]
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class SurfaceSample:
    subject: str
    t1: torch.Tensor                      # (256, 256, 256) float32, raw conformed intensities
    seg: torch.Tensor                     # (256, 256, 256) int16 predicted aparc+aseg
    gt: dict[str, dict[str, torch.Tensor]]  # name -> {"vertices": (N,3) f32 RAS-vox, "faces": (F,3) i64}
    tkr_from_ras_voxel: torch.Tensor      # (4, 4)
    brain_center: np.ndarray | None = None          # precomputed in loader workers
    init_affines: dict[str, np.ndarray] | None = None
    soft: dict | None = None                        # soft_seg.pt payload (soft segmentation channels), if the model reads them


class SurfaceSubjectDataset(Dataset):
    def __init__(
        self,
        subjects: list[str],
        *,
        tensors_root: str | Path = DEFAULT_TENSORS_ROOT,
        cache_root: str | Path = DEFAULT_CACHE_ROOT,
        load_gt: bool = True,
        template: SurfaceTemplate | None = None,
        fs_root: str | Path = DEFAULT_FS_ROOT,
        load_labels: bool = True,
        soft_seg: bool = False,
    ):
        self.subjects = [str(s) for s in subjects]
        # ``tensors_root`` may be one directory or several (list/tuple or os.pathsep-joined string);
        # each subject is looked up in the first root that contains it, so extra training subjects
        # can live outside the original FS8 tensor tree without changing that tree's split.
        roots = tensors_root.split(os.pathsep) if isinstance(tensors_root, str) else list(tensors_root) if isinstance(tensors_root, (list, tuple)) else [tensors_root]
        self.tensors_roots = [Path(r) for r in roots]
        self.tensors_root = self.tensors_roots[0]
        self.cache_root = Path(cache_root)
        self.fs_root = Path(fs_root)
        self.load_gt = bool(load_gt)
        self.load_labels = bool(load_labels)
        self.soft_seg = bool(soft_seg)  # also load the volume model's soft segmentation channels (soft_seg.pt)
        # CPU-side template placement is done here so DataLoader workers absorb it.
        self.template = template

    def _gt_thickness(self, sid: str, hemi: str) -> torch.Tensor | None:
        path = self.cache_root / sid / "thickness.pt"
        if not path.exists():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return payload[hemi].float() if hemi in payload else None

    def _gt_labels(self, sid: str, hemi: str) -> torch.Tensor | None:
        """Per-vertex Desikan-Killiany label indices of the subject's white surface (``labels.pt`` cache)."""
        path = self.cache_root / sid / "labels.pt"
        if not path.exists():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return payload[hemi].to(torch.int64) if hemi in payload else None

    def _tensor_dir(self, sid: str) -> Path:
        for root in self.tensors_roots:
            if (root / sid / "mri" / "orig.pt").exists():
                return root / sid
        raise FileNotFoundError(f"{sid}: orig.pt not found under {[str(r) for r in self.tensors_roots]}")

    def __len__(self) -> int:
        return len(self.subjects)

    def __getitem__(self, index: int) -> SurfaceSample:
        sid = self.subjects[int(index)]
        t1 = torch.load(self._tensor_dir(sid) / "mri" / "orig.pt", map_location="cpu", weights_only=True).float()
        seg = torch.load(self.cache_root / sid / "aparc+aseg_pred.pt", map_location="cpu", weights_only=True).to(torch.int16)
        gt: dict[str, dict[str, torch.Tensor]] = {}
        tkr = torch.eye(4)
        if self.load_gt:
            payload = torch.load(self.cache_root / sid / "surfaces.pt", map_location="cpu", weights_only=False)
            tkr = payload["tkr_from_ras_voxel"].double()
            for name in SURFACE_NAMES:
                faces = payload[name]["faces"].long()
                gt[name] = {
                    "vertices": payload[name]["vertices"].float(),
                    "faces": faces,
                    "vertex_faces": torch.as_tensor(vertex_incident_faces(faces.numpy(), int(payload[name]["vertices"].shape[0]))),
                }
                if self.load_labels:
                    labels = self._gt_labels(sid, name[:2])
                    if labels is not None and labels.shape[0] == gt[name]["vertices"].shape[0]:
                        gt[name]["labels"] = labels
                if name.endswith("white"):
                    thick = self._gt_thickness(sid, name[:2])
                    if thick is not None and thick.shape[0] == gt[name]["vertices"].shape[0]:
                        gt[name]["thickness"] = thick
        seg = seg.squeeze()
        center, init_affines = None, None
        if self.template is not None:
            center = brain_center(seg)
            init_affines = {hemi: self.template[hemi].initial_affine_from_segmentation(seg) for hemi in HEMIS}
        soft = torch.load(self.cache_root / sid / "soft_seg.pt", map_location="cpu", weights_only=True) if self.soft_seg else None
        return SurfaceSample(subject=sid, t1=t1.squeeze(), seg=seg, gt=gt, tkr_from_ras_voxel=tkr, brain_center=center, init_affines=init_affines,
                             soft=soft)


def collate_single(batch: list[SurfaceSample]) -> SurfaceSample:
    if len(batch) != 1:
        raise ValueError("Surface training uses one subject per step")
    return batch[0]


def collate_list(batch: list[SurfaceSample]) -> list[SurfaceSample]:
    return list(batch)


# --------------------------------------------------------------------------- #
# Device-side preparation: augmentation, cropping, template placement
# --------------------------------------------------------------------------- #
def random_affine_about(center: np.ndarray, *, rng: np.random.Generator, max_rotation_deg: float, scale_range: tuple[float, float], max_translation: float) -> np.ndarray:
    """Random rotation/scale/translation (4x4, RAS-voxel frame) that keeps ``center`` roughly fixed."""
    angles = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    scale = np.diag(rng.uniform(scale_range[0], scale_range[1], size=3))
    linear = rz @ ry @ rx @ scale
    translation = rng.uniform(-max_translation, max_translation, size=3)
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = center - linear @ center + translation
    return affine


def _apply(affine: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    return pts @ affine[:3, :3].T + affine[:3, 3]


def resample_crop(volume: torch.Tensor, inverse_affine: torch.Tensor, origin: torch.Tensor, crop_shape, *, mode: str) -> torch.Tensor:
    """Sample ``volume`` (D, H, W) on the crop grid of the augmented frame.

    Crop voxel ``idx`` sits at augmented coordinate ``origin + idx``; its value
    is ``volume(inverse_affine @ (origin + idx))`` by trilinear or nearest
    interpolation.
    """
    device = volume.device
    d, h, w = (int(v) for v in crop_shape)
    ii, jj, kk = torch.meshgrid(
        torch.arange(d, device=device, dtype=torch.float32),
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([ii, jj, kk], dim=-1).reshape(-1, 3) + origin.to(device, torch.float32)
    src = _apply(inverse_affine.to(device, torch.float32), coords)
    size = torch.as_tensor(volume.shape, dtype=torch.float32, device=device)
    norm = (src + 0.5) / size * 2.0 - 1.0
    grid = norm[:, [2, 1, 0]].view(1, d, h, w, 3)
    out = F.grid_sample(volume[None, None].float(), grid, mode=mode, padding_mode="zeros", align_corners=False)
    return out[0, 0]


@dataclass
class PreparedSubject:
    subject: str
    volume: torch.Tensor                 # (1, C, D, H, W)
    crop_origin: torch.Tensor            # (3,)
    init_vertices: dict[str, torch.Tensor]
    gt: dict[str, dict[str, torch.Tensor]]  # augmented GT meshes on device (may be empty)
    affine: torch.Tensor                 # (4, 4) augmentation affine (identity at eval)
    init_affines: dict[str, np.ndarray]  # hemi -> template(tkr) -> RAS-vox (pre-augmentation)


def prepare_subject(
    sample: SurfaceSample,
    template: SurfaceTemplate,
    *,
    crop_shape,
    device,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    max_rotation_deg: float = 5.0,
    scale_range: tuple[float, float] = (0.95, 1.05),
    max_translation: float = 3.0,
    intensity_augment: bool = True,
    tissue_norm: bool = False,
) -> PreparedSubject:
    seg_cpu = sample.seg
    center = sample.brain_center if sample.brain_center is not None else brain_center(seg_cpu)
    affine_np = np.eye(4)
    if augment:
        rng = rng or np.random.default_rng()
        affine_np = random_affine_about(center, rng=rng, max_rotation_deg=max_rotation_deg, scale_range=scale_range, max_translation=max_translation)
    affine = torch.as_tensor(affine_np, dtype=torch.float32)
    inverse = torch.as_tensor(np.linalg.inv(affine_np), dtype=torch.float32)
    aug_center = (affine[:3, :3] @ torch.as_tensor(center, dtype=torch.float32) + affine[:3, 3]).numpy()
    origin_np = crop_origin_for_center(aug_center, crop_shape, seg_cpu.shape)
    origin = torch.as_tensor(origin_np, dtype=torch.float32)

    t1 = sample.t1.to(device, non_blocking=True)
    seg = seg_cpu.to(device, non_blocking=True)
    if augment and intensity_augment:
        gamma = float(rng.uniform(0.8, 1.25))
        t1 = t1.clamp_min(0.0) ** gamma
        t1 = t1 * float(rng.uniform(0.9, 1.1)) + torch.randn_like(t1) * float(rng.uniform(0.0, 3.0))
    soft = soft_seg_volume(sample.soft, seg_cpu.shape, device) if sample.soft is not None else None
    soft_crop = None
    if augment:
        t1_crop = resample_crop(t1, inverse, origin, crop_shape, mode="bilinear")
        seg_crop = resample_crop(seg.float(), inverse, origin, crop_shape, mode="nearest").round().to(torch.int64)
        if soft is not None:
            soft_crop = torch.stack([resample_crop(c, inverse, origin, crop_shape, mode="bilinear") for c in soft])
    else:
        # Identity affine: a plain slice is exact and much cheaper than grid_sample.
        o = [int(v) for v in origin_np]
        sl = tuple(slice(o[i], o[i] + int(crop_shape[i])) for i in range(3))
        t1_crop = t1[sl]
        seg_crop = seg[sl].to(torch.int64)
        if soft is not None:
            soft_crop = soft[(slice(None), *sl)]
        if tuple(t1_crop.shape) != tuple(int(v) for v in crop_shape):  # volume smaller than the crop
            t1_crop = resample_crop(t1, inverse, origin, crop_shape, mode="bilinear")
            seg_crop = resample_crop(seg.float(), inverse, origin, crop_shape, mode="nearest").round().to(torch.int64)
            if soft is not None:
                soft_crop = torch.stack([resample_crop(c, inverse, origin, crop_shape, mode="bilinear") for c in soft])
    volume = build_input_volume(t1_crop, seg_crop, tissue_norm, soft=soft_crop)[None]

    init_vertices: dict[str, torch.Tensor] = {}
    init_affines: dict[str, np.ndarray] = {}
    aff_dev = affine.to(device)
    for hemi in HEMIS:
        H = template[hemi]
        A = sample.init_affines[hemi] if sample.init_affines is not None else H.initial_affine_from_segmentation(seg_cpu)
        init_affines[hemi] = A
        white, pial = H.placed(A)
        init_vertices[f"{hemi}.white"] = _apply(aff_dev, white.to(device))
        init_vertices[f"{hemi}.pial"] = _apply(aff_dev, pial.to(device))

    gt: dict[str, dict[str, torch.Tensor]] = {}
    for name, mesh in sample.gt.items():
        gt[name] = {"vertices": _apply(aff_dev, mesh["vertices"].to(device)), "faces": mesh["faces"].to(device)}
        if "thickness" in mesh:
            # the augmentation may scale the anatomy; thickness targets scale with it (isotropic part)
            iso_scale = float(abs(np.linalg.det(affine_np[:3, :3]))) ** (1.0 / 3.0)
            gt[name]["thickness"] = mesh["thickness"].to(device) * iso_scale
        if "vertex_faces" in mesh:
            gt[name]["vertex_faces"] = mesh["vertex_faces"].to(device)
        if "labels" in mesh:
            gt[name]["labels"] = mesh["labels"].to(device)
    return PreparedSubject(
        subject=sample.subject,
        volume=volume,
        crop_origin=origin,
        init_vertices=init_vertices,
        gt=gt,
        affine=affine,
        init_affines=init_affines,
    )


@dataclass
class PreparedBatch:
    subjects: list[PreparedSubject]
    volume: torch.Tensor        # (B, C, D, H, W)
    crop_origin: torch.Tensor   # (B, 3)
    init_vertices: dict[str, torch.Tensor]  # name -> (B, N, 3)


def prepare_batch(samples: list[SurfaceSample], template: SurfaceTemplate, **kwargs) -> PreparedBatch:
    prepared = [prepare_subject(s, template, **kwargs) for s in samples]
    return PreparedBatch(
        subjects=prepared,
        volume=torch.cat([p.volume for p in prepared], dim=0),
        crop_origin=torch.stack([p.crop_origin for p in prepared], dim=0),
        init_vertices={name: torch.stack([p.init_vertices[name] for p in prepared], dim=0) for name in prepared[0].init_vertices},
    )


__all__ = [
    "CEREBRUM_LABELS",
    "PreparedBatch",
    "collate_list",
    "prepare_batch",
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_FS_ROOT",
    "DEFAULT_TENSORS_ROOT",
    "N_INPUT_CHANNELS",
    "N_SEG_CHANNELS",
    "soft_seg_volume",
    "PreparedSubject",
    "SurfaceSample",
    "SurfaceSubjectDataset",
    "brain_center",
    "build_input_volume",
    "collate_single",
    "crop_origin_for_center",
    "prepare_subject",
    "resample_crop",
    "segmentation_channels",
    "subject_id_from_tensor_path",
    "tissue_normalised_t1",
    "surface_split",
    "zscore",
]
