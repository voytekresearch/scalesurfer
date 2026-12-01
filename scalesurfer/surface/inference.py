"""Inference for the ScaleSurfer surface model and FreeSurfer-format export."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from scalesurfer.data import build_label_lut, default_aparc_aseg_label_values

from .data import CEREBRUM_LABELS, PreparedSubject, SurfaceSample, _isin, brain_center, prepare_subject
from .export import fs_style_thickness_fast, write_fs_label_fast
from .geometry import (
    HEMIS,
    SURFACE_NAMES,
    apply_affine,
    conformed_tkr_from_ras_voxel,
    face_areas,
    tkr_from_ras_voxel_affine,
    vertex_normals,
    volume_info_from_image,
    write_fs_annot,
    write_fs_overlay,
    write_fs_surface,
)
from .losses import nearest_neighbor
from .model import SURFACE_ORDER, SurfaceNet, SurfaceNetConfig
from .parcellation import sample_parcellation
from .template import DEFAULT_TEMPLATE_PATH, SurfaceTemplate, _hemi_labels, extent_affine, load_template, point_extent


SURFACE_MODEL_FILENAME = "surfacenet.safetensors"
SURFACE_PROVENANCE_FILENAME = "scalesurfer_surfaces.json"
DEFAULT_SURFACE_HF_REPO = "scalesurfer-surface"
_DENSE_CLASS_VALUES = None


def dense_class_values() -> torch.Tensor:
    global _DENSE_CLASS_VALUES
    if _DENSE_CLASS_VALUES is None:
        _DENSE_CLASS_VALUES, _ = build_label_lut(default_aparc_aseg_label_values())
    return _DENSE_CLASS_VALUES


def segmentation_to_fs_labels(seg: torch.Tensor) -> torch.Tensor:
    """Accept either dense class indices (ScaleSurfer ``aparc+aseg.pt``) or FreeSurfer label ids."""
    seg = torch.as_tensor(seg).squeeze().to(torch.int64)
    values = dense_class_values()
    if int(seg.max()) < int(values.numel()) and not bool(torch.isin(seg.unique(), values[values >= 1000]).any()):
        # Dense indices never exceed the class count, and FreeSurfer label volumes
        # always contain cortical labels >= 1000; the two conditions disambiguate.
        return values[seg].to(torch.int16)
    return seg.to(torch.int16)


def segmentation_to_fs_labels_on(seg: torch.Tensor, device) -> torch.Tensor:
    """``segmentation_to_fs_labels`` computed on ``device`` (same values)."""
    seg = torch.as_tensor(seg).squeeze().to(device).to(torch.int64)
    values = dense_class_values().to(seg.device)
    if int(seg.max()) < int(values.numel()) and not bool(torch.isin(seg.unique(), values[values >= 1000]).any()):
        return values[seg].to(torch.int16)
    return seg.to(torch.int16)


def inference_brain_center(seg: torch.Tensor, crop_shape) -> np.ndarray:
    """``data.brain_center`` on the device of ``seg``, from exact integer coordinate sums.

    prepare_subject only uses the centre through ``rint(center - crop / 2)``; when that is
    within float noise of a .5 tie the CPU version is used, so the crop origin is always the same.
    """
    coords = torch.nonzero(_isin(seg, CEREBRUM_LABELS), as_tuple=False)
    if coords.shape[0] == 0:
        return np.array(seg.shape, dtype=np.float64) / 2.0
    center = (coords.sum(0).double() / coords.shape[0]).cpu().numpy()
    x = center.astype(np.float32).astype(np.float64) - np.asarray(crop_shape, dtype=np.float64) / 2.0
    if np.any(np.abs(x - np.floor(x) - 0.5) < 1e-2):
        return brain_center(seg.cpu())
    return center


def inference_extent_affines(template: SurfaceTemplate, seg: torch.Tensor, max_points: int = 200_000, seed: int = 0) -> dict[str, np.ndarray]:
    """``template[hemi].initial_affine_from_segmentation(seg)`` with the voxel search on the device of ``seg``.

    Same voxels and same seeded CPU subsample as ``template.hemisphere_voxel_coords`` (whose defaults
    ``max_points`` / ``seed`` mirror), so the affines are identical.
    """
    out = {}
    for hemi in HEMIS:
        coords = torch.nonzero(_isin(seg, _hemi_labels(hemi)), as_tuple=False)
        if coords.shape[0] == 0:
            raise ValueError(f"Segmentation contains no {hemi} cerebral voxels")
        if coords.shape[0] > max_points:
            g = torch.Generator().manual_seed(int(seed))
            idx = torch.randperm(coords.shape[0], generator=g)[:max_points]
            coords = coords[idx.to(coords.device)]
        lo, hi = point_extent(coords.cpu().numpy().astype(np.float64))
        ref_lo, ref_hi = template[hemi].reference_extent
        out[hemi] = extent_affine(ref_lo, ref_hi, lo, hi)
    return out


def inference_sample(t1: torch.Tensor, seg: torch.Tensor, subject: str, device, crop_shape, extent_template: SurfaceTemplate | None = None) -> SurfaceSample:
    """SurfaceSample on ``device`` with the centre (and extent affines) precomputed there, so
    ``prepare_subject`` makes no full-volume CPU passes. Same values as the plain CPU sample."""
    seg_fs = segmentation_to_fs_labels_on(seg, device)
    t1 = torch.as_tensor(t1).to(device).float().squeeze()
    affines = inference_extent_affines(extent_template, seg_fs) if extent_template is not None else None
    return SurfaceSample(subject=subject, t1=t1, seg=seg_fs, gt={}, tkr_from_ras_voxel=torch.eye(4),
                         brain_center=inference_brain_center(seg_fs, crop_shape), init_affines=affines)


def resolve_surface_checkpoint_path(checkpoint_path: str | Path | None = None, *, local_files_only: bool = False) -> Path:
    """Explicit path, ``SCALESURFER_SURFACE_MODEL_DIR``, or the Hugging Face release."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Surface checkpoint does not exist: {path}")
        return path
    model_root = os.environ.get("SCALESURFER_SURFACE_MODEL_DIR")
    if model_root:
        for name in (SURFACE_MODEL_FILENAME, "surfacenet_best.pt"):
            candidate = Path(model_root).expanduser() / name
            if candidate.exists():
                return candidate
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install huggingface-hub or set SCALESURFER_SURFACE_MODEL_DIR") from exc
    namespace = os.environ.get("SCALESURFER_HF_NAMESPACE", "rphammonds").strip().strip("/")
    repo_id = f"{namespace}/{DEFAULT_SURFACE_HF_REPO}" if namespace else DEFAULT_SURFACE_HF_REPO
    hf_hub_download(repo_id=repo_id, filename="config.json", repo_type="model", local_files_only=local_files_only)
    return Path(hf_hub_download(repo_id=repo_id, filename=SURFACE_MODEL_FILENAME, repo_type="model", local_files_only=local_files_only))


def load_surface_checkpoint(path: str | Path) -> tuple[dict, SurfaceNetConfig, dict]:
    """Return ``(state_dict, model_config, metadata)`` from ``.pt`` or ``.safetensors``."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        config_path = path.with_name("config.json")
        payload = json.loads(config_path.read_text()) if config_path.exists() else {}
        model_cfg = SurfaceNetConfig.from_dict(payload.get("model_config", payload))
        return state, model_cfg, payload
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state" not in ckpt:
        raise ValueError(f"Checkpoint missing model_state: {path}")
    model_cfg = SurfaceNetConfig.from_dict(ckpt.get("model_config", {}))
    meta = {k: v for k, v in ckpt.items() if k not in {"model_state", "optimizer_state"}}
    return ckpt["model_state"], model_cfg, meta


def export_surface_checkpoint(source: str | Path, output_dir: str | Path) -> Path:
    """Write a release bundle (``surfacenet.safetensors`` + ``config.json``) from a training checkpoint."""
    from safetensors.torch import save_file

    state, model_cfg, meta = load_surface_checkpoint(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(output_dir / SURFACE_MODEL_FILENAME), metadata={"format": "pt"})
    payload = {
        "model_type": "scalesurfer-surfacenet",
        "model_config": model_cfg.to_dict(),
        "template": Path(DEFAULT_TEMPLATE_PATH).name,
        "source_checkpoint": str(Path(source).resolve()),
        "epoch": meta.get("epoch"),
        "best_val_assd": meta.get("best_val_assd"),
        "exported_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    (output_dir / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    return output_dir / SURFACE_MODEL_FILENAME


@dataclass
class SurfacePrediction:
    subject: str
    vertices_ras_voxel: dict[str, np.ndarray]   # name -> (N, 3) float32
    faces: dict[str, np.ndarray]                # hemi -> (F, 3) int32
    init_affines: dict[str, np.ndarray]
    timings: dict[str, float] = field(default_factory=dict)
    parcellation: dict[str, np.ndarray] = field(default_factory=dict)  # hemi -> (N,) DK index sampled from aparc+aseg

    def vertices_tkr(self, tkr_from_ras_voxel: np.ndarray) -> dict[str, np.ndarray]:
        return {name: apply_affine(tkr_from_ras_voxel, v) for name, v in self.vertices_ras_voxel.items()}


def fs_style_thickness(white: torch.Tensor, pial: torch.Tensor, topo=None) -> torch.Tensor:
    """FreeSurfer-like thickness per white vertex: mean of the white->pial and pial->white closest distances.

    With a mesh topology the distances are exact point-to-surface distances
    (closest point on the triangles around the nearest vertex), which does not
    inflate thickness on coarse meshes the way closest-vertex distances do.
    """
    if topo is None:
        d_wp, idx_wp = nearest_neighbor(white, pial)
        d_pw, _ = nearest_neighbor(pial, white)
        return 0.5 * (d_wp + d_pw[idx_wp])
    from .losses import point_to_mesh_distance

    d_wp, _ = point_to_mesh_distance(white, pial, topo.faces, topo.vertex_faces)
    d_pw, _ = point_to_mesh_distance(pial, white, topo.faces, topo.vertex_faces)
    return 0.5 * (d_wp + d_pw)  # white and pial vertices correspond one-to-one on the template


def vertex_areas(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    fa = face_areas(vertices, faces) / 3.0
    out = torch.zeros(vertices.shape[0], device=vertices.device, dtype=vertices.dtype)
    for k in range(3):
        out.index_add_(0, faces[:, k], fa)
    return out


def mean_curvature_proxy(vertices: torch.Tensor, faces: torch.Tensor, topo) -> torch.Tensor:
    """Signed curvature estimate with FreeSurfer's sign convention (sulci positive)."""
    normals = vertex_normals(vertices, faces)
    lap = topo.laplacian(vertices)
    edge = vertices[topo.edges[:, 0]] - vertices[topo.edges[:, 1]]
    scale = (edge ** 2).sum(-1).mean().clamp_min(1e-6)
    return -2.0 * (lap * normals).sum(-1) / scale


class SurfacePredictor:
    """Predict FreeSurfer-style white/pial surfaces from prepared ScaleSurfer tensors."""

    # Where the cortex mask (thickness set to 0 outside it, ?h.cortex.label) comes from:
    # "parcellation": vertices whose label sampled from the segmentation is a cortical region (the medial wall stays 0);
    # "template": fsaverage's cortex label by vertex index, which is only right while the network keeps
    # fsaverage vertex correspondence (MeshNet does not: template-inherited labels reach Dice 0.52 vs 0.87 sampled).
    cortex_source = "parcellation"

    def cortex_mask(self, prediction: SurfacePrediction, hemi: str) -> torch.Tensor:
        """Boolean (N,) cortex mask for ``hemi`` on ``self.device``."""
        labels = prediction.parcellation.get(hemi) if self.cortex_source == "parcellation" else None
        if labels is None:
            return self.template[hemi].cortex.to(self.device)
        return torch.as_tensor(np.asarray(labels) > 0, device=self.device)

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device=None,
        template_path: str | Path = DEFAULT_TEMPLATE_PATH,
        local_files_only: bool = False,
        template_subdivisions: int = 0,
    ):
        """``template_subdivisions=1`` runs the same weights on a 163,842-vertex template (fsaverage7 topology)."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = resolve_surface_checkpoint_path(checkpoint_path, local_files_only=local_files_only)
        state, model_cfg, self.metadata = load_surface_checkpoint(self.checkpoint_path)
        self.model = SurfaceNet(model_cfg)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.template: SurfaceTemplate = load_template(template_path, device=self.device)
        # The checkpoint's own training resolution is the default; callers may raise it further.
        template_subdivisions = max(int(template_subdivisions), int(getattr(model_cfg, "template_subdivisions", 0)))
        if template_subdivisions > 0:
            self.template = self.template.subdivided(template_subdivisions)
        self.template_subdivisions = template_subdivisions
        self.topologies = {hemi: self.template[hemi].topology for hemi in HEMIS}

    @classmethod
    def from_pretrained(cls, checkpoint_path: str | Path | None = None, **kwargs) -> "SurfacePredictor":
        return cls(checkpoint_path, **kwargs)

    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def predict_tensors(self, t1: torch.Tensor, seg: torch.Tensor, *, subject: str = "subject") -> SurfacePrediction:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        crop_shape = self.model.cfg.crop_shape
        sample = inference_sample(t1, seg, subject, self.device, crop_shape, extent_template=self.template)
        seg_fs = sample.seg
        prepared: PreparedSubject = prepare_subject(sample, self.template, crop_shape=crop_shape, device=self.device, augment=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        timings["prepare_s"] = time.perf_counter() - t0
        t1_ = time.perf_counter()
        outputs = self.model(prepared.volume, prepared.crop_origin, prepared.init_vertices, self.topologies, return_trajectory=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        timings["network_s"] = time.perf_counter() - t1_
        vertices = {name: outputs[name][-1].detach().float().cpu().numpy() for name in SURFACE_ORDER}
        faces = {hemi: self.template[hemi].faces.cpu().numpy().astype(np.int32) for hemi in HEMIS}
        t2 = time.perf_counter()
        parcellation = {
            hemi: sample_parcellation(torch.as_tensor(vertices[f"{hemi}.white"]), torch.as_tensor(faces[hemi]), seg_fs, hemi, topology=self.topologies[hemi]).cpu().numpy()
            for hemi in HEMIS
        }
        timings["parcellation_s"] = time.perf_counter() - t2
        timings["total_s"] = time.perf_counter() - t0
        return SurfacePrediction(subject=subject, vertices_ras_voxel=vertices, faces=faces, init_affines=prepared.init_affines, timings=timings, parcellation=parcellation)

    # ------------------------------------------------------------------ #
    def derived_measures(self, prediction: SurfacePrediction, tkr_from_ras_voxel: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        """Thickness, white area and curvature per hemisphere (vertex-wise, in mm)."""
        out: dict[str, dict[str, np.ndarray]] = {}
        verts_tkr = prediction.vertices_tkr(tkr_from_ras_voxel)
        with torch.no_grad():
            for hemi in HEMIS:
                white = torch.as_tensor(verts_tkr[f"{hemi}.white"], device=self.device)
                pial = torch.as_tensor(verts_tkr[f"{hemi}.pial"], device=self.device)
                topo = self.topologies[hemi]
                # same as fs_style_thickness(white, pial, topo), with a KD-tree nearest-vertex search
                thickness = fs_style_thickness_fast(verts_tkr[f"{hemi}.white"], verts_tkr[f"{hemi}.pial"], topo, device=self.device)
                cortex = self.cortex_mask(prediction, hemi)
                thickness = torch.where(cortex, thickness, torch.zeros_like(thickness))
                out[hemi] = {
                    "thickness": thickness.cpu().numpy(),
                    "thickness_corresponding": torch.where(cortex, (pial - white).norm(dim=-1), torch.zeros_like(thickness)).cpu().numpy(),
                    "area": vertex_areas(white, topo.faces).cpu().numpy(),
                    "area_pial": vertex_areas(pial, topo.faces).cpu().numpy(),
                    "curv": mean_curvature_proxy(white, topo.faces, topo).cpu().numpy(),
                }
        return out

    def write_subject_outputs(
        self,
        prediction: SurfacePrediction,
        subject_dir: str | Path,
        *,
        orig_image: nib.spatialimages.SpatialImage | str | Path | None = None,
        write_measures: bool = True,
        provenance: dict | None = None,
    ) -> dict[str, Path]:
        subject_dir = Path(subject_dir)
        if orig_image is None:
            orig_path = subject_dir / "mri" / "orig.mgz"
            orig_image = orig_path if orig_path.exists() else None
        if isinstance(orig_image, (str, Path)):
            orig_image = nib.load(str(orig_image))
        tkr = tkr_from_ras_voxel_affine(orig_image) if orig_image is not None else conformed_tkr_from_ras_voxel()
        volume_info = volume_info_from_image(orig_image) if orig_image is not None else None
        written: dict[str, Path] = {}
        verts_tkr = prediction.vertices_tkr(tkr)
        for name in SURFACE_ORDER:
            hemi = name[:2]
            written[name] = write_fs_surface(subject_dir / "surf" / name, verts_tkr[name], prediction.faces[hemi], volume_info=volume_info)
        if write_measures:
            measures = self.derived_measures(prediction, tkr)
            for hemi in HEMIS:
                n_faces = int(prediction.faces[hemi].shape[0])
                for key, fname in (("thickness", "thickness"), ("area", "area"), ("area_pial", "area.pial"), ("curv", "curv")):
                    written[f"{hemi}.{fname}"] = write_fs_overlay(subject_dir / "surf" / f"{hemi}.{fname}", measures[hemi][key], n_faces)
                H = self.template[hemi]
                # Default parcellation: sampled from ScaleSurfer's aparc+aseg along the white normals
                # (FreeSurfer's mris_sample_parc convention); the fsaverage-transferred labels are kept too.
                labels = prediction.parcellation.get(hemi)
                if labels is None:
                    labels = H.aparc.cpu().numpy()
                written[f"{hemi}.aparc.annot"] = write_fs_annot(
                    subject_dir / "label" / f"{hemi}.aparc.annot", labels, self.template.aparc_ctab, self.template.aparc_names
                )
                written[f"{hemi}.aparc.template.annot"] = write_fs_annot(
                    subject_dir / "label" / f"{hemi}.aparc.template.annot", H.aparc.cpu().numpy(), self.template.aparc_ctab, self.template.aparc_names
                )
                cortex_ids = np.nonzero(self.cortex_mask(prediction, hemi).cpu().numpy())[0]
                written[f"{hemi}.cortex.label"] = write_fs_label_fast(
                    subject_dir / "label" / f"{hemi}.cortex.label", cortex_ids, verts_tkr[f"{hemi}.white"], subject=prediction.subject
                )
        scripts_dir = subject_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": "surfaces",
            "generator": "scalesurfer.surface.SurfacePredictor",
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "subject": prediction.subject,
            "checkpoint_path": str(self.checkpoint_path),
            "template": self.template.source,
            "n_vertices": {name: int(v.shape[0]) for name, v in prediction.vertices_ras_voxel.items()},
            "timings": prediction.timings,
            "outputs": sorted(str(p.relative_to(subject_dir)) for p in written.values()),
            **(provenance or {}),
        }
        (scripts_dir / SURFACE_PROVENANCE_FILENAME).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        written["provenance"] = scripts_dir / SURFACE_PROVENANCE_FILENAME
        return written

    def predict_subject(self, subjects_dir: str | Path, subject: str, *, write: bool = True, seg_filename: str = "aparc+aseg.pt") -> SurfacePrediction:
        """Run on a ScaleSurfer subject directory (``mri/orig.pt`` + ``mri/aparc+aseg.pt``)."""
        mri_dir = Path(subjects_dir) / str(subject) / "mri"
        t1 = torch.load(mri_dir / "orig.pt", map_location="cpu", weights_only=True)
        seg = torch.load(mri_dir / seg_filename, map_location="cpu", weights_only=True)
        prediction = self.predict_tensors(t1, seg, subject=str(subject))
        if write:
            self.write_subject_outputs(prediction, Path(subjects_dir) / str(subject))
        return prediction


__all__ = [
    "DEFAULT_SURFACE_HF_REPO",
    "SURFACE_MODEL_FILENAME",
    "SURFACE_PROVENANCE_FILENAME",
    "SurfacePrediction",
    "SurfacePredictor",
    "export_surface_checkpoint",
    "fs_style_thickness",
    "load_surface_checkpoint",
    "mean_curvature_proxy",
    "resolve_surface_checkpoint_path",
    "segmentation_to_fs_labels",
    "segmentation_to_fs_labels_on",
    "vertex_areas",
]
