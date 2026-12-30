"""Inference for the coarse-to-fine mesh network (``meshnet.py``).

``MeshPredictor`` has the same interface as :class:`~scalesurfer.surface.inference.SurfacePredictor`
(``predict_tensors``, ``predict_subject``, ``derived_measures``, ``write_subject_outputs``), so the
evaluation script, the timing script and ``ScaleSurfer.predict_surfaces`` can use either model.
Placement is the same as in training: the segmentation-extent affine of the SurfaceNet template places the
smoothed fsaverage ico template; the network then deforms it to ico-``out_order`` (163,842 vertices at 7).
The default parcellation and the cortex mask (thickness, ``?h.cortex.label``) are sampled from the
segmentation like SurfaceNet's; fsaverage's labels by vertex index are not used (MeshNet keeps little
fsaverage vertex correspondence).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import N_INPUT_CHANNELS, prepare_subject
from .geometry import HEMIS
from .icosphere import IcoHierarchy, IcoTemplate, n_vertices
from .inference import SurfacePrediction, SurfacePredictor, inference_sample
from .meshnet import MeshNet, MeshNetConfig
from .parcellation import sample_parcellation
from .placement import centroid_affine
from .template import DEFAULT_TEMPLATE_PATH, load_template


MESHNET_MODEL_FILENAME = "meshnet.safetensors"
DEFAULT_MESHNET_HF_REPO = "scalesurfer-surface"


def _safetensors_config(path: Path) -> dict:
    """``config.json`` next to a ``.safetensors`` release file (empty when missing)."""
    cfg = path.with_name("config.json")
    return json.loads(cfg.read_text()) if cfg.exists() else {}


def is_meshnet_checkpoint(path: str | Path) -> bool:
    """MeshTrainer checkpoints (and MeshNet release configs) store ``model_config`` with MeshNet-only fields."""
    path = Path(path)
    if path.suffix == ".safetensors":
        cfg = _safetensors_config(path).get("model_config")
    else:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ck.get("model_config") if isinstance(ck, dict) else None
    return isinstance(cfg, dict) and "graph_channels" in cfg


def load_meshnet_checkpoint(path: str | Path) -> tuple[dict, dict, dict]:
    """``(state_dict, model_config dict, metadata)`` from a training ``.pt`` or a release ``.safetensors`` + ``config.json``."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        payload = _safetensors_config(path)
        if "model_config" not in payload:
            raise ValueError(f"{path}: config.json with a MeshNet model_config must sit next to the weights")
        return load_file(str(path), device="cpu"), payload["model_config"], {k: v for k, v in payload.items() if k != "model_config"}
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    meta = {"step": ck.get("step"), "best": ck.get("best"), "train_config": ck.get("train_config")}
    return ck["model_state"], ck["model_config"], meta


def export_meshnet_checkpoint(source: str | Path, output_dir: str | Path, **extra) -> Path:
    """Write a release bundle (``meshnet.safetensors`` + ``config.json``) from a MeshTrainer checkpoint.

    Only the network weights and their config are kept (no optimizer, random state or training history).
    ``extra`` key/values are added to ``config.json``.
    """
    from safetensors.torch import save_file

    state, cfg, meta = load_meshnet_checkpoint(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / MESHNET_MODEL_FILENAME
    save_file({k: v.detach().contiguous() for k, v in state.items()}, str(out), metadata={"format": "pt"})
    model_config = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    model_config["gradient_checkpointing"] = False
    payload = {"model_type": "scalesurfer-meshnet", "model_config": model_config, "template": "fsaverage_ico.npz",
               "step": meta.get("step"), "exported_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), **extra}
    (output_dir / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    return out


def resolve_meshnet_checkpoint_path(*, local_files_only: bool = False) -> Path:
    """The released MeshNet: ``SCALESURFER_SURFACE_MODEL_DIR/meshnet.safetensors`` or the Hugging Face release."""
    model_root = os.environ.get("SCALESURFER_SURFACE_MODEL_DIR")
    if model_root:
        candidate = Path(model_root).expanduser() / MESHNET_MODEL_FILENAME
        if candidate.exists():
            return candidate
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install huggingface-hub or set SCALESURFER_SURFACE_MODEL_DIR") from exc
    namespace = os.environ.get("SCALESURFER_HF_NAMESPACE", "rphammonds").strip().strip("/")
    repo_id = f"{namespace}/{DEFAULT_MESHNET_HF_REPO}" if namespace else DEFAULT_MESHNET_HF_REPO
    hf_hub_download(repo_id=repo_id, filename="config.json", repo_type="model", local_files_only=local_files_only)
    return Path(hf_hub_download(repo_id=repo_id, filename=MESHNET_MODEL_FILENAME, repo_type="model", local_files_only=local_files_only))


class _IcoWriterTemplate:
    """The bits of SurfaceTemplate that ``write_subject_outputs`` / ``derived_measures`` read."""

    def __init__(self, ico_template: IcoTemplate, ico: IcoHierarchy, order: int, aparc_ctab, source: str):
        n = n_vertices(order)
        self.aparc_names = ico_template.aparc_names
        self.aparc_ctab = aparc_ctab
        self.source = source
        self._hemis = {
            h: SimpleNamespace(cortex=ico_template.cortex[h][:n], aparc=ico_template.aparc[h][:n], faces=ico.faces(order), topology=ico.topologies[order])
            for h in HEMIS
        }

    def __getitem__(self, hemi: str):
        return self._hemis[hemi]


class MeshPredictor(SurfacePredictor):
    def __init__(self, checkpoint_path: str | Path, *, device=None, out_order: int | None = None, amp: bool = True, **_):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = Path(checkpoint_path)
        state, model_config, self.metadata = load_meshnet_checkpoint(checkpoint_path)
        cfg = MeshNetConfig.from_dict(model_config)
        cfg.gradient_checkpointing = False
        self.model = MeshNet(cfg)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.out_order = int(out_order or cfg.out_order)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.ico = IcoHierarchy.from_npz(max_order=cfg.max_order, device=self.device)
        self.ico_template = IcoTemplate(device=self.device)
        self.placement_template = load_template(DEFAULT_TEMPLATE_PATH)
        self.template = _IcoWriterTemplate(self.ico_template, self.ico, self.out_order, self.placement_template.aparc_ctab,
                                           source=f"fsaverage ico-{self.out_order} (MeshNet)")
        self.topologies = {h: self.ico.topologies[self.out_order] for h in HEMIS}
        self._faces_np = self.ico.faces(self.out_order).cpu().numpy().astype(np.int32)
        self.template_subdivisions = 0

    @torch.inference_mode()
    def predict_tensors(self, t1: torch.Tensor, seg: torch.Tensor, *, subject: str = "subject", soft: dict | None = None) -> SurfacePrediction:
        """``soft``: the volume model's soft segmentation channels (soft_seg.pt payload); required by a ``soft_seg`` model."""
        timings: dict[str, float] = {}
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
        t0 = time.perf_counter()
        mc = self.model.cfg
        centroids = mc.placement == "centroids"
        # the extent affines are only needed without centroid placement
        sample = inference_sample(t1, seg, subject, self.device, mc.crop_shape, extent_template=None if centroids else self.placement_template)
        seg_fs = sample.seg
        if mc.soft_seg:
            if soft is None:
                raise ValueError(f"{subject}: this model reads soft segmentation channels (soft_seg); pass soft=")
            sample.soft = soft
        if centroids:
            A0 = centroid_affine(seg_fs)
            sample.init_affines = {h: A0 for h in HEMIS}
        prep = prepare_subject(sample, self.placement_template, crop_shape=mc.crop_shape, device=self.device, augment=False,
                               tissue_norm=mc.in_channels > N_INPUT_CHANNELS)
        origin = prep.crop_origin.to(self.device)
        affines = prep.init_affines
        start = self.ico_template.start_vertices(mc.start_order, affines).to(self.device) - origin
        volume = prep.volume if mc.in_channels == prep.volume.shape[1] else prep.volume[:, : mc.in_channels]
        sync()
        timings["prepare_s"] = time.perf_counter() - t0
        t1_ = time.perf_counter()
        out = self.model(volume, start, self.ico, self.out_order, amp=self.amp)
        sync()
        timings["network_s"] = time.perf_counter() - t1_
        vertices = {}
        for h, hemi in enumerate(HEMIS):
            for kind in ("white", "pial"):
                vertices[f"{hemi}.{kind}"] = (out[kind][h].float() + origin).cpu().numpy()
        faces = {hemi: self._faces_np for hemi in HEMIS}
        t2 = time.perf_counter()
        faces_cpu = torch.as_tensor(self._faces_np)
        # normals from the CPU vertices (as before), sampling and filling on the device of seg_fs
        parcellation = {
            hemi: sample_parcellation(torch.as_tensor(vertices[f"{hemi}.white"]), faces_cpu, seg_fs, hemi, topology=self.topologies[hemi]).cpu().numpy()
            for hemi in HEMIS
        }
        timings["parcellation_s"] = time.perf_counter() - t2
        timings["total_s"] = time.perf_counter() - t0
        return SurfacePrediction(subject=subject, vertices_ras_voxel=vertices, faces=faces, init_affines=affines, timings=timings, parcellation=parcellation)


def load_surface_predictor(checkpoint_path: str | Path | None, *, device=None, **kwargs) -> SurfacePredictor:
    """SurfaceNet or MeshNet predictor, chosen from the checkpoint contents.

    With no checkpoint the released model is used: MeshNet ``meshnet.safetensors`` from the
    ``scalesurfer-surface`` Hugging Face repo (or ``SCALESURFER_SURFACE_MODEL_DIR``).
    The released weights are for non-commercial academic research only (several training datasets
    restrict commercial use); the code is Apache-2.0.
    """
    if checkpoint_path is None:
        checkpoint_path = resolve_meshnet_checkpoint_path()
    if is_meshnet_checkpoint(checkpoint_path):
        return MeshPredictor(checkpoint_path, device=device, **kwargs)
    return SurfacePredictor(checkpoint_path, device=device, **kwargs)


__all__ = ["MESHNET_MODEL_FILENAME", "MeshPredictor", "export_meshnet_checkpoint", "is_meshnet_checkpoint", "load_meshnet_checkpoint",
           "load_surface_predictor", "resolve_meshnet_checkpoint_path"]
