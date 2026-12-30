"""Cortical surface reconstruction and FreeSurfer-format export.

Entry point: :func:`load_surface_predictor` (or ``ScaleSurfer.predict_surfaces``). With no checkpoint it
loads the released MeshNet model (``meshnet.safetensors`` from the ``scalesurfer-surface`` Hugging Face repo).
``SurfaceNet`` / ``SurfacePredictor`` are the earlier dense-deformation model, kept for old checkpoints only.
"""

from .inference import (
    SURFACE_MODEL_FILENAME,
    SURFACE_PROVENANCE_FILENAME,
    SurfacePrediction,
    SurfacePredictor,
    export_surface_checkpoint,
    resolve_surface_checkpoint_path,
)
from .mesh_inference import (
    MESHNET_MODEL_FILENAME,
    MeshPredictor,
    export_meshnet_checkpoint,
    load_surface_predictor,
    resolve_meshnet_checkpoint_path,
)
from .meshnet import MeshNet, MeshNetConfig
from .model import SurfaceNet, SurfaceNetConfig
from .template import DEFAULT_TEMPLATE_PATH, build_fsaverage_template, load_template

__all__ = [
    "DEFAULT_TEMPLATE_PATH",
    "MESHNET_MODEL_FILENAME",
    "MeshNet",
    "MeshNetConfig",
    "MeshPredictor",
    "SURFACE_MODEL_FILENAME",
    "SURFACE_PROVENANCE_FILENAME",
    "SurfaceNet",
    "SurfaceNetConfig",
    "SurfacePrediction",
    "SurfacePredictor",
    "build_fsaverage_template",
    "export_meshnet_checkpoint",
    "export_surface_checkpoint",
    "load_surface_predictor",
    "load_template",
    "resolve_meshnet_checkpoint_path",
    "resolve_surface_checkpoint_path",
]
