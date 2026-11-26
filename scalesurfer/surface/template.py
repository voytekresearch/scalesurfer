"""Smoothed fsaverage6 template meshes and segmentation-driven initial placement.

The surface model deforms a fixed template (one closed genus-0 mesh per
surface, shared connectivity between ``white`` and ``pial`` of a hemisphere)
into the subject's anatomy. Using fsaverage6 (40,962 vertices per
hemisphere) gives every predicted vertex a correspondence to fsaverage, so
the Desikan-Killiany parcellation and a cortex mask are inherited for free.

Before deformation the template is placed in the subject's RAS-voxel frame
with an anisotropic scale + translation derived from the aparc+aseg
segmentation of the hemisphere, so no image registration is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .geometry import HEMIS, MeshTopology, apply_affine, laplacian_smooth_numpy, midpoint_subdivide, vertex_normals


TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_PATH = TEMPLATE_DIR / "fsaverage6_smooth.npz"

# aparc+aseg labels used to place each hemisphere template.
LEFT_HEMI_LABELS = (2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 28, 30, 31, *range(1000, 1036))
RIGHT_HEMI_LABELS = (41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, *range(2000, 2036))
# Robust percentiles used to measure a point cloud's extent along each axis.
EXTENT_PERCENTILES = (1.0, 99.0)


def _hemi_labels(hemi: str):
    return LEFT_HEMI_LABELS if hemi == "lh" else RIGHT_HEMI_LABELS


def point_extent(points: np.ndarray | torch.Tensor, percentiles=EXTENT_PERCENTILES) -> tuple[np.ndarray, np.ndarray]:
    pts = points.detach().cpu().numpy() if torch.is_tensor(points) else np.asarray(points)
    lo = np.percentile(pts, percentiles[0], axis=0)
    hi = np.percentile(pts, percentiles[1], axis=0)
    return lo.astype(np.float64), hi.astype(np.float64)


def hemisphere_voxel_coords(seg: np.ndarray | torch.Tensor, hemi: str, max_points: int = 200_000, seed: int = 0) -> np.ndarray:
    """RAS-voxel coordinates of this hemisphere's cerebral labels (subsampled)."""
    seg_t = torch.as_tensor(seg)
    mask = torch.isin(seg_t, torch.as_tensor(_hemi_labels(hemi), dtype=seg_t.dtype))
    coords = torch.nonzero(mask, as_tuple=False)
    if coords.shape[0] == 0:
        raise ValueError(f"Segmentation contains no {hemi} cerebral voxels")
    if coords.shape[0] > max_points:
        g = torch.Generator().manual_seed(int(seed))
        idx = torch.randperm(coords.shape[0], generator=g)[:max_points]
        coords = coords[idx]
    return coords.cpu().numpy().astype(np.float64)


def extent_affine(src_lo, src_hi, dst_lo, dst_hi) -> np.ndarray:
    """Anisotropic scale + translation mapping one extent box onto another."""
    src_lo, src_hi, dst_lo, dst_hi = (np.asarray(v, dtype=np.float64) for v in (src_lo, src_hi, dst_lo, dst_hi))
    scale = (dst_hi - dst_lo) / np.maximum(src_hi - src_lo, 1e-6)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag(scale)
    affine[:3, 3] = dst_lo - scale * src_lo
    return affine


@dataclass
class HemisphereTemplate:
    hemi: str
    white: torch.Tensor        # (N, 3) template tkr coordinates (mm)
    pial: torch.Tensor         # (N, 3)
    faces: torch.Tensor        # (F, 3)
    aparc: torch.Tensor        # (N,) Desikan-Killiany label index into ``aparc_names``
    cortex: torch.Tensor       # (N,) bool, False on the medial wall
    reference_extent: tuple[np.ndarray, np.ndarray]  # robust extent of the *reference* (unsmoothed) pial
    topology: MeshTopology

    @property
    def n_vertices(self) -> int:
        return int(self.white.shape[0])

    def to(self, device) -> "HemisphereTemplate":
        self.white = self.white.to(device)
        self.pial = self.pial.to(device)
        self.faces = self.faces.to(device)
        self.aparc = self.aparc.to(device)
        self.cortex = self.cortex.to(device)
        self.topology.to(device)
        return self

    def subdivided(self, levels: int = 1) -> "HemisphereTemplate":
        """Template with ``levels`` midpoint subdivisions (fsaverage6 -> 163,842 vertices at one level)."""
        white, pial, faces = self.white.cpu().numpy(), self.pial.cpu().numpy(), self.faces.cpu().numpy()
        data = {"aparc": self.aparc.cpu().numpy(), "cortex": self.cortex.cpu().numpy()}
        for _ in range(int(levels)):
            white, faces_w, data = midpoint_subdivide(white, faces, data)
            pial, faces, _ = midpoint_subdivide(pial, faces)
            faces = faces_w
        device = self.white.device
        faces_t = torch.as_tensor(faces, dtype=torch.int64)
        return HemisphereTemplate(
            hemi=self.hemi,
            white=torch.as_tensor(white, dtype=torch.float32).to(device),
            pial=torch.as_tensor(pial, dtype=torch.float32).to(device),
            faces=faces_t.to(device),
            aparc=torch.as_tensor(data["aparc"], dtype=torch.int64).to(device),
            cortex=torch.as_tensor(data["cortex"], dtype=torch.bool).to(device),
            reference_extent=self.reference_extent,
            topology=MeshTopology(faces_t, white.shape[0]).to(device),
        )

    def initial_affine_from_segmentation(self, seg) -> np.ndarray:
        """Template tkr -> subject RAS-voxel affine from the hemisphere's aparc+aseg extent."""
        seg_lo, seg_hi = point_extent(hemisphere_voxel_coords(seg, self.hemi))
        ref_lo, ref_hi = self.reference_extent
        return extent_affine(ref_lo, ref_hi, seg_lo, seg_hi)

    def placed(self, affine: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Template white/pial vertices mapped into the subject frame."""
        return apply_affine(affine, self.white), apply_affine(affine, self.pial)


@dataclass
class SurfaceTemplate:
    hemis: dict[str, HemisphereTemplate]
    aparc_names: list[str]
    aparc_ctab: np.ndarray
    source: str

    def __getitem__(self, hemi: str) -> HemisphereTemplate:
        return self.hemis[hemi]

    def to(self, device) -> "SurfaceTemplate":
        for hemi in self.hemis.values():
            hemi.to(device)
        return self

    def subdivided(self, levels: int = 1) -> "SurfaceTemplate":
        return SurfaceTemplate(
            hemis={h: t.subdivided(levels) for h, t in self.hemis.items()},
            aparc_names=self.aparc_names,
            aparc_ctab=self.aparc_ctab,
            source=f"{self.source} subdivided x{int(levels)}",
        )


def build_fsaverage_template(
    freesurfer_home: str | Path | None = None,
    *,
    ico: int = 6,
    smooth_iterations: int = 200,
    min_pial_offset_mm: float = 1.5,
    max_pial_offset_mm: float = 3.0,
    offset_smooth_iterations: int = 200,
    output_path: str | Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Create the smoothed fsaverage template archive from a FreeSurfer install.

    The white surface is Laplacian-smoothed until the folds are gone and
    rescaled back to fsaverage's extent; the pial template is the white template offset along its
    normals by a heavily smoothed, clipped version of fsaverage's local
    white-pial distance, which keeps the two templates nested and free of
    self-intersections.
    """
    import os

    fs_home = Path(freesurfer_home or os.environ.get("FREESURFER_HOME", "/usr/local/freesurfer"))
    subject_dir = fs_home / "subjects" / f"fsaverage{ico}"
    if not subject_dir.exists():
        raise FileNotFoundError(f"Missing fsaverage{ico} under {fs_home}")

    payload: dict[str, np.ndarray] = {}
    aparc_names: list[str] | None = None
    aparc_ctab: np.ndarray | None = None
    for hemi in HEMIS:
        white, faces = nib.freesurfer.read_geometry(str(subject_dir / "surf" / f"{hemi}.white"))
        pial, faces_p = nib.freesurfer.read_geometry(str(subject_dir / "surf" / f"{hemi}.pial"))
        if not np.array_equal(faces, faces_p):
            raise ValueError("fsaverage white/pial connectivity mismatch")
        # nibabel returns big-endian arrays; torch needs native byte order.
        white = np.asarray(white, dtype=np.float64)
        pial = np.asarray(pial, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        labels, ctab, names = nib.freesurfer.read_annot(str(subject_dir / "label" / f"{hemi}.aparc.annot"))
        cortex_ids = nib.freesurfer.read_label(str(subject_dir / "label" / f"{hemi}.cortex.label"))
        cortex = np.zeros(len(white), dtype=bool)
        cortex[np.asarray(cortex_ids, dtype=np.int64)] = True
        labels = np.asarray(labels, dtype=np.int64)
        labels[labels < 0] = 0  # unlabeled vertices -> "unknown"

        # Plain Laplacian smoothing is monotone (no fold amplification, unlike
        # long Taubin runs); the shrinkage is undone by restoring the original
        # per-axis extent about the centroid.
        white_s = laplacian_smooth_numpy(white, faces, smooth_iterations)
        centroid = white.mean(axis=0)
        scale = (white.max(axis=0) - white.min(axis=0)) / np.maximum(white_s.max(axis=0) - white_s.min(axis=0), 1e-6)
        white_s = (white_s - white_s.mean(axis=0)) * scale + centroid
        # The pial template is an offset surface of the smoothed white: a
        # smoothly varying offset along the white normal (clipped to a sane
        # cortical-thickness range) cannot self-intersect, unlike an
        # independently smoothed pial mesh.
        wt = torch.as_tensor(white_s, dtype=torch.float64)
        ft = torch.as_tensor(faces, dtype=torch.int64)
        normals = vertex_normals(wt, ft)
        raw_offset = ((torch.as_tensor(pial, dtype=torch.float64) - torch.as_tensor(white, dtype=torch.float64)) * normals).sum(dim=1)
        topo = MeshTopology(faces, len(white))
        offset = raw_offset.clamp(min_pial_offset_mm, max_pial_offset_mm)[:, None]
        for _ in range(offset_smooth_iterations):
            offset = offset + 0.5 * topo.laplacian(offset)
        offset = offset.clamp(min_pial_offset_mm, max_pial_offset_mm)
        pial_s = (wt + offset * normals).numpy().astype(np.float32)

        ref_lo, ref_hi = point_extent(pial)
        payload[f"{hemi}_white"] = white_s.astype(np.float32)
        payload[f"{hemi}_pial"] = pial_s.astype(np.float32)
        payload[f"{hemi}_faces"] = np.asarray(faces, dtype=np.int32)
        payload[f"{hemi}_aparc"] = labels.astype(np.int32)
        payload[f"{hemi}_cortex"] = cortex
        payload[f"{hemi}_reference_extent"] = np.stack([ref_lo, ref_hi]).astype(np.float32)
        aparc_names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
        aparc_ctab = np.asarray(ctab, dtype=np.int32)

    payload["aparc_names"] = np.asarray(aparc_names)
    payload["aparc_ctab"] = aparc_ctab
    payload["source"] = np.asarray(f"fsaverage{ico} laplacian{smooth_iterations} pial_offset=[{min_pial_offset_mm},{max_pial_offset_mm}]mm smoothed {offset_smooth_iterations}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return output_path


def load_template(path: str | Path = DEFAULT_TEMPLATE_PATH, device=None) -> SurfaceTemplate:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Surface template not found: {path}. Run scalesurfer.surface.template.build_fsaverage_template()."
        )
    with np.load(path, allow_pickle=False) as data:
        hemis = {}
        for hemi in HEMIS:
            faces = torch.as_tensor(data[f"{hemi}_faces"], dtype=torch.int64)
            white = torch.as_tensor(data[f"{hemi}_white"], dtype=torch.float32)
            ext = data[f"{hemi}_reference_extent"].astype(np.float64)
            hemis[hemi] = HemisphereTemplate(
                hemi=hemi,
                white=white,
                pial=torch.as_tensor(data[f"{hemi}_pial"], dtype=torch.float32),
                faces=faces,
                aparc=torch.as_tensor(data[f"{hemi}_aparc"], dtype=torch.int64),
                cortex=torch.as_tensor(data[f"{hemi}_cortex"], dtype=torch.bool),
                reference_extent=(ext[0], ext[1]),
                topology=MeshTopology(faces, white.shape[0]),
            )
        template = SurfaceTemplate(
            hemis=hemis,
            aparc_names=[str(n) for n in data["aparc_names"].tolist()],
            aparc_ctab=np.asarray(data["aparc_ctab"], dtype=np.int32),
            source=str(data["source"]),
        )
    if device is not None:
        template.to(device)
    return template


__all__ = [
    "DEFAULT_TEMPLATE_PATH",
    "HemisphereTemplate",
    "LEFT_HEMI_LABELS",
    "RIGHT_HEMI_LABELS",
    "SurfaceTemplate",
    "build_fsaverage_template",
    "extent_affine",
    "hemisphere_voxel_coords",
    "load_template",
    "point_extent",
]
