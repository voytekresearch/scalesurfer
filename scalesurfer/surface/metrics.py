"""Evaluation metrics for predicted cortical surfaces against FreeSurfer references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from .geometry import euler_characteristic, face_areas, sample_points_on_mesh


def _sample(vertices: np.ndarray, faces: np.ndarray, n: int, seed: int) -> np.ndarray:
    g = torch.Generator().manual_seed(int(seed))
    pts = sample_points_on_mesh(torch.as_tensor(vertices, dtype=torch.float32), torch.as_tensor(faces, dtype=torch.int64), int(n), generator=g, return_normals=False)
    return pts.numpy()


def surface_distance_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    ref_vertices: np.ndarray,
    ref_faces: np.ndarray,
    *,
    n_samples: int = 200_000,
    seed: int = 0,
) -> dict[str, float]:
    """ASSD, Hausdorff percentiles and Chamfer distance between two meshes (mm).

    Distances are point-cloud based: every vertex plus ``n_samples`` uniformly
    sampled surface points on each side, matched to the other side's point set
    with a KD-tree, which is the convention used by Vox2Cortex/V2C-Flow.
    """
    pred_pts = np.concatenate([np.asarray(pred_vertices, np.float32), _sample(pred_vertices, pred_faces, n_samples, seed)])
    ref_pts = np.concatenate([np.asarray(ref_vertices, np.float32), _sample(ref_vertices, ref_faces, n_samples, seed + 1)])
    d_p2r = cKDTree(ref_pts).query(pred_pts, workers=-1)[0]
    d_r2p = cKDTree(pred_pts).query(ref_pts, workers=-1)[0]
    both = np.concatenate([d_p2r, d_r2p])
    return {
        "assd_mm": float(0.5 * (d_p2r.mean() + d_r2p.mean())),
        "pred_to_ref_mm": float(d_p2r.mean()),
        "ref_to_pred_mm": float(d_r2p.mean()),
        "hd90_mm": float(max(np.percentile(d_p2r, 90), np.percentile(d_r2p, 90))),
        "hd95_mm": float(max(np.percentile(d_p2r, 95), np.percentile(d_r2p, 95))),
        "hd_max_mm": float(both.max()),
        "chamfer_mm2": float(0.5 * ((d_p2r ** 2).mean() + (d_r2p ** 2).mean())),
    }


def self_intersecting_faces(vertices: np.ndarray, faces: np.ndarray) -> tuple[int, float]:
    """Number and percentage of self-intersecting faces (MeshLab)."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(vertices, np.float64), np.asarray(faces, np.int32)))
    ms.compute_selection_by_self_intersections_per_face()
    n = int(ms.current_mesh().selected_face_number())
    return n, 100.0 * n / max(1, len(faces))


def topology_metrics(vertices: np.ndarray, faces: np.ndarray, *, check_self_intersections: bool = True) -> dict[str, float]:
    out = {"euler": float(euler_characteristic(len(vertices), faces)), "n_vertices": float(len(vertices)), "n_faces": float(len(faces))}
    if check_self_intersections:
        n, pct = self_intersecting_faces(vertices, faces)
        out["self_intersecting_faces"] = float(n)
        out["self_intersecting_faces_pct"] = float(pct)
    return out


def mesh_quality_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict[str, float]:
    v = torch.as_tensor(vertices, dtype=torch.float32)
    f = torch.as_tensor(faces, dtype=torch.int64)
    areas = face_areas(v, f)
    e = torch.cat([v[f[:, 0]] - v[f[:, 1]], v[f[:, 1]] - v[f[:, 2]], v[f[:, 2]] - v[f[:, 0]]]).norm(dim=-1)
    return {
        "total_area_mm2": float(areas.sum()),
        "min_face_area_mm2": float(areas.min()),
        "degenerate_faces": float((areas < 1e-6).sum()),
        "edge_mean_mm": float(e.mean()),
        "edge_min_mm": float(e.min()),
        "edge_max_mm": float(e.max()),
    }


def transfer_labels(src_vertices: np.ndarray, src_labels: np.ndarray, dst_vertices: np.ndarray) -> np.ndarray:
    """Label of the nearest source vertex for every destination vertex."""
    idx = cKDTree(np.asarray(src_vertices, np.float32)).query(np.asarray(dst_vertices, np.float32), workers=-1)[1]
    return np.asarray(src_labels)[idx]


def parcellation_dice(ref_labels: np.ndarray, pred_labels_on_ref: np.ndarray, *, ignore=(0, -1)) -> tuple[float, dict[int, float]]:
    per_label: dict[int, float] = {}
    for label in np.unique(ref_labels):
        if label in ignore or label < 0:
            continue
        a = ref_labels == label
        b = pred_labels_on_ref == label
        denom = a.sum() + b.sum()
        per_label[int(label)] = float(2.0 * (a & b).sum() / denom) if denom else float("nan")
    values = [v for v in per_label.values() if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan"), per_label


def regional_table(
    white: np.ndarray,
    pial: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    names: list[str],
    thickness: np.ndarray,
    *,
    cortex_mask: np.ndarray | None = None,
    hemi: str = "lh",
) -> pd.DataFrame:
    """Per-region surface statistics in the spirit of ``?h.aparc.stats``.

    GrayVol follows FreeSurfer's approximation (mean of white and pial area
    per vertex times thickness); region membership is by white-surface vertex.
    """
    wv = torch.as_tensor(white, dtype=torch.float32)
    pv = torch.as_tensor(pial, dtype=torch.float32)
    f = torch.as_tensor(faces, dtype=torch.int64)

    def _vertex_area(v):
        fa = face_areas(v, f) / 3.0
        out = torch.zeros(v.shape[0])
        for k in range(3):
            out.index_add_(0, f[:, k], fa)
        return out.numpy()

    area_w, area_p = _vertex_area(wv), _vertex_area(pv)
    labels = np.asarray(labels)
    thickness = np.asarray(thickness)
    valid = np.ones(len(labels), dtype=bool) if cortex_mask is None else np.asarray(cortex_mask, bool)
    rows = []
    for label in np.unique(labels):
        if label < 0 or names[label] in {"unknown", "corpuscallosum"}:
            continue
        m = (labels == label) & valid
        if not m.any():
            continue
        rows.append(
            {
                "hemi": hemi,
                "region": names[label],
                "NumVert": int(m.sum()),
                "SurfArea": float(area_w[m].sum()),
                "PialArea": float(area_p[m].sum()),
                "GrayVol": float((0.5 * (area_w[m] + area_p[m]) * thickness[m]).sum()),
                "ThickAvg": float(thickness[m].mean()),
                "ThickStd": float(thickness[m].std()),
            }
        )
    return pd.DataFrame(rows)


def read_aparc_stats_table(path: str | Path) -> pd.DataFrame:
    """Parse the table part of a FreeSurfer ``?h.aparc.stats`` file."""
    columns: list[str] = []
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("# ColHeaders"):
            columns = line.split()[2:]
        elif line and not line.startswith("#"):
            rows.append(line.split())
    frame = pd.DataFrame(rows, columns=columns)
    for col in frame.columns:
        if col != "StructName":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.rename(columns={"StructName": "region"})


def fs_hemisphere_measures(path: str | Path) -> dict[str, float]:
    """``# Measure`` lines of an aparc.stats file (e.g. MeanThickness, WhiteSurfArea)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("# Measure"):
            parts = [p.strip() for p in line[len("# Measure"):].split(",")]
            if len(parts) >= 4:
                try:
                    out[parts[1]] = float(parts[3])  # e.g. "Cortex, MeanThickness, Mean Thickness, 2.5, mm"
                except ValueError:
                    pass
    return out


__all__ = [
    "fs_hemisphere_measures",
    "mesh_quality_metrics",
    "parcellation_dice",
    "read_aparc_stats_table",
    "regional_table",
    "self_intersecting_faces",
    "surface_distance_metrics",
    "topology_metrics",
    "transfer_labels",
]
