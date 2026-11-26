"""Fast helpers for the FreeSurfer-format export (thickness and ``.label`` writing).

These give the same results as ``inference.fs_style_thickness`` (with a topology) and
``geometry.write_fs_label``; only the nearest-vertex search and the text formatting differ.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from .losses import closest_point_on_triangles, nearest_neighbor


def nearest_vertex_index(query, reference, device=None) -> torch.Tensor:
    """Exact nearest ``reference`` vertex for each ``query`` point, as a long tensor on ``device``.

    Uses a KD-tree on the CPU (scipy, already installed through nilearn) for both CPU and
    GPU runs; falls back to the grid search in ``losses.nearest_neighbor`` without scipy.
    """
    q = query.detach().cpu().numpy() if torch.is_tensor(query) else np.asarray(query)
    r = reference.detach().cpu().numpy() if torch.is_tensor(reference) else np.asarray(reference)
    if device is None:
        device = query.device if torch.is_tensor(query) else "cpu"
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover
        _, idx = nearest_neighbor(torch.as_tensor(q, device=device), torch.as_tensor(r, device=device))
        return idx
    _, idx = cKDTree(r, balanced_tree=False, compact_nodes=False).query(q, k=1, workers=-1)
    return torch.as_tensor(idx, dtype=torch.long).to(device)


@torch.no_grad()
def point_to_mesh_distance_at(
    points: torch.Tensor, mesh_vertices: torch.Tensor, mesh_faces: torch.Tensor, vertex_faces: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """``losses.point_to_mesh_distance`` (distance only) with the nearest vertex ``idx`` given.

    Same arithmetic in the same order, so the distances match it exactly for equal ``idx``.
    """
    cand = vertex_faces[idx]  # (N, K)
    n, k = cand.shape
    tri = mesh_faces[cand.reshape(-1)]
    p = points[:, None, :].expand(n, k, 3).reshape(-1, 3)
    a, b, c = mesh_vertices[tri[:, 0]], mesh_vertices[tri[:, 1]], mesh_vertices[tri[:, 2]]
    closest = closest_point_on_triangles(p, a, b, c)
    d = (p - closest).norm(dim=-1).reshape(n, k)
    j = d.argmin(dim=1)
    sel = torch.arange(n, device=points.device) * k + j
    a, b, c, cp = a[sel], b[sel], c[sel], closest[sel]
    v0, v1, v2 = b - a, c - a, cp - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    denom = d00 * d11 - d01 * d01
    denom = torch.where(denom.abs() > 1e-12, denom, torch.full_like(denom, 1e-12))
    wv = ((d11 * d20 - d01 * d21) / denom).clamp(0, 1)
    ww = ((d00 * d21 - d01 * d20) / denom).clamp(0, 1)
    wu = (1.0 - wv - ww).clamp(0, 1)
    face = cand.gather(1, j[:, None])[:, 0]
    tri_sel = mesh_faces[face]
    closest = wu[:, None] * mesh_vertices[tri_sel[:, 0]] + wv[:, None] * mesh_vertices[tri_sel[:, 1]] + ww[:, None] * mesh_vertices[tri_sel[:, 2]]
    return (points - closest).norm(dim=-1)


@torch.no_grad()
def fs_style_thickness_fast(white, pial, topo, device=None) -> torch.Tensor:
    """``inference.fs_style_thickness(white, pial, topo)`` with a KD-tree nearest-vertex search.

    ``white`` / ``pial`` are (N, 3) arrays or tensors in corresponding vertex order.
    """
    if device is None:
        device = white.device if torch.is_tensor(white) else "cpu"
    # the two searches run concurrently (the KD-tree releases the GIL)
    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(nearest_vertex_index, pial, white, device)
        idx_wp = nearest_vertex_index(white, pial, device)
        idx_pw = job.result()
    w = torch.as_tensor(white, device=device)
    p = torch.as_tensor(pial, device=device)
    faces = topo.faces.to(device)
    # vertex_faces is padded by repeating each vertex's last face; drop columns that are padding everywhere
    max_degree = int(torch.bincount(faces.reshape(-1)).max())
    vertex_faces = topo.vertex_faces.to(device)[:, :max_degree]
    d_wp = point_to_mesh_distance_at(w, p, faces, vertex_faces, idx_wp)
    d_pw = point_to_mesh_distance_at(p, w, faces, vertex_faces, idx_pw)
    return 0.5 * (d_wp + d_pw)


def write_fs_label_fast(path: str | Path, vertex_ids: np.ndarray, vertices_tkr: np.ndarray, *, subject: str = "subject") -> Path:
    """``geometry.write_fs_label`` with one formatting pass instead of a per-line loop (same bytes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_ids = np.asarray(vertex_ids, dtype=np.int64)
    coords = np.asarray(vertices_tkr, dtype=np.float64)[vertex_ids]
    n = len(vertex_ids)
    values = tuple(chain.from_iterable(zip(vertex_ids.tolist(), *coords.T.tolist())))
    body = ("%d  %.3f  %.3f  %.3f 0.0000000000\n" * n) % values
    with open(path, "w") as handle:
        handle.write(f"#!ascii label  , from subject {subject} vox2ras=TkReg\n")
        handle.write(f"{n}\n")
        handle.write(body)
    return path


__all__ = ["fs_style_thickness_fast", "nearest_vertex_index", "point_to_mesh_distance_at", "write_fs_label_fast"]
