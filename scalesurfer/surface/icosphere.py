"""Nested icosahedral mesh hierarchy of fsaverage (ico0 = 12 ... ico7 = 163,842 vertices).

fsaverage's sphere is an exactly nested, midpoint-subdivided icosahedron: the first
``10 * 4**k + 2`` vertices form ico-k, and every vertex added at ico-(k+1) is the midpoint of
one ico-k edge (checked against FreeSurfer 8.2: the rebuilt ico-7 faces equal fsaverage's).
Both hemispheres share this topology. So a coarse-to-fine mesh network can grow a surface
from ico-k to ico-7 by midpoint subdivision and still end in exact fsaverage vertex
correspondence (Desikan-Killiany labels, cortex mask and white<->pial pairing for free).

``IcoHierarchy`` holds, per level, the faces, the graph connectivity (``MeshTopology``) and
the two parent vertices of every vertex added by the next subdivision, and implements

* ``subdivide(x, k)``: level k -> k+1, new vertices = mean of their two parents
  (positions and any per-vertex data);
* ``pool(x, k)``: level k+1 -> k, each kept vertex takes the max over itself and the new
  vertices on its incident edges (graph U-Net downsampling);
* ``unpool(x, k)``: level k -> k+1, new vertices take the max of their two parents.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from .geometry import HEMIS, MeshTopology, apply_affine, laplacian_smooth_numpy

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
ICO_TEMPLATE_PATH = TEMPLATE_DIR / "fsaverage_ico.npz"
MAX_ICO = 7


def n_vertices(order: int) -> int:
    return 10 * 4 ** int(order) + 2


def _unique_edges(faces: np.ndarray) -> np.ndarray:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def build_ico_faces(sphere: np.ndarray, max_order: int = MAX_ICO) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Faces of ico-0..max_order and the parent edge of each vertex added at every level.

    ``sphere`` holds at least ``n_vertices(max_order)`` points of a nested icosphere
    (fsaverage ``?h.sphere``). Returns ``faces[k]`` (F_k, 3) and ``parents[k]``
    (V_{k+1} - V_k, 2) for k < max_order, where ``parents[k][i]`` are the two ico-k vertices
    whose midpoint is vertex ``V_k + i``.
    """
    from scipy.spatial import ConvexHull, cKDTree

    u = np.asarray(sphere, dtype=np.float64)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    faces = ConvexHull(u[:12]).simplices.astype(np.int64)
    centre = u[:12][faces].mean(axis=1)
    normal = np.cross(u[faces[:, 1]] - u[faces[:, 0]], u[faces[:, 2]] - u[faces[:, 0]])
    flip = (normal * centre).sum(axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    all_faces, all_parents = [faces], []
    for k in range(max_order):
        lo, hi = n_vertices(k), n_vertices(k + 1)
        edges = _unique_edges(faces)
        mid = u[edges[:, 0]] + u[edges[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        dist, idx = cKDTree(u[lo:hi]).query(mid)
        if dist.max() > 1e-3 or len(np.unique(idx)) != hi - lo:
            raise ValueError(f"sphere is not a nested icosphere at order {k + 1}")
        parents = np.empty((hi - lo, 2), dtype=np.int64)
        parents[idx] = edges
        edge_vertex = {(int(a), int(b)): int(i) + lo for (a, b), i in zip(edges, idx)}

        def mid_of(a, b):
            return edge_vertex[(a, b) if a < b else (b, a)]

        new = np.empty((4 * len(faces), 3), dtype=np.int64)
        for j, (a, b, c) in enumerate(faces.tolist()):
            ab, bc, ca = mid_of(a, b), mid_of(b, c), mid_of(c, a)
            new[4 * j: 4 * j + 4] = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        faces = new
        all_faces.append(faces)
        all_parents.append(parents)
    return all_faces, all_parents


def build_fsaverage_ico_template(
    freesurfer_home: str | Path | None = None,
    *,
    smooth_iterations: int = 200,
    output_path: str | Path = ICO_TEMPLATE_PATH,
) -> Path:
    """Write the ico hierarchy plus fsaverage white/pial/smoothed-white, DK labels and cortex mask.

    Arrays are stored at full resolution (163,842 vertices); level k uses the first
    ``n_vertices(k)`` rows. ``?h_white_smooth`` is fsaverage's white surface after
    ``smooth_iterations`` uniform Laplacian steps with the per-axis extent restored (a fold-free
    start shape); coarse levels of it are its ico-k samples.
    """
    import nibabel as nib

    fs_home = Path(freesurfer_home or os.environ.get("FREESURFER_HOME", "/usr/local/freesurfer"))
    surf = fs_home / "subjects" / "fsaverage" / "surf"
    label = fs_home / "subjects" / "fsaverage" / "label"
    sphere, sphere_faces = nib.freesurfer.read_geometry(str(surf / "lh.sphere"))
    faces, parents = build_ico_faces(sphere)
    if {tuple(f) for f in np.sort(faces[-1], 1)} != {tuple(f) for f in np.sort(np.asarray(sphere_faces, np.int64), 1)}:
        raise ValueError("rebuilt ico-7 faces differ from fsaverage")
    payload: dict[str, np.ndarray] = {f"faces_{k}": f.astype(np.int32) for k, f in enumerate(faces)}
    payload.update({f"parents_{k}": p.astype(np.int32) for k, p in enumerate(parents)})
    payload["sphere"] = np.asarray(sphere, np.float32)
    for hemi in HEMIS:
        white = np.asarray(nib.freesurfer.read_geometry(str(surf / f"{hemi}.white"))[0], np.float64)
        pial = np.asarray(nib.freesurfer.read_geometry(str(surf / f"{hemi}.pial"))[0], np.float64)
        # fsaverage's own faces are used for smoothing (same face set as faces[-1]).
        smooth = laplacian_smooth_numpy(white, np.asarray(sphere_faces, np.int64), smooth_iterations).astype(np.float64)
        scale = (white.max(0) - white.min(0)) / np.maximum(smooth.max(0) - smooth.min(0), 1e-6)
        smooth = (smooth - smooth.mean(0)) * scale + white.mean(0)
        labels, ctab, names = nib.freesurfer.read_annot(str(label / f"{hemi}.aparc.annot"))
        labels = np.asarray(labels, np.int32)
        labels[labels < 0] = 0
        cortex = np.zeros(len(white), bool)
        cortex[np.asarray(nib.freesurfer.read_label(str(label / f"{hemi}.cortex.label")), np.int64)] = True
        payload[f"{hemi}_white"] = white.astype(np.float32)
        payload[f"{hemi}_pial"] = pial.astype(np.float32)
        payload[f"{hemi}_white_smooth"] = smooth.astype(np.float32)
        payload[f"{hemi}_aparc"] = labels
        payload[f"{hemi}_cortex"] = cortex
        payload["aparc_names"] = np.asarray([n.decode() if isinstance(n, bytes) else str(n) for n in names])
        payload["aparc_ctab"] = np.asarray(ctab, np.int32)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return output_path


class IcoHierarchy:
    """Per-level connectivity of the nested icosphere and the maps between levels."""

    def __init__(self, faces: list[np.ndarray], parents: list[np.ndarray], device=None):
        self.max_order = len(faces) - 1
        self.topologies = [MeshTopology(np.asarray(f, np.int64), n_vertices(k)) for k, f in enumerate(faces)]
        self.parents = [torch.as_tensor(np.asarray(p, np.int64)) for p in parents]
        # pool: kept vertex <- max over itself and the midpoints of its incident edges
        self.pool_src, self.pool_dst = [], []
        for k, p in enumerate(parents):
            new = np.arange(n_vertices(k), n_vertices(k + 1), dtype=np.int64)
            self.pool_src.append(torch.as_tensor(np.concatenate([new, new])))
            self.pool_dst.append(torch.as_tensor(np.concatenate([p[:, 0], p[:, 1]]).astype(np.int64)))
        if device is not None:
            self.to(device)

    @classmethod
    def from_npz(cls, path: str | Path = ICO_TEMPLATE_PATH, max_order: int = MAX_ICO, device=None) -> "IcoHierarchy":
        data = np.load(path)
        faces = [data[f"faces_{k}"] for k in range(max_order + 1)]
        parents = [data[f"parents_{k}"] for k in range(max_order)]
        return cls(faces, parents, device)

    def to(self, device) -> "IcoHierarchy":
        self.topologies = [t.to(device) for t in self.topologies]
        self.parents = [p.to(device) for p in self.parents]
        self.pool_src = [s.to(device) for s in self.pool_src]
        self.pool_dst = [d.to(device) for d in self.pool_dst]
        return self

    def faces(self, order: int) -> torch.Tensor:
        return self.topologies[order].faces

    def subdivide(self, x: torch.Tensor, order: int) -> torch.Tensor:
        """(..., V_k, C) at ico-k -> (..., V_{k+1}, C); new rows = mean of the two parents."""
        p = self.parents[order]
        mid = 0.5 * (x[..., p[:, 0], :] + x[..., p[:, 1], :])
        return torch.cat([x, mid], dim=-2)

    def unpool(self, x: torch.Tensor, order: int) -> torch.Tensor:
        """(V_k, C) -> (V_{k+1}, C); new rows = elementwise max of the two parents."""
        p = self.parents[order]
        return torch.cat([x, torch.maximum(x[p[:, 0]], x[p[:, 1]])], dim=0)

    def pool(self, x: torch.Tensor, order: int) -> torch.Tensor:
        """(V_{k+1}, C) -> (V_k, C); kept rows = max over self and the new vertices on incident edges."""
        kept = x[: n_vertices(order)].clone()
        idx = self.pool_dst[order][:, None].expand(-1, x.shape[1])
        return kept.scatter_reduce(0, idx, x[self.pool_src[order]], reduce="amax", include_self=True)


class IcoTemplate:
    """fsaverage icosphere template: smoothed white per hemisphere (tkr mm), DK labels, cortex mask."""

    def __init__(self, path=ICO_TEMPLATE_PATH, device="cpu"):
        d = np.load(path)
        self.white = {h: torch.as_tensor(d[f"{h}_white_smooth"], dtype=torch.float32) for h in HEMIS}
        self.cortex = {h: torch.as_tensor(d[f"{h}_cortex"]).to(device) for h in HEMIS}
        self.aparc = {h: torch.as_tensor(d[f"{h}_aparc"]).long().to(device) for h in HEMIS}
        self.aparc_names = [str(n) for n in d["aparc_names"]]
        self.aparc_ctab = d["aparc_ctab"]

    def start_vertices(self, order: int, affines: dict[str, np.ndarray]) -> torch.Tensor:
        """(2, V_order, 3) template vertices mapped by per-hemisphere tkr -> frame affines."""
        return torch.stack([apply_affine(affines[h], self.white[h][: n_vertices(order)]) for h in HEMIS])



__all__ = ["ICO_TEMPLATE_PATH", "IcoHierarchy", "IcoTemplate", "MAX_ICO", "build_fsaverage_ico_template", "build_ico_faces", "n_vertices"]
