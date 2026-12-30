"""Coordinate frames, FreeSurfer surface I/O, and differentiable mesh utilities.

Coordinate conventions used throughout :mod:`scalesurfer.surface`
----------------------------------------------------------------
``tensor`` / ``RAS voxel`` frame
    Integer-indexed voxel coordinates of the conformed 256^3 RAS-oriented
    tensors that ScaleSurfer writes to ``mri/orig.pt``. Index ``(i, j, k)``
    increases towards Right, Anterior, Superior.
``tkr`` frame
    FreeSurfer "surface RAS" millimetre coordinates stored in ``surf/?h.white``
    and friends. For a conformed 256^3 1 mm volume the two frames differ only
    by a translation of ``(-127, -128, -127)`` mm, which is derived from the
    MGH header rather than hard-coded whenever a header is available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import nibabel as nib
import numpy as np
import torch
from nibabel.orientations import inv_ornt_aff, io_orientation


CONFORMED_SHAPE = (256, 256, 256)
# tkr = ras_voxel + CONFORMED_TKR_OFFSET for a conformed LIA 256^3 1 mm volume.
CONFORMED_TKR_OFFSET = np.array([-127.0, -128.0, -127.0], dtype=np.float64)
SURFACE_NAMES = ("lh.white", "lh.pial", "rh.white", "rh.pial")
HEMIS = ("lh", "rh")


# --------------------------------------------------------------------------- #
# Affine frames
# --------------------------------------------------------------------------- #
def conformed_tkr_from_ras_voxel() -> np.ndarray:
    """Return the fixed RAS-voxel -> tkr affine of a conformed 256^3 volume."""
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 3] = CONFORMED_TKR_OFFSET
    return affine


def vox2tkr_affine(image: nib.spatialimages.SpatialImage | str | Path) -> np.ndarray:
    """Native voxel -> tkr ("surface RAS") mm affine of ``image``, as FreeSurfer computes it.

    FreeSurfer's tkr matrix keeps the volume's direction cosines and voxel sizes and moves the
    volume centre (voxel ``shape / 2``) to the origin. nibabel's ``MGHHeader.get_vox2ras_tkr()``
    instead always returns the matrix of an LIA-stored volume, which is wrong for any other storage
    order, for example the RAS ``orig.mgz`` that ``prepare_images()`` writes without FreeSurfer.
    For LIA volumes the two agree exactly.
    """
    if isinstance(image, (str, Path)):
        image = nib.load(str(image))
    affine = np.asarray(image.affine, dtype=np.float64)
    shape = np.asarray(image.shape[:3], dtype=np.float64)
    vox2tkr = affine.copy()
    vox2tkr[:3, 3] = -affine[:3, :3] @ (shape / 2.0)
    return vox2tkr


def tkr_from_ras_voxel_affine(image: nib.spatialimages.SpatialImage | str | Path | None) -> np.ndarray:
    """Return the 4x4 affine mapping canonical-RAS voxel indices to tkr mm.

    ``image`` is the native (not reoriented) FreeSurfer volume whose header
    defines the surface frame, typically ``mri/orig.mgz``, stored in any
    orientation. ``None`` falls back to the conformed LIA-volume constant.
    """
    if image is None:
        return conformed_tkr_from_ras_voxel()
    if isinstance(image, (str, Path)):
        image = nib.load(str(image))
    native_from_ras_voxel = inv_ornt_aff(io_orientation(image.affine), image.shape[:3])
    return vox2tkr_affine(image) @ native_from_ras_voxel


def apply_affine(affine: np.ndarray | torch.Tensor, points):
    """Apply a 4x4 affine to an ``(N, 3)`` array or tensor."""
    if torch.is_tensor(points):
        A = torch.as_tensor(affine, dtype=points.dtype, device=points.device)
        return points @ A[:3, :3].T + A[:3, 3]
    A = np.asarray(affine, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    return (pts @ A[:3, :3].T + A[:3, 3]).astype(np.float32)


def tkr_to_ras_voxel(points_tkr, image=None):
    return apply_affine(np.linalg.inv(tkr_from_ras_voxel_affine(image)), points_tkr)


def ras_voxel_to_tkr(points_vox, image=None):
    return apply_affine(tkr_from_ras_voxel_affine(image), points_vox)


# --------------------------------------------------------------------------- #
# FreeSurfer surface / overlay I/O
# --------------------------------------------------------------------------- #
def read_fs_surface(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = nib.freesurfer.read_geometry(str(path))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def volume_info_from_image(image: nib.spatialimages.SpatialImage | str | Path, filename: str = "orig.mgz") -> dict:
    """Build the ``volume_info`` dict FreeSurfer surfaces embed for Freeview alignment."""
    if isinstance(image, (str, Path)):
        image = nib.load(str(image))
    affine = np.asarray(image.affine, dtype=np.float64)
    shape = np.asarray(image.shape[:3], dtype=np.int32)
    zooms = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    dirs = affine[:3, :3] / zooms[np.newaxis, :]
    cras = affine @ np.array([shape[0] / 2.0, shape[1] / 2.0, shape[2] / 2.0, 1.0])
    return {
        "head": np.array([2, 0, 20], dtype=np.int32),
        "valid": "1  # volume info valid",
        "filename": str(filename),
        "volume": shape,
        "voxelsize": zooms,
        "xras": dirs[:, 0],
        "yras": dirs[:, 1],
        "zras": dirs[:, 2],
        "cras": cras[:3],
    }


def write_fs_surface(
    path: str | Path,
    vertices_tkr: np.ndarray,
    faces: np.ndarray,
    *,
    volume_info: Mapping | None = None,
    create_stamp: str | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_geometry(
        str(path),
        np.asarray(vertices_tkr, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        create_stamp=create_stamp or "created by scalesurfer",
        volume_info=dict(volume_info) if volume_info is not None else None,
    )
    return path


def write_fs_overlay(path: str | Path, values: np.ndarray, n_faces: int) -> Path:
    """Write a per-vertex scalar in FreeSurfer "curv" format (thickness, area, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_morph_data(str(path), np.asarray(values, dtype=np.float32), fnum=int(n_faces))
    return path


def write_fs_annot(path: str | Path, labels: np.ndarray, ctab: np.ndarray, names: list[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_annot(
        str(path),
        np.asarray(labels, dtype=np.int32),
        np.asarray(ctab, dtype=np.int32),
        [str(n) for n in names],
        fill_ctab=True,
    )
    return path


def write_fs_label(path: str | Path, vertex_ids: np.ndarray, vertices_tkr: np.ndarray, *, subject: str = "subject") -> Path:
    """Write a FreeSurfer ``.label`` file (used for ``?h.cortex.label``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_ids = np.asarray(vertex_ids, dtype=np.int64)
    coords = np.asarray(vertices_tkr, dtype=np.float64)[vertex_ids]
    with open(path, "w") as handle:
        handle.write(f"#!ascii label  , from subject {subject} vox2ras=TkReg\n")
        handle.write(f"{len(vertex_ids)}\n")
        for vid, (x, y, z) in zip(vertex_ids, coords):
            handle.write(f"{vid}  {x:.3f}  {y:.3f}  {z:.3f} 0.0000000000\n")
    return path


# --------------------------------------------------------------------------- #
# Mesh topology helpers (NumPy)
# --------------------------------------------------------------------------- #
def unique_edges(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    return np.unique(edges, axis=0)


def face_neighbors(faces: np.ndarray) -> np.ndarray:
    """Edge-adjacent face ids per face, shape (F, 3); a face's own id fills missing neighbours."""
    faces = np.asarray(faces, dtype=np.int64)
    n = len(faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    face_id = np.tile(np.arange(n), 3)
    key = edges[:, 0] * (faces.max() + 1) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    key_s, face_s = key[order], face_id[order]
    same_next = np.concatenate([key_s[1:] == key_s[:-1], [False]])
    out = np.repeat(np.arange(n)[:, None], 3, axis=1)
    slot = np.zeros(n, dtype=np.int64)
    pairs_a = face_s[:-1][same_next[:-1]]
    pairs_b = face_s[1:][same_next[:-1]]
    for a, b in ((pairs_a, pairs_b), (pairs_b, pairs_a)):
        for f, g in zip(a.tolist(), b.tolist()):
            if slot[f] < 3:
                out[f, slot[f]] = g
                slot[f] += 1
    return out


def vertex_incident_faces(faces: np.ndarray, n_vertices: int, max_faces: int = 8) -> np.ndarray:
    """(V, max_faces) ids of faces incident to each vertex, padded by repetition."""
    faces = np.asarray(faces, dtype=np.int64)
    vid = faces.reshape(-1)
    fid = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(vid, kind="stable")
    vid, fid = vid[order], fid[order]
    counts = np.bincount(vid, minlength=n_vertices)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    out = np.zeros((n_vertices, max_faces), dtype=np.int64)
    for k in range(max_faces):
        take = np.minimum(k, np.maximum(counts - 1, 0))
        out[:, k] = fid[np.minimum(offsets[:-1] + take, len(fid) - 1)]
    return out


def euler_characteristic(n_vertices: int, faces: np.ndarray) -> int:
    return int(n_vertices) - int(len(unique_edges(faces))) + int(len(faces))


def vertex_adjacency_lists(n_vertices: int, faces: np.ndarray) -> list[np.ndarray]:
    edges = unique_edges(faces)
    order = np.argsort(np.concatenate([edges[:, 0], edges[:, 1]]), kind="stable")
    src = np.concatenate([edges[:, 0], edges[:, 1]])[order]
    dst = np.concatenate([edges[:, 1], edges[:, 0]])[order]
    counts = np.bincount(src, minlength=n_vertices)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return [dst[offsets[i] : offsets[i + 1]] for i in range(n_vertices)]


# --------------------------------------------------------------------------- #
# Differentiable mesh operations (PyTorch)
# --------------------------------------------------------------------------- #
class MeshTopology:
    """Static connectivity of a template mesh, shared by all deformed copies.

    Holds the index tensors needed for graph convolutions, Laplacian and edge
    regularisers, and area-weighted point sampling. Built once per template
    and moved to the training device.
    """

    def __init__(self, faces: np.ndarray | torch.Tensor, n_vertices: int):
        faces_np = np.asarray(faces.cpu() if torch.is_tensor(faces) else faces, dtype=np.int64)
        edges_np = unique_edges(faces_np)
        self.n_vertices = int(n_vertices)
        self.faces = torch.as_tensor(faces_np, dtype=torch.int64)
        self.edges = torch.as_tensor(edges_np, dtype=torch.int64)
        src = np.concatenate([edges_np[:, 0], edges_np[:, 1]])
        dst = np.concatenate([edges_np[:, 1], edges_np[:, 0]])
        self.neighbor_src = torch.as_tensor(src, dtype=torch.int64)
        self.neighbor_dst = torch.as_tensor(dst, dtype=torch.int64)
        degree = np.bincount(src, minlength=self.n_vertices).astype(np.float32)
        self.degree = torch.as_tensor(np.maximum(degree, 1.0), dtype=torch.float32)
        self.euler = self.n_vertices - int(len(edges_np)) + int(len(faces_np))
        vertex_face = np.full(self.n_vertices, -1, dtype=np.int64)
        for k in range(3):
            vertex_face[faces_np[::-1, k]] = np.arange(len(faces_np) - 1, -1, -1)
        self.vertex_face = torch.as_tensor(np.maximum(vertex_face, 0), dtype=torch.int64)
        self.face_neighbors = torch.as_tensor(face_neighbors(faces_np), dtype=torch.int64)
        self.vertex_faces = torch.as_tensor(vertex_incident_faces(faces_np, self.n_vertices), dtype=torch.int64)

    def tiled(self, n_copies: int) -> "MeshTopology":
        """Connectivity of ``n_copies`` disjoint copies stacked along the vertex axis."""
        faces = self.faces.cpu().numpy()
        stacked = np.concatenate([faces + i * self.n_vertices for i in range(int(n_copies))], axis=0)
        return MeshTopology(stacked, self.n_vertices * int(n_copies)).to(self.faces.device)

    def to(self, device) -> "MeshTopology":
        for name in ("faces", "edges", "neighbor_src", "neighbor_dst", "degree", "vertex_face", "face_neighbors", "vertex_faces"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    # Mean of neighbouring vertex features: (N, C) -> (N, C)
    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(values)
        out.index_add_(0, self.neighbor_src, values[self.neighbor_dst])
        return out / self.degree.to(values.dtype)[:, None]

    def laplacian(self, vertices: torch.Tensor) -> torch.Tensor:
        """Uniform Laplacian: neighbour mean minus the vertex itself."""
        return self.neighbor_mean(vertices) - vertices


def face_normals(vertices: torch.Tensor, faces: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    if normalize:
        normals = torch.nn.functional.normalize(normals, dim=-1, eps=1e-8)
    return normals


def face_areas(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    return 0.5 * face_normals(vertices, faces, normalize=False).norm(dim=-1)


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted vertex normals, unit length. Outward for FreeSurfer winding."""
    fn = face_normals(vertices, faces, normalize=False)
    normals = torch.zeros_like(vertices)
    for k in range(3):
        normals.index_add_(0, faces[:, k], fn)
    return torch.nn.functional.normalize(normals, dim=-1, eps=1e-8)


def mesh_volume(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return (v0 * torch.cross(v1, v2, dim=-1)).sum(dim=-1).sum() / 6.0


def sample_points_on_mesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    n_points: int,
    *,
    generator: torch.Generator | None = None,
    return_normals: bool = True,
    return_faces: bool = False,
):
    """Area-weighted uniform sampling of points (and face normals / face ids) on a mesh."""
    areas = face_areas(vertices.detach(), faces)
    probs = areas / areas.sum().clamp_min(1e-12)
    face_idx = torch.multinomial(probs, int(n_points), replacement=True, generator=generator)
    u = torch.rand(int(n_points), 1, device=vertices.device, dtype=vertices.dtype, generator=generator)
    v = torch.rand(int(n_points), 1, device=vertices.device, dtype=vertices.dtype, generator=generator)
    flip = (u + v) > 1.0
    u = torch.where(flip, 1.0 - u, u)
    v = torch.where(flip, 1.0 - v, v)
    w = 1.0 - u - v
    tri = faces[face_idx]
    points = u * vertices[tri[:, 0]] + v * vertices[tri[:, 1]] + w * vertices[tri[:, 2]]
    out = [points]
    if return_normals:
        out.append(face_normals(vertices, faces)[face_idx])
    if return_faces:
        out.append(face_idx)
    return out[0] if len(out) == 1 else tuple(out)


def midpoint_subdivide(vertices: np.ndarray, faces: np.ndarray, vertex_data: dict[str, np.ndarray] | None = None):
    """One level of 1-to-4 midpoint subdivision (icosphere order n -> n+1 connectivity).

    New vertices sit at edge midpoints; per-vertex integer/boolean data in
    ``vertex_data`` is copied from the first endpoint of the edge (labels,
    masks). Returns ``(vertices, faces, data)``.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    edges = unique_edges(f)
    n_v = len(v)
    edge_id = {(int(a), int(b)): n_v + i for i, (a, b) in enumerate(edges)}
    mid = 0.5 * (v[edges[:, 0]] + v[edges[:, 1]])
    new_v = np.concatenate([v, mid], axis=0)

    def eid(a, b):
        return edge_id[(a, b) if a < b else (b, a)]

    new_f = np.empty((len(f) * 4, 3), dtype=np.int64)
    for i, (a, b, c) in enumerate(f.tolist()):
        ab, bc, ca = eid(a, b), eid(b, c), eid(c, a)
        new_f[4 * i] = (a, ab, ca)
        new_f[4 * i + 1] = (b, bc, ab)
        new_f[4 * i + 2] = (c, ca, bc)
        new_f[4 * i + 3] = (ab, bc, ca)
    data = {}
    for key, arr in (vertex_data or {}).items():
        arr = np.asarray(arr)
        data[key] = np.concatenate([arr, arr[edges[:, 0]]], axis=0)
    return new_v.astype(np.float32), new_f, data


def laplacian_smooth_numpy(vertices: np.ndarray, faces: np.ndarray, iterations: int, lam: float = 0.5) -> np.ndarray:
    """Simple uniform Laplacian smoothing (used offline for template building)."""
    topo = MeshTopology(faces, len(vertices))
    v = torch.as_tensor(np.asarray(vertices, dtype=np.float64))
    for _ in range(int(iterations)):
        v = v + float(lam) * topo.laplacian(v)
    return v.numpy().astype(np.float32)


def taubin_smooth_numpy(
    vertices: np.ndarray, faces: np.ndarray, iterations: int, lam: float = 0.5, mu: float = -0.53
) -> np.ndarray:
    topo = MeshTopology(faces, len(vertices))
    v = torch.as_tensor(np.asarray(vertices, dtype=np.float64))
    for _ in range(int(iterations)):
        v = v + float(lam) * topo.laplacian(v)
        v = v + float(mu) * topo.laplacian(v)
    return v.numpy().astype(np.float32)


__all__ = [
    "CONFORMED_SHAPE",
    "CONFORMED_TKR_OFFSET",
    "HEMIS",
    "MeshTopology",
    "SURFACE_NAMES",
    "apply_affine",
    "conformed_tkr_from_ras_voxel",
    "euler_characteristic",
    "face_areas",
    "face_neighbors",
    "vertex_incident_faces",
    "face_normals",
    "laplacian_smooth_numpy",
    "mesh_volume",
    "midpoint_subdivide",
    "ras_voxel_to_tkr",
    "read_fs_surface",
    "sample_points_on_mesh",
    "taubin_smooth_numpy",
    "tkr_from_ras_voxel_affine",
    "tkr_to_ras_voxel",
    "vox2tkr_affine",
    "unique_edges",
    "vertex_adjacency_lists",
    "vertex_normals",
    "volume_info_from_image",
    "write_fs_annot",
    "write_fs_label",
    "write_fs_overlay",
    "write_fs_surface",
]
