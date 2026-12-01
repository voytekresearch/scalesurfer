"""Surface parcellation sampled from an aparc+aseg volume (FreeSurfer ``mris_sample_parc`` style).

Every white-surface vertex takes the majority cortical label found along its
outward normal inside the cortical ribbon. Labels are returned as
Desikan-Killiany colour-table indices (0 = unknown / medial wall), i.e.
``FreeSurfer id - 1000`` (lh) or ``- 2000`` (rh), which is the index space of
the fsaverage ``aparc.annot`` tables and of the surface template.
"""

from __future__ import annotations

import numpy as np
import torch

from .geometry import MeshTopology, vertex_normals


DK_N_LABELS = 36


def sample_parcellation(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    seg: torch.Tensor,
    hemi: str,
    *,
    offsets_mm=(0.5, 1.0, 1.5, 2.0, 2.5),
    fill_iterations: int = 10,
    topology: MeshTopology | None = None,
) -> torch.Tensor:
    """Per-vertex DK label indices (N,) for a white surface in the RAS-voxel frame of ``seg``.

    Vertices whose samples hit no cortical label of this hemisphere (medial
    wall, segmentation gaps) get label 0, then isolated gaps inside the cortex
    are filled by majority vote of labelled neighbours for ``fill_iterations``
    rounds (large unlabelled areas such as the medial wall stay 0).

    Normals are computed on the device of ``vertices``; sampling and gap filling
    run on the device of ``seg`` (labels are returned there). CPU vertices with a
    CUDA ``seg`` give the CPU result at GPU speed. ``topology`` is a precomputed
    ``MeshTopology`` of ``faces``; without it the connectivity is rebuilt per call.
    """
    seg = torch.as_tensor(seg)
    dev = seg.device
    base = 1000 if hemi == "lh" else 2000
    v = torch.as_tensor(vertices, dtype=torch.float32)
    f = torch.as_tensor(faces, dtype=torch.int64, device=v.device)
    n = vertex_normals(v, f).to(dev)
    v = v.to(dev)
    shape = torch.as_tensor(seg.shape, dtype=torch.int64, device=dev)
    votes = torch.zeros(v.shape[0], DK_N_LABELS, dtype=torch.int32, device=dev)
    rows = torch.arange(v.shape[0], device=dev)
    for off in offsets_mm:
        p = torch.round(v + float(off) * n).to(torch.int64)
        p = torch.minimum(torch.clamp(p, min=0), shape - 1)
        lab = seg[p[:, 0], p[:, 1], p[:, 2]].to(torch.int64) - base  # gather first, convert only the samples
        ok = (lab > 0) & (lab < DK_N_LABELS)
        votes[rows[ok], lab[ok]] += 1
    labels = votes.argmax(dim=1)
    labels[votes.sum(dim=1) == 0] = 0
    if fill_iterations > 0:
        topo = topology if topology is not None else MeshTopology(f.cpu(), v.shape[0])
        src, dst = topo.neighbor_src.to(dev), topo.neighbor_dst.to(dev)
        for _ in range(int(fill_iterations)):
            unl = labels == 0
            if not bool(unl.any()):
                break
            counts = torch.zeros(v.shape[0], DK_N_LABELS, dtype=torch.int32, device=dev)
            nb_lab = labels[dst]
            valid = nb_lab > 0
            counts.index_put_((src[valid], nb_lab[valid]), torch.ones(int(valid.sum()), dtype=torch.int32, device=dev), accumulate=True)
            has = counts.sum(dim=1) >= 3  # fill only vertices mostly surrounded by labelled cortex
            fill = unl & has
            labels[fill] = counts[fill].argmax(dim=1)
    return labels


def dk_ctab_and_names(template) -> tuple[np.ndarray, list[str]]:
    return np.asarray(template.aparc_ctab, dtype=np.int32), list(template.aparc_names)


__all__ = ["DK_N_LABELS", "dk_ctab_and_names", "sample_parcellation"]
