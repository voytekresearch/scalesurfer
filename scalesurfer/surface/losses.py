"""Mesh losses for surface training: Chamfer + normals, regularisers, coupling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import MeshTopology, face_normals, sample_points_on_mesh, vertex_normals


class _ExactMatmul:
    """Disable TF32 inside nearest-neighbour search: TF32 matmuls in ``cdist`` corrupt sub-mm matches."""

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        return self

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.prev
        return False


@torch.no_grad()
def nearest_neighbor_brute(
    query: torch.Tensor,
    reference: torch.Tensor,
    chunk: int = 2048,
    max_elements: int = 1 << 25,
    query_labels: torch.Tensor | None = None,
    reference_labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Brute-force nearest neighbour; distances are recomputed exactly from the matched pairs.

    ``torch.cdist`` uses the |a|^2 + |b|^2 - 2ab expansion, which loses
    ~1e-3 mm^2 for coordinates near 150 mm; that is fine for picking the
    index but not for sub-millimetre distances.

    Each chunk's distance matrix is capped at ``max_elements`` entries (128 MB): with a dense
    reference (hi-res FreeSurfer surfaces have ~750k vertices) a fixed 2048-row chunk needs ~12 GB.
    With labels, only reference points carrying the query's label count.
    """
    chunk = max(1, min(int(chunk), int(max_elements) // max(1, reference.shape[0])))
    idxs = []
    with _ExactMatmul():
        for start in range(0, query.shape[0], chunk):
            d = torch.cdist(query[start : start + chunk], reference)
            if query_labels is not None:
                d = d.masked_fill(reference_labels[None, :] != query_labels[start : start + chunk, None], float("inf"))
            idxs.append(d.argmin(dim=1))
    idx = torch.cat(idxs) if idxs else torch.zeros(0, dtype=torch.long, device=query.device)
    dist = (query - reference[idx]).norm(dim=-1)
    return dist, idx


@torch.no_grad()
def _grid_nearest(q: torch.Tensor, r: torch.Tensor, cell: float, k_max: int, chunk: int, k_cap: int = 512, ql=None, rl=None):
    """One grid-hashing pass; returns (dist, idx), or ``None`` when cells are too crowded for this cell size.
    With labels (``ql``, ``rl``) a query only sees reference points of its own label."""
    device = q.device
    nq = q.shape[0]
    lo = torch.minimum(q.min(0).values, r.min(0).values) - cell
    hi = torch.maximum(q.max(0).values, r.max(0).values) + cell
    dims = ((hi - lo) / cell).floor().long() + 3
    strides = torch.tensor([int(dims[1] * dims[2]), int(dims[2]), 1], device=device)
    n_cells = int(dims.prod())
    r_id = (((r - lo) / cell).floor().long() * strides).sum(1)
    order = torch.argsort(r_id)
    r_sorted = r[order]
    rl_sorted = rl[order] if ql is not None else None
    counts = torch.bincount(r_id, minlength=n_cells)
    k_eff = max(int(k_max), int(counts.max()))
    if k_eff > int(k_cap):
        return None
    # Bound the candidate tensor (chunk x 27 x k_eff x 3 floats) to ~0.5 GB.
    chunk = max(1024, min(int(chunk), (128 * 1024 * 1024) // (27 * k_eff * 3)))
    starts = torch.cumsum(counts, 0) - counts
    offs = torch.stack(torch.meshgrid(*(torch.arange(-1, 2, device=device),) * 3, indexing="ij"), -1).reshape(-1, 3)
    neigh = (offs * strides).sum(1)
    ar = torch.arange(k_eff, device=device)
    dist = torch.empty(nq, device=device, dtype=q.dtype)
    idx = torch.empty(nq, dtype=torch.long, device=device)
    for s0 in range(0, nq, chunk):
        qs = q[s0 : s0 + chunk]
        q_id = (((qs - lo) / cell).floor().long() * strides).sum(1)
        cells = (q_id[:, None] + neigh[None, :]).clamp(0, n_cells - 1)
        c_start = starts[cells]
        c_count = counts[cells]
        cand = (c_start[:, :, None] + ar[None, None, :]).clamp(max=r.shape[0] - 1).reshape(qs.shape[0], -1)
        valid = (ar[None, None, :] < c_count[:, :, None]).reshape(qs.shape[0], -1)
        if ql is not None:
            valid = valid & (rl_sorted[cand] == ql[s0 : s0 + chunk, None])
        d2 = ((r_sorted[cand] - qs[:, None, :]) ** 2).sum(-1)
        d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
        dmin, j = d2.min(dim=1)
        dist[s0 : s0 + chunk] = dmin.sqrt()
        idx[s0 : s0 + chunk] = order[cand.gather(1, j[:, None])[:, 0]]
    return dist, idx


@torch.no_grad()
def nearest_neighbor(
    query: torch.Tensor,
    reference: torch.Tensor,
    cell: float = 2.0,
    k_max: int = 16,
    levels: int = 4,
    chunk: int = 32_768,
    query_labels: torch.Tensor | None = None,
    reference_labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact nearest ``reference`` point for every query point (distance, index).

    With ``query_labels`` / ``reference_labels``, the nearest reference point carrying the query's label
    (every query label must occur among the reference labels).

    Uniform-grid hashing: reference points are bucketed into ``cell``-sized
    voxels and each query is compared with the points of its 27 neighbouring
    cells in a few vectorised kernels. A match closer than ``cell`` is
    guaranteed to be the true nearest neighbour; queries matched farther away
    are re-run with the cell size doubled (``levels`` times) and finally by
    brute force, so the result always equals the brute-force answer while
    costing far less once the meshes are close to the targets.
    """
    q = query.detach()
    r = reference.detach()
    nq = q.shape[0]
    if nq == 0:
        return q.new_zeros(0), torch.zeros(0, dtype=torch.long, device=q.device)
    dist = torch.full((nq,), float("inf"), device=q.device, dtype=q.dtype)
    idx = torch.zeros(nq, dtype=torch.long, device=q.device)
    pending = torch.arange(nq, device=q.device)
    size = float(cell)
    for _ in range(int(levels)):
        ql = query_labels[pending] if query_labels is not None else None
        result = _grid_nearest(q[pending], r, size, k_max, chunk, ql=ql, rl=reference_labels)
        if result is None:
            break
        d, i = result
        dist[pending] = d
        idx[pending] = i
        done = d < size
        pending = pending[~done]
        if pending.numel() == 0:
            return dist, idx
        size *= 2.0
    ql = query_labels[pending] if query_labels is not None else None
    d, i = nearest_neighbor_brute(q[pending], r, query_labels=ql, reference_labels=reference_labels)
    dist[pending] = d
    idx[pending] = i
    return dist, idx


@torch.no_grad()
def nearest_neighbors_k(query: torch.Tensor, reference: torch.Tensor, k: int, cell: float = 2.0, levels: int = 4,
                        chunk: int = 16_384) -> torch.Tensor:
    """Indices (N, k) of the ``k`` nearest ``reference`` points of every query point, exact.

    Grid hashing as in :func:`nearest_neighbor`: a query whose k-th match lies closer than the cell size has its
    true k nearest points inside its 27 neighbouring cells; the others are re-run with the cell doubled, then by
    brute force. ``k == 1`` returns the same indices as :func:`nearest_neighbor`.
    """
    q, r = query.detach(), reference.detach()
    nq, k = q.shape[0], int(min(k, reference.shape[0]))
    out = torch.zeros((nq, k), dtype=torch.long, device=q.device)
    pending = torch.arange(nq, device=q.device)
    size = float(cell)
    for _ in range(int(levels)):
        if pending.numel() == 0:
            return out
        qp = q[pending]
        lo = torch.minimum(qp.min(0).values, r.min(0).values) - size
        hi = torch.maximum(qp.max(0).values, r.max(0).values) + size
        dims = ((hi - lo) / size).floor().long() + 3
        strides = torch.tensor([int(dims[1] * dims[2]), int(dims[2]), 1], device=q.device)
        n_cells = int(dims.prod())
        r_id = (((r - lo) / size).floor().long() * strides).sum(1)
        order = torch.argsort(r_id)
        r_sorted = r[order]
        counts = torch.bincount(r_id, minlength=n_cells)
        k_eff = max(16, int(counts.max()))
        if k_eff > 512:
            break
        starts = torch.cumsum(counts, 0) - counts
        offs = torch.stack(torch.meshgrid(*(torch.arange(-1, 2, device=q.device),) * 3, indexing="ij"), -1).reshape(-1, 3)
        neigh = (offs * strides).sum(1)
        ar = torch.arange(k_eff, device=q.device)
        ch = max(1024, min(int(chunk), (128 * 1024 * 1024) // (27 * k_eff * 3)))
        done_all = torch.zeros(pending.numel(), dtype=torch.bool, device=q.device)
        for s0 in range(0, pending.numel(), ch):
            qs = qp[s0 : s0 + ch]
            q_id = (((qs - lo) / size).floor().long() * strides).sum(1)
            cells = (q_id[:, None] + neigh[None, :]).clamp(0, n_cells - 1)
            cand = (starts[cells][:, :, None] + ar[None, None, :]).clamp(max=r.shape[0] - 1).reshape(qs.shape[0], -1)
            valid = (ar[None, None, :] < counts[cells][:, :, None]).reshape(qs.shape[0], -1)
            d2 = ((r_sorted[cand] - qs[:, None, :]) ** 2).sum(-1)
            d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
            dk, j = d2.topk(k, dim=1, largest=False)
            out[pending[s0 : s0 + ch]] = order[cand.gather(1, j)]
            done_all[s0 : s0 + ch] = dk[:, -1] < size * size
        pending = pending[~done_all]
        size *= 2.0
    for s0 in range(0, pending.numel(), 2048):  # brute force for what is left
        idx = pending[s0 : s0 + 2048]
        with _ExactMatmul():
            d = torch.cdist(q[idx], r)
        out[idx] = d.topk(k, dim=1, largest=False).indices
    return out


def chamfer_normal_loss(
    pred_points: torch.Tensor,
    pred_normals: torch.Tensor,
    gt_points: torch.Tensor,
    gt_normals: torch.Tensor,
    *,
    n_gt_queries: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bidirectional squared Chamfer distance and cosine normal loss.

    Nearest-neighbour search is non-differentiable (indices), but distances
    are recomputed differentiably from the matched pairs. ``n_gt_queries``
    limits the GT->prediction direction to a prefix of the (randomly
    sampled) GT points; the full GT set is always the reference for the
    prediction->GT direction.
    """
    _, idx_p2g = nearest_neighbor(pred_points, gt_points)
    gt_q = gt_points if n_gt_queries is None else gt_points[: int(n_gt_queries)]
    gt_qn = gt_normals if n_gt_queries is None else gt_normals[: int(n_gt_queries)]
    _, idx_g2p = nearest_neighbor(gt_q, pred_points)
    d_p2g = ((pred_points - gt_points[idx_p2g]) ** 2).sum(-1)
    d_g2p = ((gt_q - pred_points[idx_g2p]) ** 2).sum(-1)
    chamfer = 0.5 * (d_p2g.mean() + d_g2p.mean())
    cos_p2g = 1.0 - (pred_normals * gt_normals[idx_p2g]).sum(-1).abs()
    cos_g2p = 1.0 - (gt_qn * pred_normals[idx_g2p]).sum(-1).abs()
    normal = 0.5 * (cos_p2g.mean() + cos_g2p.mean())
    assd_proxy = 0.5 * (d_p2g.detach().sqrt().mean() + d_g2p.detach().sqrt().mean())
    return chamfer, normal, assd_proxy


def closest_point_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Closest point to ``p`` on each triangle ``(a, b, c)`` (Ericson, Real-Time Collision Detection 5.1.5).

    All inputs are (N, 3); fully vectorised and differentiable with respect to
    every argument, so it supports both loss directions.
    """
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    eps = 1e-12
    # Barycentric weights of the interior projection.
    total = va + vb + vc
    denom = 1.0 / torch.where(total.abs() > eps, total, torch.full_like(total, eps))
    v_in = vb * denom
    w_in = vc * denom
    # Edge projections.
    v_ab = (d1 / (d1 - d3).clamp(min=eps)).clamp(0, 1)
    w_ac = (d2 / (d2 - d6).clamp(min=eps)).clamp(0, 1)
    w_bc = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp(min=eps)).clamp(0, 1)
    # Region tests, evaluated in the same order as the reference algorithm.
    reg_a = (d1 <= 0) & (d2 <= 0)
    reg_b = (d3 >= 0) & (d4 <= d3)
    reg_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    reg_c = (d6 >= 0) & (d5 <= d6)
    reg_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    reg_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = a + ab * v_in[:, None] + ac * w_in[:, None]
    out = torch.where(reg_bc[:, None], b + (c - b) * w_bc[:, None], out)
    out = torch.where(reg_ac[:, None], a + ac * w_ac[:, None], out)
    out = torch.where(reg_c[:, None], c, out)
    out = torch.where(reg_ab[:, None], a + ab * v_ab[:, None], out)
    out = torch.where(reg_b[:, None], b, out)
    out = torch.where(reg_a[:, None], a, out)
    return out


def point_to_mesh_distance(
    points: torch.Tensor,
    mesh_vertices: torch.Tensor,
    mesh_faces: torch.Tensor,
    vertex_faces: torch.Tensor,
    k_vertices: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance from each point to the mesh surface around its ``k_vertices`` nearest mesh vertices.

    The candidate triangles are the faces incident to those vertices (``vertex_faces``, (V, K)). With
    ``k_vertices=1`` (the code before 2026-11-26) the closest face is missed where it is not incident to the single
    nearest vertex: on pial meshes ~13 % of points, +0.016 mm on average (audit 2026-11-26); 4 vertices bring this
    to ~0.002 mm. The closest candidate and the barycentric
    weights of its closest point are found without autograd; the distance is
    then recomputed from those (fixed) weights, which gives the exact
    gradient with respect to both ``points`` and ``mesh_vertices`` (envelope
    theorem: the closest point is a minimiser) at a fraction of the memory.
    Returns (distance, face index).
    """
    with torch.no_grad():
        if k_vertices <= 1:
            _, idx = nearest_neighbor(points, mesh_vertices)
            cand = vertex_faces[idx]  # (N, K)
        else:
            idx = nearest_neighbors_k(points, mesh_vertices, k_vertices)  # (N, k)
            cand = vertex_faces[idx].reshape(idx.shape[0], -1)  # (N, k*K); duplicates are harmless for the argmin
        n, k = cand.shape
        tri = mesh_faces[cand.reshape(-1)]
        mv = mesh_vertices.detach()
        p = points.detach()[:, None, :].expand(n, k, 3).reshape(-1, 3)
        a, b, c = mv[tri[:, 0]], mv[tri[:, 1]], mv[tri[:, 2]]
        closest = closest_point_on_triangles(p, a, b, c)
        d = (p - closest).norm(dim=-1).reshape(n, k)
        j = d.argmin(dim=1)
        sel = torch.arange(n, device=points.device) * k + j
        a, b, c, cp = a[sel], b[sel], c[sel], closest[sel]
        v0, v1, v2 = b - a, c - a, cp - a
        d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
        d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
        denom = (d00 * d11 - d01 * d01)
        denom = torch.where(denom.abs() > 1e-12, denom, torch.full_like(denom, 1e-12))
        wv = ((d11 * d20 - d01 * d21) / denom).clamp(0, 1)
        ww = ((d00 * d21 - d01 * d20) / denom).clamp(0, 1)
        wu = (1.0 - wv - ww).clamp(0, 1)
        face = cand.gather(1, j[:, None])[:, 0]
    tri_sel = mesh_faces[face]
    closest_diff = wu[:, None] * mesh_vertices[tri_sel[:, 0]] + wv[:, None] * mesh_vertices[tri_sel[:, 1]] + ww[:, None] * mesh_vertices[tri_sel[:, 2]]
    return (points - closest_diff).norm(dim=-1), face


def label_chamfer_loss(
    pred_vertices: torch.Tensor,
    pred_labels: torch.Tensor,
    gt_vertices: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    ignore: tuple[int, ...] = (0, 4),
    label_shift: float = 200.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared distance from each predicted vertex to the nearest GT vertex *of the same parcel*.

    Plain Chamfer is correspondence-free, so template vertices slide along the
    surface; this term anchors every template vertex to its own Desikan-
    Killiany region as labelled on the subject's FreeSurfer surface, which is
    what makes the inherited parcellation and vertex-wise thickness
    meaningful. All parcels are matched in one nearest-neighbour call by
    translating each parcel by ``label_shift * label`` along x so different
    parcels can never be mutual neighbours. Labels are template indices
    (``unknown``/``corpuscallosum`` ignored). Returns (loss, mean distance).
    """
    keep_p = ~torch.isin(pred_labels, torch.as_tensor(ignore, device=pred_labels.device))
    keep_g = ~torch.isin(gt_labels, torch.as_tensor(ignore, device=gt_labels.device))
    if int(keep_p.sum()) == 0 or int(keep_g.sum()) == 0:
        return pred_vertices.new_zeros(()), pred_vertices.new_zeros(())
    # Place parcels on a 4 x 3 x 3 lattice (spacing > any parcel's extent) so that one
    # nearest-neighbour call matches within parcels only, while keeping coordinates small
    # enough for float32 distance arithmetic to stay exact at the sub-millimetre level.
    def _lattice(labels: torch.Tensor) -> torch.Tensor:
        lab = labels.to(torch.int64)
        return torch.stack([lab % 4, (lab // 4) % 3, lab // 12], dim=1).to(pred_vertices.dtype) * float(label_shift)

    pv, pl = pred_vertices[keep_p], pred_labels[keep_p]
    gv, gl = gt_vertices[keep_g], gt_labels[keep_g]
    q = pv.detach() + _lattice(pl)
    r = gv + _lattice(gl)
    _, idx = nearest_neighbor(q, r, cell=4.0)
    same = gl[idx] == pl  # parcels missing on the GT surface match a foreign parcel far away: drop them
    if int(same.sum()) == 0:
        return pred_vertices.new_zeros(()), pred_vertices.new_zeros(())
    diff = pv[same] - gv[idx[same]]
    d2 = (diff ** 2).sum(-1)
    return d2.mean(), d2.detach().sqrt().mean()


def edge_length_loss(vertices: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    e = vertices[topo.edges[:, 0]] - vertices[topo.edges[:, 1]]
    lengths = e.norm(dim=-1)
    return ((lengths - lengths.mean()) ** 2).mean()


def laplacian_loss(vertices: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    return (topo.laplacian(vertices) ** 2).sum(-1).mean()


def edge_ratio_loss(
    vertices: torch.Tensor,
    reference: torch.Tensor,
    topo: MeshTopology,
    *,
    hinge_hi: float | None = None,
    hinge_lo: float | None = None,
) -> torch.Tensor:
    """Penalise edge length changes relative to the placed template.

    Default: mean((l / l0 - 1)^2). With hinges, only ratios above ``hinge_hi``
    or below ``hinge_lo`` are penalised, which still prevents degenerate
    edges but leaves the 1.5–3x stretch needed to unfold a smooth template
    into sulcal walls unpenalised.
    """
    e = (vertices[topo.edges[:, 0]] - vertices[topo.edges[:, 1]]).norm(dim=-1)
    e0 = (reference[topo.edges[:, 0]] - reference[topo.edges[:, 1]]).norm(dim=-1).clamp_min(1e-3)
    ratio = e / e0
    if hinge_hi is None and hinge_lo is None:
        return ((ratio - 1.0) ** 2).mean()
    loss = ratio.new_zeros(())
    if hinge_hi is not None:
        loss = loss + (F.relu(ratio - float(hinge_hi)) ** 2).mean()
    if hinge_lo is not None:
        loss = loss + (F.relu(float(hinge_lo) - ratio) ** 2).mean()
    return loss


def displacement_laplacian_loss(vertices: torch.Tensor, reference: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    """Smoothness of the deformation field (Laplacian of vertex displacements)."""
    return (topo.laplacian(vertices - reference) ** 2).sum(-1).mean()


def normal_consistency_loss(vertices: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    """1 - cos between vertex normals of neighbouring vertices (cheap proxy for face-pair consistency)."""
    n = vertex_normals(vertices, topo.faces)
    cos = (n[topo.neighbor_src] * n[topo.neighbor_dst]).sum(-1)
    return (1.0 - cos).mean()


def white_pial_hinge(white: torch.Tensor, pial: torch.Tensor, topo: MeshTopology, margin: float = 0.5) -> torch.Tensor:
    """Penalise pial vertices that are not at least ``margin`` outside the white surface."""
    n = vertex_normals(white, topo.faces)
    offset = ((pial - white) * n).sum(-1)
    return F.relu(margin - offset).mean()


def thickness_loss(
    white: torch.Tensor,
    pial: torch.Tensor,
    topo: MeshTopology,
    gt_white_vertices: torch.Tensor,
    gt_thickness: torch.Tensor,
    mask: torch.Tensor | None = None,
    beta: float = 0.5,
    n_samples: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervise FreeSurfer-style thickness of the predicted surfaces with ``?h.thickness``.

    ``n_samples`` evaluates the loss on a random subset of valid vertices (an unbiased
    estimate of the full mean at a fraction of the cost); ``None`` uses every vertex.

    Predicted thickness at white vertex ``v`` is the FreeSurfer Tlink definition
    used by :func:`scalesurfer.surface.inference.fs_style_thickness`: the mean
    of the exact distance from the white vertex to the pial surface and from
    the corresponding pial vertex to the white surface (both differentiable
    point-to-triangle distances). The target is the reference thickness at the
    nearest reference white vertex (matched without gradient). Returns
    ``(smooth-L1 loss, mean absolute error in mm)`` over vertices with a
    positive target (and ``mask`` when given, e.g. the template cortex mask).
    """
    with torch.no_grad():
        _, idx = nearest_neighbor(white.detach(), gt_white_vertices)
        target = gt_thickness[idx]
        valid = target > 0
        if mask is not None:
            valid = valid & mask.to(valid.device)
    idx_valid = torch.nonzero(valid, as_tuple=False).squeeze(1)
    if idx_valid.numel() == 0:
        zero = (pial - white).sum() * 0.0
        return zero, zero.detach()
    if n_samples is not None and 0 < n_samples < idx_valid.numel():
        idx_valid = idx_valid[torch.randperm(idx_valid.numel(), device=idx_valid.device)[:n_samples]]
    d_wp, _ = point_to_mesh_distance(white[idx_valid], pial, topo.faces, topo.vertex_faces)
    d_pw, _ = point_to_mesh_distance(pial[idx_valid], white, topo.faces, topo.vertex_faces)
    pred = 0.5 * (d_wp + d_pw)
    tgt = target[idx_valid]
    loss = F.smooth_l1_loss(pred, tgt, beta=beta)
    return loss, (pred - tgt).abs().mean().detach()


def _mesh_chamfer(pred_vertices, topo, pred_points, pred_normals, gt_mesh, gt_points, gt_normals, n_q):
    gt_v, gt_f, gt_vf = gt_mesh
    d_p2g, faces_p2g = point_to_mesh_distance(pred_points, gt_v, gt_f, gt_vf)
    d_g2p, faces_g2p = point_to_mesh_distance(gt_points[:n_q], pred_vertices, topo.faces, topo.vertex_faces)
    chamfer = 0.5 * ((d_p2g ** 2).mean() + (d_g2p ** 2).mean())
    gt_fn = face_normals(gt_v, gt_f)
    pred_fn = face_normals(pred_vertices, topo.faces)
    cos_p2g = 1.0 - (pred_normals * gt_fn[faces_p2g]).sum(-1).abs()
    cos_g2p = 1.0 - (gt_normals[:n_q] * pred_fn[faces_g2p]).sum(-1).abs()
    normal = 0.5 * (cos_p2g.mean() + cos_g2p.mean())
    assd = 0.5 * (d_p2g.detach().mean() + d_g2p.detach().mean())
    return chamfer, normal, assd


def surface_losses(
    pred_vertices: torch.Tensor,
    topo: MeshTopology,
    gt_points: torch.Tensor,
    gt_normals: torch.Tensor,
    *,
    reference_vertices: torch.Tensor | None = None,
    n_samples: int = 40_000,
    n_gt_queries: int | None = None,
    generator: torch.Generator | None = None,
    gt_mesh: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    edge_ratio_hinges: tuple[float | None, float | None] | None = None,
) -> dict[str, torch.Tensor]:
    """All per-surface loss terms for one predicted mesh against GT samples.

    With ``gt_mesh=(vertices, faces, vertex_faces)`` the Chamfer term becomes
    a point-to-surface distance in both directions (``vertex_faces`` from
    :func:`geometry.vertex_incident_faces`); otherwise it is the point-cloud
    Chamfer.
    """
    verts_n = vertex_normals(pred_vertices, topo.faces)
    if n_samples > 0:
        pts, pts_n = sample_points_on_mesh(pred_vertices, topo.faces, n_samples, generator=generator)
        pred_points = torch.cat([pred_vertices, pts], dim=0)
        pred_normals = torch.cat([verts_n, pts_n], dim=0)
    else:
        pred_points, pred_normals = pred_vertices, verts_n
    if gt_mesh is not None:
        n_q = gt_points.shape[0] if n_gt_queries is None else min(int(n_gt_queries), gt_points.shape[0])
        chamfer, normal, assd = _mesh_chamfer(pred_vertices, topo, pred_points, pred_normals, gt_mesh, gt_points, gt_normals, n_q)
    else:
        chamfer, normal, assd = chamfer_normal_loss(pred_points, pred_normals, gt_points, gt_normals, n_gt_queries=n_gt_queries)
    out = {
        "chamfer": chamfer,
        "normal": normal,
        "edge": edge_length_loss(pred_vertices, topo),
        "laplacian": laplacian_loss(pred_vertices, topo),
        "consistency": normal_consistency_loss(pred_vertices, topo),
        "assd": assd,
    }
    if reference_vertices is not None:
        out["displacement"] = displacement_laplacian_loss(pred_vertices, reference_vertices, topo)
        hi, lo = edge_ratio_hinges if edge_ratio_hinges is not None else (None, None)
        out["edge_ratio"] = edge_ratio_loss(pred_vertices, reference_vertices, topo, hinge_hi=hi, hinge_lo=lo)
    return out


DEFAULT_LOSS_WEIGHTS = {
    "chamfer": 1.0,
    "normal": 0.1,
    "edge": 0.1,
    "laplacian": 0.01,
    "displacement": 0.5,
    "edge_ratio": 0.0,
    "consistency": 0.01,
    "hinge": 1.0,
}


__all__ = [
    "DEFAULT_LOSS_WEIGHTS",
    "chamfer_normal_loss",
    "closest_point_on_triangles",
    "displacement_laplacian_loss",
    "point_to_mesh_distance",
    "edge_length_loss",
    "edge_ratio_loss",
    "label_chamfer_loss",
    "laplacian_loss",
    "nearest_neighbor",
    "nearest_neighbor_brute",
    "normal_consistency_loss",
    "surface_losses",
    "thickness_loss",
    "white_pial_hinge",
]
