"""Losses for the coarse-to-fine mesh network (``meshnet.py``).

Data terms use exact point-to-triangle distances in both directions (``losses.point_to_mesh_distance``),
not distances between two random point clouds: with ~1 sample/mm^2 two independent samplings of the
*same* surface are already ~0.4-0.5 mm apart on average, a noise floor of the size of the errors we
want to remove.

* ``distance_terms``: squared distance (Chamfer), the unsquared mean distance (``l1``, the ASSD itself)
  and, given per-vertex sigma, the Gaussian (or Laplace: ``|d| / b + log 2b``) negative
  log-likelihood ``d^2 / (2 sigma^2) + log sigma`` of the same distances. The distance is the residual
  along the surface normal, so one sigma per vertex suffices (BrainNet uses three, per voxel axis,
  which is not rotation invariant). ``beta`` > 0 gives beta-NLL (Seitzer et al. 2022), weighting each
  point's NLL by stop-grad(sigma^(2 beta)) so high-variance regions are not under-fitted.
* ``taubin_loss``: ``|v - S^n v|^2`` with S one Taubin lambda/mu step. A pure high-pass penalty: the
  per-eigenvalue factor (1 - f(k)^n)^2 is ~1e-6 at gyral scale (k = 0.1) but ~1 at edge scale
  (k = 2), so it removes mesh noise without flattening folds (a Laplacian penalty grows like k^2).
* ``edge_cv_loss``: squared coefficient of variation of edge lengths (scale invariant).
* ``triangle_quality_loss``: 1 - mean of 4 sqrt(3) A / sum(l^2) (1 for equilateral triangles).
* ``normal_angle_loss``: (1 - cos(pial_i - white_i, n_white_i))^2, the white->pial direction prior.
* ``tangential_only``: the same vertices, but gradients reach them only within each vertex's tangent plane. Wrapping
  the mesh-quality terms with it lets them re-space the mesh without changing its shape (the shape is left to the data).
"""

from __future__ import annotations

import math

import torch

from .geometry import MeshTopology, face_areas, vertex_normals
from .losses import nearest_neighbor, point_to_mesh_distance


def sample_with_barycentrics(vertices: torch.Tensor, faces: torch.Tensor, n: int, generator=None):
    """Area-weighted points on a mesh with their face indices and barycentric weights."""
    areas = face_areas(vertices.detach(), faces)
    face = torch.multinomial(areas / areas.sum().clamp_min(1e-12), int(n), replacement=True, generator=generator)
    u = torch.rand(int(n), 1, device=vertices.device, dtype=vertices.dtype, generator=generator)
    v = torch.rand(int(n), 1, device=vertices.device, dtype=vertices.dtype, generator=generator)
    flip = (u + v) > 1.0
    u, v = torch.where(flip, 1.0 - u, u), torch.where(flip, 1.0 - v, v)
    w = torch.cat([1.0 - u - v, u, v], dim=1)  # (n, 3)
    tri = faces[face]
    pts = (w[:, :, None] * vertices[tri]).sum(1)
    return pts, tri, w


def distance_terms(
    pred_vertices: torch.Tensor,
    topo: MeshTopology,
    gt: dict[str, torch.Tensor],
    gt_points: torch.Tensor,
    *,
    sigma: torch.Tensor | None = None,
    n_samples: int = 100_000,
    beta: float = 0.0,
    sigma_min: float = 0.05,
    mode: str = "exact",
    nll: str = "gauss",
    generator=None,
    detach_nll: bool = False,
) -> dict[str, torch.Tensor]:
    """Squared-distance Chamfer, ASSD and (with ``sigma`` (V, 1)) the Gaussian NLL, both directions.

    Prediction side: all vertices plus ``n_samples`` area-weighted face samples. GT side: ``gt_points``
    (pre-sampled on the GT mesh). ``gt`` holds ``vertices``, ``faces`` and ``vertex_faces`` of the GT mesh.
    ``detach_nll``: the NLL sees detached distances, so it trains sigma only and never reweights the location
    fit (location then comes from ``l1``/``chamfer``; Stirn et al. 2023, faithful heteroscedastic regression).
    """
    pts, tri, w = sample_with_barycentrics(pred_vertices, topo.faces, n_samples, generator)
    if mode == "points":
        # BrainNet: nearest neighbours between two random point clouds (no vertices, no triangles)
        _, i_p2g = nearest_neighbor(pts, gt_points)
        _, i_g2p = nearest_neighbor(gt_points, pts.detach())
        d_p2g = (pts - gt_points[i_p2g]).norm(dim=-1)
        d_g2p = (gt_points - pts[i_g2p]).norm(dim=-1)
        tri_g2p = tri[i_g2p]
        w_g2p = w[i_g2p]
        p_tri, p_w = tri, w
    else:
        p = torch.cat([pred_vertices, pts], dim=0)
        d_p2g, face_p2g = point_to_mesh_distance(p, gt["vertices"], gt["faces"], gt["vertex_faces"])
        # folds: a sample's own face normal against the normal of its closest reference face (orientation-aware)
        gv, gfc = gt["vertices"], gt["faces"][face_p2g[len(pred_vertices):]]
        n_ref = torch.cross(gv[gfc[:, 1]] - gv[gfc[:, 0]], gv[gfc[:, 2]] - gv[gfc[:, 0]], dim=-1)
        pv = pred_vertices
        n_pred = torch.cross(pv[tri[:, 1]] - pv[tri[:, 0]], pv[tri[:, 2]] - pv[tri[:, 0]], dim=-1)
        cos = (torch.nn.functional.normalize(n_pred, dim=-1, eps=1e-12) * torch.nn.functional.normalize(n_ref, dim=-1, eps=1e-12)).sum(-1)
        flip_term = torch.relu(-cos).mean()
        flip_share = (cos.detach() < -0.5).float().mean()
        d_g2p, face_g2p = point_to_mesh_distance(gt_points, pred_vertices, topo.faces, topo.vertex_faces)
        tri_g2p, w_g2p = topo.faces[face_g2p], None
        p_tri, p_w = None, None
    out = {
        "chamfer": 0.5 * ((d_p2g ** 2).mean() + (d_g2p ** 2).mean()),
        "l1": 0.5 * (d_p2g.mean() + d_g2p.mean()),   # the ASSD itself
        "assd": 0.5 * (d_p2g.detach().mean() + d_g2p.detach().mean()),
    }
    if mode != "points":
        out["flip"] = flip_term          # mean of max(0, -cos) over the area samples: 0 unless faces point against the reference
        out["flip_share"] = flip_share   # area share with cos < -0.5
    nll_kind = nll
    if sigma is not None:
        if sigma.shape[-1] == 1:
            s = sigma[..., 0].clamp_min(sigma_min)
        else:  # per-axis sigma (BrainNet): use the RMS over axes for the isotropic distance residual
            s = sigma.pow(2).mean(-1).sqrt().clamp_min(sigma_min)
        s_p = (p_w * s[p_tri]).sum(1) if p_tri is not None else torch.cat([s, (w * s[tri]).sum(1)])
        s_g = (w_g2p * s[tri_g2p]).sum(1) if w_g2p is not None else s[tri_g2p].mean(1)

        def nll(d, sg):
            if detach_nll:
                d = d.detach()
            if nll_kind == "laplace":  # |d| / b + log(2 b): the location loss is L1, i.e. the ASSD
                term = d / sg + torch.log(2 * sg)
            else:
                term = 0.5 * (d / sg) ** 2 + torch.log(sg) + 0.5 * math.log(2 * math.pi)
            if beta > 0:
                term = term * sg.detach() ** (2 * beta)
            return term.mean()

        out["nll"] = 0.5 * (nll(d_p2g, s_p) + nll(d_g2p, s_g))
        out["sigma_mean"] = s.detach().mean()
    return out


def taubin_loss(vertices: torch.Tensor, topo: MeshTopology, lam: float = 0.33, mu: float = -0.34, iterations: int = 10) -> torch.Tensor:
    s = vertices
    for _ in range(iterations):
        s = s + lam * topo.laplacian(s)
        s = s + mu * topo.laplacian(s)
    return ((vertices - s) ** 2).sum(-1).mean()


def edge_cv_loss(vertices: torch.Tensor, topo: MeshTopology, mask: torch.Tensor | None = None,
                 scale: torch.Tensor | None = None) -> torch.Tensor:
    """Squared coefficient of variation of edge lengths. With ``mask`` (V,) only edges between two masked vertices
    count (e.g. the cortex: the template's medial wall has ~1.7x the area of a subject's, so uniform edges there
    force the excess area into folds). ``scale`` (E,) gives each edge a target length relative to the others
    (lengths are divided by it before the CV), so a region can be asked for a denser mesh."""
    e = topo.edges
    keep = None
    if mask is not None:
        keep = mask[e[:, 0]] & mask[e[:, 1]]
        e = e[keep]
    length = (vertices[e[:, 0]] - vertices[e[:, 1]]).norm(dim=-1)
    if scale is not None:
        length = length / (scale[keep] if keep is not None else scale)
    return ((length / length.mean().clamp_min(1e-8) - 1.0) ** 2).mean()


def triangle_quality_loss(vertices: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    f = topo.faces
    a, b, c = vertices[f[:, 0]], vertices[f[:, 1]], vertices[f[:, 2]]
    area = 0.5 * torch.cross(b - a, c - a, dim=-1).norm(dim=-1)
    l2 = ((b - a) ** 2).sum(-1) + ((c - b) ** 2).sum(-1) + ((a - c) ** 2).sum(-1)
    return 1.0 - (4.0 * math.sqrt(3.0) * area / l2.clamp_min(1e-12)).mean()


def normal_angle_loss(white: torch.Tensor, pial: torch.Tensor, faces: torch.Tensor, eps: float = 0.1, mask: torch.Tensor | None = None) -> torch.Tensor:
    """(1 - cos)^2 between pial_i - white_i and the white normal; |d| is softened by ``eps`` mm so the
    loss is finite (= 1, pushing outward) when pial and white coincide."""
    n = vertex_normals(white, faces)
    d = pial - white
    cos = (d * n).sum(-1) / torch.sqrt((d ** 2).sum(-1) + eps ** 2)
    term = (1.0 - cos) ** 2
    if mask is not None:
        term = term[mask]
    return term.mean()


def tangential_only(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Identity in value; the backward pass removes each vertex gradient's component along the vertex normal.

    Edge-length and triangle-shape terms move vertices along the normal as well as along the surface: on a curved
    surface, flattening a vertex evens out its edges. With a regression target that is partly unpredictable, the data
    term's fine-scale pull averages out over subjects while such a regulariser's pull does not, so even a small normal
    component biases the shape toward smooth. Projected, the regulariser only redistributes vertices along the surface
    (the tangential/normal split of classical deformable surfaces, e.g. Dale, Fischl & Sereno 1999)."""
    n = vertex_normals(vertices.detach(), faces)
    d = vertices - vertices.detach()
    return vertices.detach() + d - (d * n).sum(-1, keepdim=True) * n


class _CoarseBoost(torch.autograd.Function):
    """Identity in value; backward g -> g + alpha * n * S^steps (n . g), S = (I + D^-1/2 A D^-1/2) / 2."""

    @staticmethod
    def forward(ctx, vertices, normals, src, dst, w, alpha, steps, steps_hi):
        ctx.save_for_backward(normals, src, dst, w)
        ctx.alpha, ctx.steps, ctx.steps_hi = float(alpha), int(steps), int(steps_hi)
        return vertices.clone()

    @staticmethod
    def backward(ctx, g):
        n, src, dst, w = ctx.saved_tensors
        s = (g * n).sum(-1, keepdim=True)
        for _ in range(ctx.steps):
            s = 0.5 * (s + torch.zeros_like(s).index_add_(0, src, s[dst] * w))
        band = s
        if ctx.steps_hi > ctx.steps:  # band-pass: S^steps - S^steps_hi (eigenvalues mu^k - mu^K >= 0)
            for _ in range(ctx.steps_hi - ctx.steps):
                s = 0.5 * (s + torch.zeros_like(s).index_add_(0, src, s[dst] * w))
            band = band - s
        return g + ctx.alpha * band * n, None, None, None, None, None, None, None


def coarse_boost(vertices: torch.Tensor, topo: MeshTopology, alpha: float, steps: int = 64, steps_hi: int = 0) -> torch.Tensor:
    """Identity in value; in the backward pass the smooth part of the gradient along the normal is amplified.

    The incoming gradient g (per vertex, 3-D) gets an extra ``alpha * n * S^steps (n . g)``: its normal component,
    diffused on the mesh by ``steps`` rounds of a symmetric neighbour average (64 rounds ~ 7 mm on ico-7), added back
    along the normal. P = I + alpha n S^k n^T is symmetric positive definite (S's eigenvalues lie in [0, 1]), so it is a
    valid preconditioner: coarse normal modes (whole regions moving together along their normals) get up to (1 + alpha)
    times the step, fine modes and tangential motion keep theirs. A Sobolev-type gradient (Sobolev active contours,
    Sundaramoorthi et al. 2007; Nicolet et al. 2021 for mesh optimisation), applied to the output of a network.
    ``steps_hi`` > ``steps`` boosts only a band, S^steps - S^steps_hi (e.g. 64 / 256: ~7-14 mm), still positive semi-definite.
    A negative ``alpha`` in [-1, 0) damps the band instead (normal eigenvalues 1 + alpha mu in [1 + alpha, 1]); below -1 P is
    indefinite, so that is rejected."""
    if not alpha:
        return vertices
    if alpha < -1:
        raise ValueError(f"coarse_boost alpha {alpha} < -1 would make the preconditioner indefinite")
    n = vertex_normals(vertices.detach(), topo.faces)
    deg = topo.degree.to(device=vertices.device, dtype=vertices.dtype)
    src, dst = topo.neighbor_src.to(vertices.device), topo.neighbor_dst.to(vertices.device)
    w = (deg[src] * deg[dst]).rsqrt()[:, None]
    return _CoarseBoost.apply(vertices, n, src, dst, w, float(alpha), int(steps), int(steps_hi))


__all__ = ["coarse_boost", "distance_terms", "edge_cv_loss", "normal_angle_loss", "sample_with_barycentrics", "tangential_only", "taubin_loss", "triangle_quality_loss"]


def label_anchor_distance(points: torch.Tensor, point_labels: torch.Tensor, ref_vertices: torch.Tensor, ref_labels: torch.Tensor) -> torch.Tensor:
    """(N,) distance from each point to the nearest reference vertex carrying the same label (a region anchor).

    Points whose label has no reference vertex get distance 0 (no pull). Used to keep template vertices in their own
    anatomical region: the surface-distance loss cannot see sliding along the surface.
    """
    from .losses import nearest_neighbor

    out = points.new_zeros(points.shape[0])
    pl, rl = point_labels.long(), ref_labels.long()
    n_lab = int(max(int(pl.max()), int(rl.max()))) + 1 if pl.numel() and rl.numel() else 0
    if n_lab == 0:
        return out
    have = torch.zeros(n_lab, dtype=torch.bool, device=pl.device)
    have[rl] = True
    q = have[pl]
    if not bool(q.any()):
        return out
    # One label-aware search for all labels (a query only sees reference vertices of its own label).
    qi = torch.nonzero(q).squeeze(1)
    _, idx = nearest_neighbor(points.detach()[qi], ref_vertices.detach(), query_labels=pl[qi], reference_labels=rl)
    out[qi] = (points[qi] - ref_vertices[idx]).norm(dim=-1)
    return out
