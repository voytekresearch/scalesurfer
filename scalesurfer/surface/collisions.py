"""Exact self-intersection detection for triangle meshes on the GPU (pure torch).

Candidate face pairs come from a uniform grid over face centroids whose cell is the largest face extent, so two
faces with overlapping bounding boxes always sit in the same or adjacent cells; boxes are tested for overlap and the
remaining pairs exactly: two triangles in general position intersect iff an edge of one crosses the other. Faces that
share an edge are skipped; faces that share one vertex only test the edges away from that vertex. This reproduces
MeshLab's self-intersecting-face count (``metrics.self_intersecting_faces``) on our surfaces, ~100 ms per
163,842-vertex surface on an RTX 5090 instead of ~0.5 s on the CPU.
"""

from __future__ import annotations

import torch

_OFFSETS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]


def _candidate_pairs(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    tri = v[f]
    lo, hi = tri.min(1).values, tri.max(1).values
    cell = float((hi - lo).max()) + 1e-6
    c = torch.floor(((lo + hi) * 0.5 - lo.min(0).values) / cell).to(torch.int64) + 1
    dims = c.max(0).values + 2
    key = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    order = torch.argsort(key)
    skey = key[order]
    ids = torch.arange(len(f), device=v.device)
    out = []
    for off in torch.tensor(_OFFSETS, dtype=torch.int64, device=v.device):
        nkey = ((c[:, 0] + off[0]) * dims[1] + (c[:, 1] + off[1])) * dims[2] + (c[:, 2] + off[2])
        start = torch.searchsorted(skey, nkey)
        cnt = torch.searchsorted(skey, nkey, right=True) - start
        tot = int(cnt.sum())
        if tot == 0:
            continue
        a = torch.repeat_interleave(ids, cnt)
        base = torch.repeat_interleave(start - torch.cumsum(cnt, 0) + cnt, cnt)
        b = order[base + torch.arange(tot, device=v.device)]
        keep = a < b
        a, b = a[keep], b[keep]
        ov = ((lo[a] <= hi[b]) & (lo[b] <= hi[a])).all(1)
        out.append(torch.stack([a[ov], b[ov]], 1))
    return torch.cat(out) if out else torch.zeros(0, 2, dtype=torch.int64, device=v.device)


def segment_crosses_triangle(p0, p1, t0, t1, t2, eps: float = 1e-9, tol: float = 1e-6) -> torch.Tensor:
    """Does segment p0-p1 cross the interior of triangle (t0, t1, t2)? (Moller-Trumbore, strict.)"""
    d = p1 - p0
    e1, e2 = t1 - t0, t2 - t0
    h = torch.cross(d, e2, dim=-1)
    a = (e1 * h).sum(-1)
    ok = a.abs() > eps
    inv = 1.0 / torch.where(ok, a, torch.ones_like(a))
    s = p0 - t0
    u = (s * h).sum(-1) * inv
    q = torch.cross(s, e1, dim=-1)
    w = (d * q).sum(-1) * inv
    t = (e2 * q).sum(-1) * inv
    return ok & (u > tol) & (w > tol) & (u + w < 1 - tol) & (t > tol) & (t < 1 - tol)


def _candidate_pairs_cells(v: torch.Tensor, f: torch.Tensor, cell: float) -> torch.Tensor:
    """Face pairs (a < b) registered in a common grid cell (each face in every cell its bounding box overlaps)."""
    _, _, skey, sfid = _face_cell_grid(v, f, cell)
    start = torch.ones_like(skey, dtype=torch.bool)
    start[1:] = skey[1:] != skey[:-1]
    run_id = torch.cumsum(start.long(), 0) - 1
    run_start = torch.nonzero(start)[:, 0]
    run_len = torch.diff(torch.cat([run_start, run_start.new_tensor([len(skey)])]))
    # all ordered pairs inside each run: entry i pairs with the later entries of its run
    later = run_start[run_id] + run_len[run_id] - torch.arange(len(skey), device=v.device) - 1
    a_idx = torch.repeat_interleave(torch.arange(len(skey), device=v.device), later)
    b_idx = a_idx + 1 + torch.arange(int(later.sum()), device=v.device) - torch.repeat_interleave(torch.cumsum(later, 0) - later, later)
    a, b = sfid[a_idx], sfid[b_idx]
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    keep = a != b
    key = torch.unique(a[keep] * len(f) + b[keep])
    a, b = key // len(f), key % len(f)
    tri = v[f]
    lo, hi = tri.min(1).values, tri.max(1).values
    ov = ((lo[a] <= hi[b]) & (lo[b] <= hi[a])).all(1)
    return torch.stack([a[ov], b[ov]], 1)


@torch.no_grad()
def intersecting_face_pairs(v: torch.Tensor, f: torch.Tensor, chunk: int = 2_000_000, cell: float | None = 1.0) -> torch.Tensor:
    """(P, 2) pairs of faces (a < b) of the mesh (v (V, 3), f (F, 3) int64) that intersect each other.

    ``cell`` (mm): candidate pairs share a cell of a fine grid in which each face is registered in every cell its
    bounding box overlaps; ``None`` uses the coarse centroid grid (cell = largest face, 27 neighbours).
    """
    v = v.detach().float()
    pairs = _candidate_pairs(v, f) if cell is None else _candidate_pairs_cells(v, f, cell)
    found = []
    for s in range(0, len(pairs), chunk):
        a, b = pairs[s:s + chunk, 0], pairs[s:s + chunk, 1]
        fa, fb = f[a], f[b]
        shared = fa[:, :, None] == fb[:, None, :]
        sel = shared.sum((1, 2)) <= 1
        a, b, fa, fb, shared = a[sel], b[sel], fa[sel], fb[sel], shared[sel]
        sa, sb = shared.any(2), shared.any(1)
        A, B = v[fa], v[fb]
        hit = torch.zeros(len(a), dtype=torch.bool, device=v.device)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= ~(sa[:, i] | sa[:, j]) & segment_crosses_triangle(A[:, i], A[:, j], B[:, 0], B[:, 1], B[:, 2])
            hit |= ~(sb[:, i] | sb[:, j]) & segment_crosses_triangle(B[:, i], B[:, j], A[:, 0], A[:, 1], A[:, 2])
        found.append(torch.stack([a[hit], b[hit]], 1))
    return torch.cat(found) if found else torch.zeros(0, 2, dtype=torch.int64, device=v.device)


def self_intersecting_mask(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """(F,) bool: faces that intersect at least one other face."""
    pairs = intersecting_face_pairs(v, f)
    hit = torch.zeros(len(f), dtype=torch.bool, device=v.device)
    hit[pairs.reshape(-1)] = True
    return hit


def self_intersection_percent(v: torch.Tensor, f: torch.Tensor) -> float:
    """Percentage of self-intersecting faces (MeshLab's definition)."""
    return 100.0 * float(self_intersecting_mask(v, f).float().mean())


def penetration_loss(v: torch.Tensor, f: torch.Tensor, pairs: torch.Tensor | None = None, margin: float = 0.02) -> torch.Tensor:
    """Differentiable penetration depth of the mesh's self-intersections, summed and divided by the face count.

    For every edge of one face that crosses the other face of an intersecting pair, the depth is the shorter of its
    two endpoints' distances to the other face's plane (plus ``margin`` mm): the smallest move along that plane's
    normal that un-crosses the edge. The gradient pushes the nearer endpoint back through the plane and the plane
    away from it. Pairs are found exactly (``intersecting_face_pairs``, no gradient); depths are differentiable.
    """
    if pairs is None:
        pairs = intersecting_face_pairs(v, f)
    if len(pairs) == 0:
        return v.sum() * 0.0
    fa, fb = f[pairs[:, 0]], f[pairs[:, 1]]
    total = v.new_zeros(())
    for X, Y, fx, fy in ((v[fa], v[fb], fa, fb), (v[fb], v[fa], fb, fa)):
        shared = (fx[:, :, None] == fy[:, None, :]).any(2)
        n = torch.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            with torch.no_grad():
                cross = ~(shared[:, i] | shared[:, j]) & segment_crosses_triangle(X[:, i], X[:, j], Y[:, 0], Y[:, 1], Y[:, 2])
            if cross.any():
                s0 = ((X[cross, i] - Y[cross, 0]) * n[cross]).sum(-1).abs()
                s1 = ((X[cross, j] - Y[cross, 0]) * n[cross]).sum(-1).abs()
                total = total + (torch.minimum(s0, s1) + margin).sum()
    return total / len(f)


def _face_cell_grid(v: torch.Tensor, f: torch.Tensor, cell: float):
    """Uniform grid with every face registered in each cell its bounding box overlaps: (origin, dims, sorted keys, face ids)."""
    tri = v[f]
    origin = tri.reshape(-1, 3).min(0).values - 2 * cell
    lo = torch.floor((tri.min(1).values - origin) / cell).to(torch.int64)
    hi = torch.floor((tri.max(1).values - origin) / cell).to(torch.int64)
    dims = hi.max(0).values + 4
    span = hi - lo + 1
    n = span.prod(1)
    fid = torch.repeat_interleave(torch.arange(len(f), device=v.device), n)
    k = torch.arange(int(n.sum()), device=v.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    sy, sz = span[fid, 1], span[fid, 2]
    c = lo[fid] + torch.stack([k // (sy * sz), (k // sz) % sy, k % sz], 1)
    key = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    order = torch.argsort(key)
    return origin, dims, key[order], fid[order]


@torch.no_grad()
def ray_gaps(x: torch.Tensor, d: torch.Tensor, v: torch.Tensor, f: torch.Tensor, max_dist: float = 4.0,
             skip_faces: torch.Tensor | None = None, cell: float = 1.0, step: float = 0.125, chunk: int = 32768,
             orient: torch.Tensor | None = None) -> torch.Tensor:
    """Distance from each point x_i along its unit direction d_i to the first face of the mesh (v, f), capped at max_dist.

    Faces listed in ``skip_faces`` (N, K) for point i (e.g. the faces around vertex i itself) are ignored. With
    ``orient`` (N, 3) only faces whose normal points the same way as orient_i count (e.g. the reference boundary
    of the same bank as the vertex, not the facing bank across a sulcus). Every face is
    registered in each ``cell``-sized grid cell its bounding box overlaps; a ray is sampled every eighth of a cell and only
    the faces registered in the cells it passes through are tested exactly (Moller-Trumbore), ~50 per ray.
    """
    x, d, v = x.float(), d.float(), v.float()
    tri = v[f]
    origin, dims, skey, sfid = _face_cell_grid(v, f, cell)
    ts = torch.arange(0.0, max_dist + step * cell, step * cell, device=x.device)
    out = torch.full((len(x),), float(max_dist), device=x.device)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    for s in range(0, len(x), chunk):
        xi, di = x[s:s + chunk], d[s:s + chunk]
        n = len(xi)
        c = torch.floor((xi[:, None, :] + ts[None, :, None] * di[:, None, :] - origin) / cell).to(torch.int64)
        keys = (c[..., 0] * dims[1] + c[..., 1]) * dims[2] + c[..., 2]          # (n, S), consecutive repeats along a ray
        new = torch.ones_like(keys, dtype=torch.bool)
        new[:, 1:] = keys[:, 1:] != keys[:, :-1]
        q = torch.arange(n, device=x.device)[:, None].expand_as(keys)[new]
        k = keys[new]
        lo = torch.searchsorted(skey, k)
        cnt = torch.searchsorted(skey, k, right=True) - lo
        tot = int(cnt.sum())
        if tot == 0:
            continue
        qi = torch.repeat_interleave(q, cnt)
        fi = sfid[torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(tot, device=x.device)]
        if skip_faces is not None:
            keep = ~(skip_faces[s:s + chunk][qi] == fi[:, None]).any(1)
            qi, fi = qi[keep], fi[keep]
        o, r = xi[qi], di[qi]
        h = torch.cross(r, e2[fi], dim=-1)
        a = (e1[fi] * h).sum(-1)
        ok = a.abs() > 1e-9
        inv = 1.0 / torch.where(ok, a, torch.ones_like(a))
        sv = o - tri[fi, 0]
        u = (sv * h).sum(-1) * inv
        qv = torch.cross(sv, e1[fi], dim=-1)
        w = (r * qv).sum(-1) * inv
        t = (e2[fi] * qv).sum(-1) * inv
        hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-4) & (t < max_dist)
        if orient is not None:
            hit = hit & ((torch.cross(e1[fi], e2[fi], dim=-1) * orient[s:s + chunk].float()[qi]).sum(-1) > 0)
        if hit.any():
            out[s:s + chunk] = out[s:s + chunk].scatter_reduce(0, qi[hit], t[hit], reduce="amin", include_self=True)
    return out


__all__ = ["intersecting_face_pairs", "penetration_loss", "ray_gaps", "segment_crosses_triangle", "self_intersecting_mask", "self_intersection_percent"]
