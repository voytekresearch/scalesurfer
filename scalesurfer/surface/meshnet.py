"""Coarse-to-fine mesh deformation network on the fsaverage icosphere (TopoFit / BrainNet family).

Why this design
---------------
SurfaceNet v11 moves a smooth template with dense, smooth 3D velocity fields. Two points that
are close in space get almost the same velocity, so a field blurred at ~2 mm cannot separate the
two banks of a narrow sulcus, and a separately deformed pial template has to be pushed
centimetres into sulci from outside. TopoFit (Hoopes et al. 2022) and BrainNet (Nielsen et al.
2026) instead move every *vertex* with a graph network on the mesh, growing the mesh from a
coarse icosphere to full resolution, and grow the pial surface outward from the predicted white
surface. This module re-implements that family (our own code; BrainNet is GPL-3.0) on fsaverage's
nested icosphere, so every level keeps exact fsaverage correspondence (DK labels for free).

Pipeline for one subject
------------------------
1. ``VolumeUNet``: 1 mm 3D U-Net on the crop (T1 + optional segmentation channels); the four
   decoder maps (8, 4, 2, 1 mm) are all returned.
2. White surface: start from the placed template at ico ``start_order``; at every order run
   ``white_steps`` Euler steps where each vertex samples all decoder maps at its position (each
   map with its own correct grid alignment) and a per-order graph U-Net on the icosphere
   hierarchy predicts its velocity (and log-uncertainty); then midpoint-subdivide to the next
   order, up to ``out_order``.
3. Pial surface: start from the final white surface and integrate ``pial_steps`` Euler steps of
   a pointwise velocity predicted from the sampled features (``pial_mode="pointwise"``, BrainNet),
   or from features + the paired white normal + the current white->pial offset
   (``pial_mode="normal"``).

Coordinates are 1 mm crop-voxel indices (x, y, z) of the RAS-voxel crop, as in ``model.py``.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import MeshTopology, vertex_normals
from .icosphere import IcoHierarchy


@dataclass
class MeshNetConfig:
    in_channels: int = 8
    crop_shape: tuple[int, int, int] = (176, 240, 160)
    enc_channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    dec_channels: tuple[int, ...] = ()   # decoder widths, coarsest first (default: mirror the encoder)
    convs_per_level: int = 1
    n_feature_maps: int = 4              # decoder maps sampled per vertex, finest last
    graph_channels: int = 96
    graph_depth: int = 4
    start_order: int = 1                 # ico-1 = 42 vertices
    out_order: int = 7                   # current output order (curriculum raises it to max_order)
    max_order: int = 7                   # ico-7 = 163,842 vertices (fsaverage)
    white_steps: int = 2                 # Euler steps per order below max_order
    final_white_steps: int = 1           # Euler steps at max_order
    pial_steps: int = 10
    pial_hidden: int = 32
    pial_mode: str = "pointwise"         # "pointwise" (BrainNet) | "normal" (+ white normal, offset) | "profile" (+ features along the white normal)
    profile_offsets: tuple[float, ...] = (-1.0, 1.0, 2.0, 3.0, 4.0)  # mm along the white normal, "profile" mode
    graph_geometry: bool = False         # feed vertex position (crop-normalised) and normal to the white graph nets
    sigma: str = "normal"                # "none" | "normal" (1 log-sigma per vertex) | "axis" (3, BrainNet)
    feature_align: bool = True           # False reproduces BrainNet's misaligned coarse-map sampling
    gradient_checkpointing: bool = True
    ckpt_min_order: int = 0              # white steps at ico orders below this are not checkpointed (memory is small there)
    ckpt_pial: bool = True               # checkpoint the pial steps
    ckpt_refine: bool = True             # checkpoint the column refiners
    placement: str = "extent"            # template affine: "extent" (bounding box, no rotation) | "centroids" (label-centroid affine, placement.py)
    # column refinement (ColumnRefiner): after white and pial, every vertex may move only along its own normal; the
    # offset is a soft-argmax over `refine_bins` candidate positions in [-refine_range, +refine_range] mm, scored from
    # the image/feature profile sampled along that normal, with white and pial columns of one vertex scored together
    refine_steps: int = 0                # 0 = off
    refine_range: float = 2.0
    refine_ranges: tuple[float, ...] = ()  # per-step search half-width (mm), e.g. (2.0, 1.0): a narrower, finer second pass
    refine_bins: int = 17
    refine_channels: int = 64
    refine_depth: int = 4
    refine_extra_channels: int = 0       # >0: a second, wider graph U-Net per refiner whose logits are added (zero-initialised head:
                                         # a checkpoint without it loads unchanged; capacity added where fine placement is decided)
    soft_seg: bool = False               # read the volume model's grouped probabilities (soft_seg.pt, scripts/training/build_soft_seg_cache.py) as
                                         # the segmentation channels instead of one-hot argmax labels: they keep its sub-voxel boundary
                                         # (0.5 crossing 0.159 mm from FreeSurfer 8's white surface vs 0.197 for the argmax) and its
                                         # uncertainty. Same channel count, so a one-hot model loads unchanged
    refine_collision_input: bool = False  # tell each column whether its faces currently cross another face (exact test, no grad)
    refine_gap_bound: float = 0.0        # >0: a column may move at most this fraction of the distance to the facing wall of its own
                                         # surface (ray cast along +-direction); 0.5 = "half-gap": two facing walls can at most meet
    refine_rollback_iters: int = 0       # inference: halve the refiner's offset of vertices on intersecting faces, this many rounds
                                         # (each vertex only retreats along its own column toward the base surface)
    refine_mode: str = "normals"         # "normals": white and pial each slide along their own normal |
                                         # "column": both on the white->pial line; white offset + thickness change, pial outside white by construction
    n_versions: int = 0                  # >0: FreeSurfer-version token (0 = FreeSurfer 8, the default at inference): conditional instance
                                         # norm (a learned scale and shift per version after every graph block's norm, zero-initialised) in the
                                         # white graph nets and column refiners, and a learned input offset in the pointwise pial head. Mixed-
                                         # version data can then teach the shared anatomy while each version keeps its own placement style
    version_min_order: int = 7           # white graph nets below this order get no version token: versions differ in where a boundary is
                                         # placed (sub-mm, along the normal), not in which fold goes where; tokens at the coarse orders also
                                         # move the whole mesh (0.005 there shifted vertices 0.25 mm)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "MeshNetConfig":
        kwargs = {k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        for key in ("crop_shape", "enc_channels", "dec_channels", "profile_offsets", "refine_ranges"):
            if key in kwargs:
                kwargs[key] = tuple((float(v) if key in ("profile_offsets", "refine_ranges") else int(v)) for v in kwargs[key])
        return cls(**kwargs)

    @property
    def sigma_channels(self) -> int:
        return {"none": 0, "normal": 1, "axis": 3}[self.sigma]

    def range_at(self, k: int) -> float:
        return float(self.refine_ranges[k]) if k < len(self.refine_ranges) else float(self.refine_range)

    def steps_at(self, order: int) -> int:
        return self.final_white_steps if order >= self.max_order else self.white_steps


# --------------------------------------------------------------------------- volume
class _ConvNormAct(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(nn.Conv3d(cin, cout, 3, padding=1), nn.InstanceNorm3d(cout), nn.PReLU(cout))


class VolumeUNet(nn.Module):
    """1 mm 3D U-Net returning every decoder level (coarsest first)."""

    def __init__(self, cin: int, channels: tuple[int, ...], convs: int = 1, dec_channels: tuple[int, ...] = ()):
        super().__init__()
        self.enc = nn.ModuleList()
        prev = cin
        for ch in channels:
            self.enc.append(nn.Sequential(*[_ConvNormAct(prev if i == 0 else ch, ch) for i in range(convs)]))
            prev = ch
        self.dec = nn.ModuleList()
        rev = list(channels)[::-1]
        dec = list(dec_channels) if dec_channels else rev[1:]
        if len(dec) != len(rev) - 1:
            raise ValueError(f"need {len(rev) - 1} decoder widths, got {dec}")
        prev = rev[0]
        for i, out in enumerate(dec):
            cin_ = prev + rev[i + 1]
            self.dec.append(nn.Sequential(*[_ConvNormAct(cin_ if j == 0 else out, out) for j in range(convs)]))
            prev = out
        self.out_channels = dec

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = []
        for i, block in enumerate(self.enc):
            if i > 0:
                x = F.max_pool3d(x, 2)
            x = block(x)
            skips.append(x)
        outs = []
        for i, block in enumerate(self.dec):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skips[-2 - i]], dim=1))
            outs.append(x)
        return outs


def sample_maps(maps: list[torch.Tensor], points: torch.Tensor, crop_shape, align: bool = True) -> torch.Tensor:
    """Trilinearly sample every map at crop-voxel points (B, N, 3) -> (B, N, sum C).

    Each map covers the whole crop, so normalising by the 1 mm crop extent with
    ``align_corners=False`` puts a coarse cell's centre exactly where its fine voxels' centre is
    (BrainNet normalises every map with the finest map's grid and ``align_corners=True``, which
    shifts 4/8 mm features by up to ~1.5/3.5 mm towards the crop centre).
    """
    b, n, _ = points.shape
    size = torch.as_tensor(crop_shape, dtype=points.dtype, device=points.device)
    if align:
        grid = ((points + 0.5) / size * 2.0 - 1.0)[..., [2, 1, 0]].view(b, 1, 1, n, 3)
    else:  # BrainNet: finest-grid normalisation with align_corners=True applied to every map
        grid = (points / (size - 1.0) * 2.0 - 1.0)[..., [2, 1, 0]].view(b, 1, 1, n, 3)
    out = [F.grid_sample(m.to(points.dtype), grid, mode="bilinear", padding_mode="border", align_corners=not align)[:, :, 0, 0, :] for m in maps]
    return torch.cat(out, dim=1).transpose(1, 2)


# --------------------------------------------------------------------------- mesh
def _neighbor_mean(x: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    """(B, V, C) -> mean over 1-ring neighbours."""
    xt = x.transpose(0, 1)
    out = torch.zeros_like(xt).index_add_(0, topo.neighbor_src, xt[topo.neighbor_dst])
    return (out / topo.degree.to(x.dtype)[:, None, None]).transpose(0, 1)


class EdgeConv(nn.Module):
    """out_i = W0 x_i + W1 (mean_{j in N(i)} x_j - x_i): an isotropic 1-ring filter."""

    def __init__(self, cin: int, cout: int, bias: bool = True):
        super().__init__()
        self.self_lin = nn.Linear(cin, cout, bias=bias)
        self.nbr_lin = nn.Linear(cin, cout, bias=False)

    def forward(self, x: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
        return self.self_lin(x) + self.nbr_lin(_neighbor_mean(x, topo) - x)


class _GraphBlock(nn.Module):
    """EdgeConv -> instance norm over the vertices of each mesh -> PReLU.

    With ``n_versions`` the norm is conditional (Dumoulin et al. 2017, one style per FreeSurfer version): x * (1 + g_v) + b_v
    after the norm, zero-initialised. A constant added to the block's input would be removed by the norm over vertices.
    """

    def __init__(self, cin: int, cout: int, n_versions: int = 0):
        super().__init__()
        self.conv = EdgeConv(cin, cout)
        self.act = nn.PReLU(cout)
        if n_versions:
            self.version_film = nn.Embedding(n_versions, 2 * cout)
            nn.init.zeros_(self.version_film.weight)

    def forward(self, x: torch.Tensor, topo: MeshTopology, version: int = 0) -> torch.Tensor:
        x = self.conv(x, topo)
        x = F.instance_norm(x.transpose(1, 2)).transpose(1, 2)
        if hasattr(self, "version_film"):
            g, b = self.version_film.weight[version].chunk(2)
            x = x * (1 + g) + b
        return self.act(x.transpose(1, 2)).transpose(1, 2)


class GraphUNet(nn.Module):
    """U-Net over icosphere orders ``order, order-1, ...`` with a zero-initialised velocity head."""

    def __init__(self, cin: int, order: int, channels: int, depth: int, cout: int, n_versions: int = 0):
        super().__init__()
        self.order = order
        self.depth = max(1, min(depth, order + 1))
        self.enc = nn.ModuleList(_GraphBlock(cin if i == 0 else channels, channels, n_versions) for i in range(self.depth))
        self.dec = nn.ModuleList(_GraphBlock(2 * channels, channels, n_versions) for _ in range(self.depth - 1))
        self.head = EdgeConv(channels, cout, bias=False)
        nn.init.zeros_(self.head.self_lin.weight)
        nn.init.zeros_(self.head.nbr_lin.weight)

    def forward(self, x: torch.Tensor, ico: IcoHierarchy, version: int = 0) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.enc):
            k = self.order - i
            if i > 0:
                x = _pool(x, ico, k)
            x = block(x, ico.topologies[k], version)
            skips.append(x)
        for i, block in enumerate(self.dec):
            k = self.order - self.depth + 2 + i
            x = _unpool(x, ico, k - 1)
            x = block(torch.cat([x, skips[self.depth - 2 - i]], dim=-1), ico.topologies[k], version)
        return self.head(x, ico.topologies[self.order])


def _pool(x: torch.Tensor, ico: IcoHierarchy, order: int) -> torch.Tensor:
    """(B, V_{order+1}, C) -> (B, V_order, C)."""
    b, v, c = x.shape
    flat = x.transpose(0, 1).reshape(v, b * c)
    return ico.pool(flat, order).reshape(-1, b, c).transpose(0, 1)


def _unpool(x: torch.Tensor, ico: IcoHierarchy, order: int) -> torch.Tensor:
    b, v, c = x.shape
    flat = x.transpose(0, 1).reshape(v, b * c)
    return ico.unpool(flat, order).reshape(-1, b, c).transpose(0, 1)


class PialHead(nn.Module):
    def __init__(self, cin: int, hidden: int, cout: int):
        super().__init__()
        self.inp = nn.Linear(cin, hidden)
        self.act = nn.PReLU(hidden)
        self.out = nn.Linear(hidden, cout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.inp(x).transpose(1, 2)).transpose(1, 2)
        return self.out(h)


def _column_direction(w: torch.Tensor, p: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Unit white->pial direction per vertex (the cortical column); the white normal where white and pial coincide."""
    d = p - w
    t0 = d.norm(dim=-1, keepdim=True)
    return torch.where(t0 > 0.1, d / t0.clamp_min(1e-6), vertex_normals(w, faces))


def _crossing_vertices(x: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """(V,) float: 1 for vertices of faces that intersect another face of the same surface."""
    from .collisions import self_intersecting_mask

    out = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    out[faces[self_intersecting_mask(x, faces)].reshape(-1)] = 1.0
    return out


class ColumnRefiner(nn.Module):
    """One 1-D boundary search along the vertex normals of the white and pial surfaces ("columns").

    The remaining error of the mesh network is almost entirely along the surface normal (moving each vertex along
    its own normal by the right amount removes ~70 % of the validation ASSD), i.e. one unknown per vertex. Each
    column samples the input volume and the 1 mm feature map at ``bins`` points along the normal (sub-voxel
    spacing, the cue FreeSurfer's own surface placement searches), a 1-D conv encodes the profile, a graph U-Net
    on the mesh couples neighbouring columns and the white/pial columns of the same vertex, and the head scores
    every candidate offset. The offset is the soft-argmax of those scores, so it is bounded by ``range`` and starts
    at exactly 0 (zero-initialised head, symmetric candidates): a new refiner leaves the surfaces unchanged.
    """

    def __init__(self, prof_channels: int, ctx_channels: int, bins: int, rng: float, channels: int, depth: int, order: int,
                 collision_input: bool = False, n_versions: int = 0, extra_channels: int = 0):
        super().__init__()
        self.register_buffer("offsets", torch.linspace(-rng, rng, bins), persistent=False)
        c1 = 32
        self.col = nn.Sequential(nn.Conv1d(prof_channels, c1, 3, padding=1), nn.PReLU(c1), nn.Conv1d(c1, c1, 3, padding=1), nn.PReLU(c1))
        self.col_lin = nn.Linear(c1 * bins, channels)
        self.ctx_lin = nn.Linear(ctx_channels, channels)
        self.act = nn.PReLU(channels)
        self.graph = GraphUNet(2 * channels + 2, order, channels, depth, 2 * bins, n_versions)
        if extra_channels:  # parallel, wider coupling network; its head starts at zero, so the refiner's output is unchanged at first
            self.graph_x = GraphUNet(2 * channels + 2, order, extra_channels, depth, 2 * bins, n_versions)
        if collision_input:  # zero-initialised: a refiner trained without it loads and behaves the same at first
            self.coll_lin = nn.Linear(2, 2 * channels)
            nn.init.zeros_(self.coll_lin.weight)
            nn.init.zeros_(self.coll_lin.bias)

    def embed(self, prof: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """prof (H, V, K, C), ctx (H, V, Cc) -> (H, V, channels)."""
        h, v, k, c = prof.shape
        e = self.col(prof.reshape(h * v, k, c).transpose(1, 2)).reshape(h, v, -1)
        e = self.col_lin(e) + self.ctx_lin(ctx)
        return self.act(e.transpose(1, 2)).transpose(1, 2)

    def forward(self, emb_w, emb_p, geom, ico, collision=None, version: int = 0):
        emb = torch.cat([emb_w, emb_p], dim=-1)
        if collision is not None and hasattr(self, "coll_lin"):
            emb = emb + self.coll_lin(collision)
        inp = torch.cat([emb, geom], dim=-1)
        logits = self.graph(inp, ico, version)
        if hasattr(self, "graph_x"):
            logits = logits + self.graph_x(inp, ico, version)
        k = self.offsets.numel()
        lw, lp = logits[..., :k].log_softmax(-1), logits[..., k:].log_softmax(-1)
        pw, pp = lw.exp(), lp.exp()
        t = self.offsets.to(pw.dtype)
        ow, op = pw @ t, pp @ t
        sw = (pw @ t.pow(2) - ow.pow(2)).clamp_min(0).sqrt()
        sp = (pp @ t.pow(2) - op.pow(2)).clamp_min(0).sqrt()
        return ow, op, sw, sp, lw, lp


class MeshNet(nn.Module):
    def __init__(self, cfg: MeshNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or MeshNetConfig()
        self.freeze_base = False  # set by the trainer: base network under no_grad, only the refiner learns
        self.collect_columns = False  # set by the trainer: keep each column pass's log-probabilities for direct supervision
        self.version_index = 0  # FreeSurfer-version token of the current forward pass (n_versions > 0); 0 = FreeSurfer 8
        c = self.cfg
        self.unet = VolumeUNet(c.in_channels, c.enc_channels, c.convs_per_level, c.dec_channels)
        self.feat_channels = sum(self.unet.out_channels[-c.n_feature_maps:])
        out = 3 + c.sigma_channels
        g_in = self.feat_channels + (6 if c.graph_geometry else 0)
        self.white = nn.ModuleDict({str(k): GraphUNet(g_in, k, c.graph_channels, c.graph_depth, out, c.n_versions if k >= c.version_min_order else 0)
                                    for k in range(c.start_order, c.max_order + 1)})
        fine = self.unet.out_channels[-1]
        pial_in = self.feat_channels + {"pointwise": 0, "normal": 6, "profile": 6 + fine * len(c.profile_offsets)}[c.pial_mode]
        self.pial = PialHead(pial_in, c.pial_hidden, out)
        if c.n_versions:  # the pial head is pointwise (no norm): an input offset per version, zero-initialised
            self.version_pial = nn.Embedding(c.n_versions, pial_in)
            nn.init.zeros_(self.version_pial.weight)
        self.refiners = nn.ModuleList(
            ColumnRefiner(c.in_channels + fine, self.feat_channels, c.refine_bins, c.range_at(k), c.refine_channels, c.refine_depth, c.max_order,
                          c.refine_collision_input, c.n_versions, c.refine_extra_channels)
            for k in range(c.refine_steps))

    def base_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("refiners.")]

    def _column_inputs(self, maps, volume, x, faces, n=None, k=0):
        """Normals (or the given directions), profile (volume + finest map along them) and context features at the vertices."""
        c = self.cfg
        h = x.shape[0]
        if n is None:
            n = torch.stack([vertex_normals(x[i], faces) for i in range(h)])
        t = self.refiners[k].offsets.to(x.dtype)
        pts = (x[:, :, None, :] + t[None, None, :, None] * n[:, :, None, :]).reshape(h, -1, 3)
        prof = sample_maps([volume, maps[-1]], pts, c.crop_shape, c.feature_align).reshape(h, x.shape[1], t.numel(), -1)
        return n, prof, self._features(maps, x)

    @torch.no_grad()
    def _remaining_gaps(self, gaps0, dirs0, dw, dp):
        """Gaps left after earlier passes moved the surfaces by dw / dp (measured along the first pass's directions),
        expressed so that the clamp b * gap leaves exactly the unused part of the b * gap0 budget."""
        b = self.cfg.refine_gap_bound
        sw = (dw * dirs0[0]).sum(-1)
        sp = (dp * dirs0[1]).sum(-1)
        rem = torch.stack([b * gaps0[..., 0] - sw, b * gaps0[..., 1] + sw, b * gaps0[..., 2] - sp, b * gaps0[..., 3] + sp], -1)
        return rem.clamp_min(0.0) / b

    def _column_gaps(self, w, p, ico, order, k=0, total=False):
        """(H, V, 4) distances to the facing wall of the same surface along each vertex's direction of motion, ahead and
        behind: white ahead, white behind, pial ahead, pial behind. Directions are the vertex normals ("normals" mode) or
        the white->pial column ("column" mode, both surfaces)."""
        from .collisions import ray_gaps

        faces, vf = ico.faces(order), ico.topologies[order].vertex_faces
        reach = sum(self.cfg.range_at(j) for j in range(self.cfg.refine_steps)) if total else self.cfg.range_at(k)
        cap = (2 if self.cfg.refine_mode == "column" else 1) * reach / self.cfg.refine_gap_bound
        out, dirs_w, dirs_p = [], [], []
        for i in range(w.shape[0]):
            wi, pi = w[i].detach(), p[i].detach()
            if self.cfg.refine_mode == "column":
                dirs = [_column_direction(wi, pi, faces)] * 2
            else:
                dirs = [vertex_normals(wi, faces), vertex_normals(pi, faces)]
            g = []
            for x, n in zip((wi, pi), dirs):
                g += [ray_gaps(x, n, x, faces, max_dist=cap, skip_faces=vf), ray_gaps(x, -n, x, faces, max_dist=cap, skip_faces=vf)]
            out.append(torch.stack(g, -1))
            dirs_w.append(dirs[0])
            dirs_p.append(dirs[1])
        if total:
            return torch.stack(out), (torch.stack(dirs_w), torch.stack(dirs_p))
        return torch.stack(out)

    @torch.no_grad()
    def _crossings(self, w, p, ico, order):
        """(H, V, 2) 1 where a white / pial vertex belongs to a face that intersects another face of its surface."""
        faces = ico.faces(order)
        return torch.stack([torch.stack([_crossing_vertices(x[i].detach(), faces) for x in (w, p)], -1) for i in range(w.shape[0])])

    def _refine_ckpt(self, w, p, *maps_and_volume, ico, order, k, gaps=None, coll=None, free=None):
        maps, volume = list(maps_and_volume[:-1]), maps_and_volume[-1]
        faces = ico.faces(order)
        ref = self.refiners[k]
        d = p - w
        if self.cfg.refine_mode == "column":
            # the cortical column: the line through white vertex i and its pial vertex (the white normal where they coincide)
            nrm = torch.stack([vertex_normals(w[i], faces) for i in range(w.shape[0])])
            t0 = d.norm(dim=-1, keepdim=True)
            u = torch.stack([_column_direction(w[i], p[i], faces) for i in range(w.shape[0])])
            nw, prof_w, ctx_w = self._column_inputs(maps, volume, w, faces, u, k)
            _, prof_p, ctx_p = self._column_inputs(maps, volume, p, faces, u, k)
            geom = torch.stack([t0[..., 0], (u * nrm).sum(-1)], dim=-1)
        else:
            nw, prof_w, ctx_w = self._column_inputs(maps, volume, w, faces, k=k)
            np_, prof_p, ctx_p = self._column_inputs(maps, volume, p, faces, k=k)
            geom = torch.stack([d.norm(dim=-1), (d * nw).sum(-1)], dim=-1)
        ow, op, sw, sp, lw, lp = ref(ref.embed(prof_w, ctx_w), ref.embed(prof_p, ctx_p), geom, ico, coll if self.cfg.refine_collision_input else None,
                                     self.version_index)
        if gaps is not None and self.cfg.refine_mode != "column":
            # half-gap rule: a column moves at most a fraction b of the way to the facing wall, in either direction; vertices
            # that already cross a wall are left free (the wall they crossed is right behind them and would pin them)
            b = self.cfg.refine_gap_bound
            free = coll if free is None else free
            free_w, free_p = free[..., 0] > 0, free[..., 1] > 0
            ow = torch.where(free_w, ow, torch.minimum(torch.maximum(ow, -b * gaps[..., 1]), b * gaps[..., 0]))
            op = torch.where(free_p, op, torch.minimum(torch.maximum(op, -b * gaps[..., 3]), b * gaps[..., 2]))
        if self.cfg.refine_mode == "column":
            # white slides by ow along the column; thickness changes by op and cannot go below 0
            if gaps is not None:  # the white moves by ow, the pial by ow + thickness change: bound both by their gaps
                b = self.cfg.refine_gap_bound
                fr = coll if free is None else free
                ow = torch.where(fr[..., 0] > 0, ow, torch.minimum(torch.maximum(ow, -b * gaps[..., 1]), b * gaps[..., 0]))
                mp = torch.where(fr[..., 1] > 0, ow + op, torch.minimum(torch.maximum(ow + op, -b * gaps[..., 3]), b * gaps[..., 2]))
                op = mp - ow
            w2 = w + ow[..., None] * u
            return w2, w2 + (t0 + op[..., None]).clamp_min(0.0) * u, torch.stack([sw, sp], -1), lw, lp, u, u
        return w + ow[..., None] * nw, p + op[..., None] * np_, torch.stack([sw, sp], -1), lw, lp, nw, np_

    # ------------------------------------------------------------------
    def encode(self, volume: torch.Tensor) -> list[torch.Tensor]:
        return self.unet(volume)[-self.cfg.n_feature_maps:]

    def _features(self, maps, x):
        return sample_maps(maps, x, self.cfg.crop_shape, self.cfg.feature_align)

    def _white_step(self, maps, x, ico, order):
        f = self._features(maps, x)
        if self.cfg.graph_geometry:
            size = torch.as_tensor(self.cfg.crop_shape, dtype=x.dtype, device=x.device)
            faces = ico.faces(order)
            n = torch.stack([vertex_normals(x[i], faces) for i in range(x.shape[0])])
            f = torch.cat([f, x / size * 2.0 - 1.0, n], dim=-1)
        return self.white[str(order)](f, ico, self.version_index)

    def _pial_step(self, maps, p, extra):
        f = self._features(maps, p)
        if extra is not None:
            f = torch.cat([f, extra[0], p - extra[1]] + ([extra[2]] if len(extra) > 2 else []), dim=-1)
        if self.cfg.n_versions:
            f = f + self.version_pial.weight[self.version_index]
        return self.pial(f)

    def _white_ckpt(self, x, *maps, ico, order):
        return self._white_step(list(maps), x, ico, order)

    def _pial_ckpt(self, p, *maps, extra):
        return self._pial_step(list(maps), p, extra)

    def _maybe_ckpt(self, fn, *args, use: bool = True):
        if use and self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, volume: torch.Tensor, start_vertices: torch.Tensor, ico: IcoHierarchy, out_order: int | None = None,
                amp: bool = False, version: int | None = None) -> dict[str, torch.Tensor]:
        """Deform placed templates.

        volume : (1, C, D, H, W) crop; start_vertices : (H, V_start, 3) crop-voxel coordinates of
        the placed ico-``start_order`` template, one row per hemisphere (lh, rh).
        Returns ``white``/``pial`` (H, V_out, 3) and, when sigma is enabled, ``white_sigma``/
        ``pial_sigma`` (H, V_out, s) as sigma (mm), plus the white surface after every order in
        ``white_orders``. With column refinement at the finest order, ``white``/``pial`` are the refined
        surfaces, ``white_base``/``pial_base`` the mesh network's, and ``column_sigma`` (H, V, 2) the spread
        (mm) of the white/pial offset distributions. ``version`` selects the FreeSurfer-version token (n_versions > 0;
        default 0 = FreeSurfer 8).
        """
        c = self.cfg
        out_order = int(out_order if out_order is not None else c.out_order)
        self.version_index = int(version or 0)
        if c.n_versions and not 0 <= self.version_index < c.n_versions:
            raise ValueError(f"version token {self.version_index} outside 0..{c.n_versions - 1}")
        with torch.no_grad() if self.freeze_base else nullcontext():
            result, maps32 = self._base_forward(volume, start_vertices, ico, out_order, amp)
        if c.refine_steps and out_order == c.max_order:
            w, p = result["white"], result["pial"]
            result["white_base"], result["pial_base"] = w, p
            vol = volume.float().expand(w.shape[0], -1, -1, -1, -1)
            gaps0 = dirs0 = free = None
            for k in range(c.refine_steps):
                # geometry inputs that need no gradient are computed once, outside the checkpointed step
                coll = self._crossings(w, p, ico, out_order) if (c.refine_collision_input or c.refine_gap_bound > 0) else None
                if k == 0:
                    free = coll  # only vertices already crossing on the mesh network's surfaces are exempt from the clamp
                gaps = None
                if c.refine_gap_bound > 0:
                    if k == 0:
                        # gaps are measured once, on the mesh network's surfaces: the clamp is a budget for all passes together
                        # (per-pass gaps would let two passes cover 0.35 + 0.65 * 0.35 = 58 % of a gap)
                        gaps0, dirs0 = self._column_gaps(w, p, ico, out_order, total=True)
                        gaps = gaps0
                    else:
                        gaps = self._remaining_gaps(gaps0, dirs0, w - result["white_base"], p - result["pial_base"])
                w_in, p_in = w, p
                w, p, s, lw, lp, nw, np_ = self._maybe_ckpt(partial(self._refine_ckpt, ico=ico, order=out_order, k=k, gaps=gaps, coll=coll, free=free), w, p, *maps32, vol, use=self.cfg.ckpt_refine)
                if self.collect_columns:  # per-pass column distributions for direct supervision (trainer: w_col_ce)
                    result.setdefault("columns", []).append(dict(white=w_in.detach(), pial=p_in.detach(), n_white=nw.detach(), n_pial=np_.detach(),
                                                                 logp_white=lw, logp_pial=lp, offsets=self.refiners[k].offsets))
            if c.refine_rollback_iters and not torch.is_grad_enabled():
                w = self._rollback(result["white_base"], w, ico, out_order)
                p = self._rollback(result["pial_base"], p, ico, out_order)
            result["white"], result["pial"], result["column_sigma"] = w, p, s
        return result

    @torch.no_grad()
    def _rollback(self, base, x, ico, order):
        """Undo the refinement where it made faces intersect: halve those vertices' offsets, a few rounds."""
        from .collisions import self_intersecting_mask

        faces = ico.faces(order)
        out = []
        for i in range(x.shape[0]):
            alpha = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
            d = x[i] - base[i]
            for _ in range(self.cfg.refine_rollback_iters):
                hit = self_intersecting_mask(base[i] + alpha[:, None] * d, faces)
                if not hit.any():
                    break
                v = torch.unique(faces[hit].reshape(-1))
                alpha[v] *= 0.5
            out.append(base[i] + alpha[:, None] * d)
        return torch.stack(out)

    def _base_forward(self, volume, start_vertices, ico, out_order, amp):
        c = self.cfg
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(amp) and volume.is_cuda):
            maps = self.encode(volume)  # the mesh side always runs in fp32
        h = start_vertices.shape[0]
        maps = [m.expand(h, -1, -1, -1, -1) if m.shape[0] == 1 else m for m in maps]
        maps32 = [m.float() for m in maps]
        x = start_vertices.float()
        s = x.new_zeros(h, x.shape[1], c.sigma_channels)
        per_order = []
        for order in range(c.start_order, out_order + 1):
            steps = c.steps_at(order)
            for _ in range(steps):
                out = self._maybe_ckpt(partial(self._white_ckpt, ico=ico, order=order), x, *maps32, use=order >= self.cfg.ckpt_min_order)
                x = x + out[..., :3] / steps
                if c.sigma_channels:
                    s = s + out[..., 3:] / steps
            per_order.append(x)
            if order < out_order:
                x = ico.subdivide(x, order)
                s = ico.subdivide(s, order) if c.sigma_channels else x.new_zeros(h, x.shape[1], 0)
        white, white_s = x, s
        extra = None
        if c.pial_mode in ("normal", "profile"):
            faces = ico.faces(out_order)
            n = torch.stack([vertex_normals(white[i], faces) for i in range(h)])
            extra = (n, white)
            if c.pial_mode == "profile":
                # finest (1 mm) features sampled once along the white normal: an intensity/feature
                # profile across the cortical ribbon, the cue FreeSurfer itself uses to place the pial
                offs = torch.cat([white + float(k) * n for k in c.profile_offsets], dim=1)
                prof = sample_maps(maps32[-1:], offs, c.crop_shape, c.feature_align)
                prof = prof.reshape(h, len(c.profile_offsets), -1, prof.shape[-1]).permute(0, 2, 1, 3).reshape(h, white.shape[1], -1)
                extra = (n, white, prof)
        p, ps = white, white_s
        for _ in range(c.pial_steps):
            out = self._maybe_ckpt(partial(self._pial_ckpt, extra=extra), p, *maps32, use=self.cfg.ckpt_pial)
            p = p + out[..., :3] / c.pial_steps
            if c.sigma_channels:
                ps = ps + out[..., 3:] / c.pial_steps
        result = {"white": white, "pial": p, "white_orders": per_order}
        if c.sigma_channels:
            result["white_sigma"] = white_s.exp()
            result["pial_sigma"] = ps.exp()
        return result, maps32


__all__ = ["ColumnRefiner", "EdgeConv", "GraphUNet", "MeshNet", "MeshNetConfig", "VolumeUNet", "sample_maps"]
