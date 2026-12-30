"""Template-deformation network for cortical surface reconstruction.

Overview
--------
``SurfaceNet`` deforms the smoothed fsaverage6 template (white and pial of
both hemispheres, 4 x 40,962 vertices) into a subject's cortex. It follows
the design that currently gives the best accuracy/speed trade-off in the
literature (Vox2Cortex, CorticalFlow++, CortexODE, V2C-Flow, SimCortex):
explicit mesh deformation driven by image features, integrated in small
Euler steps so the deformation stays smooth and self-intersection free.

Pipeline for one subject:

1. ``VolumeEncoder`` turns the 1 mm crop (T1 + segmentation channels) into
   a coarse multi-scale feature volume (3D U-Net on the 2 mm downsampled
   crop) and a shallow full-resolution feature volume.
2. For each of ``n_stages`` stages and ``n_steps`` Euler sub-steps, every
   vertex samples the feature volumes trilinearly at its current position,
   a small residual graph network (mean-neighbour aggregation on the fixed
   template connectivity) predicts a velocity, and the vertices move by
   ``step_size * velocity``. Pial vertices additionally see the state of the
   corresponding white vertex, giving a learned white->pial coupling.

Everything is expressed in the RAS-voxel frame of the conformed 256^3
tensor; the crop origin is the only extra quantity needed to turn vertex
positions into ``grid_sample`` coordinates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import MeshTopology, vertex_normals


SURFACE_ORDER = ("lh.white", "lh.pial", "rh.white", "rh.pial")
SURFACE_INDEX = {name: i for i, name in enumerate(SURFACE_ORDER)}


@dataclass
class SurfaceNetConfig:
    in_channels: int = 8
    crop_shape: tuple[int, int, int] = (176, 240, 160)
    unet_channels: tuple[int, ...] = (32, 64, 96, 128)
    unet_out_channels: int = 32
    fine_channels: int = 16
    hidden: int = 128
    graph_layers: int = 3
    n_stages: int = 3
    n_steps: int = 4
    step_size: float = 1.0
    max_velocity_vox: float = 3.0
    template: str = "fsaverage6_smooth"
    template_subdivisions: int = 0       # 1 => 163,842 vertices per surface (fsaverage7 topology)
    gradient_checkpointing: bool = True
    # Extra samples of the fine/raw feature volumes at x + k * normal (voxels), giving each
    # vertex a 1-D intensity profile across the boundary (local-cube context as in CortexODE).
    normal_offsets: tuple[float, ...] = ()
    # Uniform Laplacian smoothing iterations applied to each predicted velocity field
    # before the Euler update (spatially coherent deformations, fewer self-intersections).
    velocity_smoothing: int = 0
    # Number of leading stages whose velocities come from dense stationary velocity fields
    # predicted on the 2 mm grid (CorticalFlow/CoTAN style, smooth by construction) instead of
    # per-vertex graph networks; the remaining stages refine with the graph networks.
    field_stages: int = 0
    field_scale_vox: float = 4.0
    field_smoothing_sigma: float = 0.0   # Gaussian blur of the dense fields, in 2 mm cells (SimCortex/CoTAN use ~1)
    field_steps: int = 0                 # Euler sub-steps for field stages (0 => n_steps)
    # Trailing stages whose fields are predicted at 1 mm from the fine stream (sub-voxel detail without
    # per-vertex graph updates, which fold the mesh); counted within field_stages.
    fine_field_stages: int = 0
    fine_field_scale_vox: float = 2.0
    fine_field_sigma: float = 1.0        # in 1 mm voxels
    # Graph-network stages after the field stages move vertices only along their normals
    # (a bounded, smoothed normal displacement cannot fold the mesh like free 3-D moves).
    normal_refine: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "SurfaceNetConfig":
        kwargs = {k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        for key in ("crop_shape", "unet_channels"):
            if key in kwargs:
                kwargs[key] = tuple(int(v) for v in kwargs[key])
        if "normal_offsets" in kwargs:
            kwargs["normal_offsets"] = tuple(float(v) for v in kwargs["normal_offsets"])
        return cls(**kwargs)


def _norm(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), _norm(cout), nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), _norm(cout), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """Compact 3D U-Net; returns the full-resolution decoder output."""

    def __init__(self, cin: int, channels: tuple[int, ...], cout: int):
        super().__init__()
        self.enc = nn.ModuleList()
        prev = cin
        for ch in channels:
            self.enc.append(ConvBlock(prev, ch))
            prev = ch
        self.dec = nn.ModuleList()
        rev = list(channels)[::-1]
        for i in range(len(rev) - 1):
            self.dec.append(ConvBlock(rev[i] + rev[i + 1], rev[i + 1]))
        self.out = nn.Conv3d(channels[0], cout, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            if i > 0:
                x = F.max_pool3d(x, 2)
            x = block(x)
            skips.append(x)
        x = skips[-1]
        for i, block in enumerate(self.dec):
            skip = skips[-2 - i]
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.out(x)


class VolumeEncoder(nn.Module):
    """Coarse (2 mm U-Net) and fine (1 mm shallow) feature volumes."""

    def __init__(self, cfg: SurfaceNetConfig):
        super().__init__()
        self.cfg = cfg
        self.unet = UNet3D(cfg.in_channels, cfg.unet_channels, cfg.unet_out_channels)
        fc = cfg.fine_channels
        self.fine = nn.Sequential(
            nn.Conv3d(cfg.in_channels, fc, 3, padding=1, bias=False), _norm(fc), nn.GELU(),
            nn.Conv3d(fc, fc, 3, padding=1, bias=False), _norm(fc), nn.GELU(),
            nn.Conv3d(fc, fc, 3, padding=1),
        )

    @property
    def feature_channels(self) -> int:
        return self.cfg.unet_out_channels + self.cfg.fine_channels + self.cfg.in_channels

    def forward(self, volume: torch.Tensor) -> dict[str, torch.Tensor]:
        coarse_in = F.avg_pool3d(volume, 2)
        return {
            "coarse": self.unet(coarse_in),   # (1, C_u, D/2, H/2, W/2)
            "fine": self.fine(volume),        # (1, C_f, D, H, W)
            "raw": volume,                    # (1, C_in, D, H, W)
        }


def sample_volume(feat: torch.Tensor, points_crop: torch.Tensor, crop_shape) -> torch.Tensor:
    """Trilinearly sample ``feat`` (1, C, D, H, W) at crop-frame voxel coords (N, 3).

    ``points_crop`` are in 1 mm crop voxel units regardless of the feature
    volume's resolution; ``crop_shape`` is the 1 mm crop size so coarser
    volumes are handled by normalising with the crop extent.
    """
    size = torch.as_tensor(crop_shape, dtype=points_crop.dtype, device=points_crop.device)
    # align_corners=False: voxel centres at i + 0.5 map to normalised coords.
    norm = (points_crop + 0.5) / size * 2.0 - 1.0
    grid = norm[:, [2, 1, 0]].view(1, 1, 1, -1, 3)  # (x=W, y=H, z=D) ordering
    out = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, 0, 0, :].transpose(0, 1)  # (N, C)


class GraphBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
        agg = topo.neighbor_mean(h)
        return self.norm(h + self.mlp(torch.cat([h, agg], dim=-1)))


class DeformationBlock(nn.Module):
    """Predicts a per-vertex velocity from sampled features and mesh context."""

    def __init__(self, in_dim: int, hidden: int, n_layers: int, max_velocity: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.blocks = nn.ModuleList(GraphBlock(hidden) for _ in range(n_layers))
        self.out = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 3))
        self.max_velocity = float(max_velocity)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, topo: MeshTopology) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, topo)
        v = self.out(h)
        v = self.max_velocity * torch.tanh(v / self.max_velocity)
        return v, h


class SurfaceNet(nn.Module):
    def __init__(self, cfg: SurfaceNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or SurfaceNetConfig()
        self.encoder = VolumeEncoder(self.cfg)
        self.field_head = None
        self.fine_field_head = None
        n_coarse_fields = self.cfg.field_stages - self.cfg.fine_field_stages
        if n_coarse_fields > 0:
            # 6 channels per field stage: white velocity (3) and pial velocity (3), at 2 mm.
            self.field_head = nn.Sequential(
                nn.Conv3d(self.cfg.unet_out_channels, self.cfg.unet_out_channels, 3, padding=1), nn.GELU(),
                nn.Conv3d(self.cfg.unet_out_channels, 6 * n_coarse_fields, 1),
            )
            nn.init.zeros_(self.field_head[-1].weight)
            nn.init.zeros_(self.field_head[-1].bias)
        if self.cfg.fine_field_stages > 0:
            fc = self.cfg.fine_channels
            self.fine_field_head = nn.Sequential(
                nn.Conv3d(fc + self.cfg.unet_out_channels, fc, 3, padding=1), nn.GELU(),
                nn.Conv3d(fc, 6 * self.cfg.fine_field_stages, 1),
            )
            nn.init.zeros_(self.fine_field_head[-1].weight)
            nn.init.zeros_(self.fine_field_head[-1].bias)
        feat = self.encoder.feature_channels
        profile = len(self.cfg.normal_offsets) * (self.cfg.fine_channels + self.cfg.in_channels)
        # own features + normal-profile samples + normalised position + normal + surface one-hot + time scalar
        base = feat + profile + 3 + 3 + len(SURFACE_ORDER) + 1
        # Graph deformation blocks exist for every stage index but only non-field stages use them
        # (keeps stage indexing simple; unused blocks are tiny).
        self.white_blocks = nn.ModuleList(
            DeformationBlock(base, self.cfg.hidden, self.cfg.graph_layers, self.cfg.max_velocity_vox)
            for _ in range(self.cfg.n_stages)
        )
        # pial additionally sees its white partner: hidden state + offset vector + white normal
        self.pial_blocks = nn.ModuleList(
            DeformationBlock(base + self.cfg.hidden + 3 + 3, self.cfg.hidden, self.cfg.graph_layers, self.cfg.max_velocity_vox)
            for _ in range(self.cfg.n_stages)
        )

    # ------------------------------------------------------------------ #
    def encode(self, volume: torch.Tensor) -> dict[str, torch.Tensor]:
        if volume.ndim != 5:
            raise ValueError(f"Expected (B, C, D, H, W) crop, got {tuple(volume.shape)}")
        feats = self.encoder(volume)
        if self.field_head is not None:
            fields = torch.tanh(self.field_head(feats["coarse"])) * self.cfg.field_scale_vox
            if self.cfg.field_smoothing_sigma > 0:
                fields = self._blur(fields, self.cfg.field_smoothing_sigma)
            feats["fields"] = fields  # (B, 6 * n_coarse_fields, D/2, H/2, W/2)
        if self.fine_field_head is not None:
            coarse_up = F.interpolate(feats["coarse"], size=feats["fine"].shape[2:], mode="trilinear", align_corners=False)
            fine_fields = torch.tanh(self.fine_field_head(torch.cat([feats["fine"], coarse_up], dim=1))) * self.cfg.fine_field_scale_vox
            if self.cfg.fine_field_sigma > 0:
                fine_fields = self._blur(fine_fields, self.cfg.fine_field_sigma)
            feats["fine_fields"] = fine_fields  # (B, 6 * fine_field_stages, D, H, W)
        return feats

    @staticmethod
    def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Separable Gaussian blur over the spatial axes (same kernel for every channel)."""
        radius = max(1, int(round(3 * sigma)))
        t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (t / sigma) ** 2)
        k = k / k.sum()
        c = x.shape[1]
        for dim in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + dim] = k.numel()
            weight = k.view(*shape).expand(c, 1, *shape[2:]).contiguous()
            pad = [0, 0, 0, 0, 0, 0]
            pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = radius
            x = F.conv3d(F.pad(x, pad, mode="replicate"), weight, groups=c)
        return x

    def _field_velocities(self, feats, xw, xp, stage: int):
        """Sample the stage's dense white/pial velocity fields at the current vertex positions."""
        b = xw.shape[0]
        n_coarse = self.cfg.field_stages - self.cfg.fine_field_stages
        if stage < n_coarse:
            fields = feats["fields"][:, 6 * stage : 6 * stage + 6]
        else:
            k = stage - n_coarse
            fields = feats["fine_fields"][:, 6 * k : 6 * k + 6]
        flat_w, flat_p = xw.reshape(b, -1, 3), xp.reshape(b, -1, 3)
        vw = self._sample({"f": fields[:, :3]}, flat_w, keys=("f",))[0]
        vp = self._sample({"f": fields[:, 3:]}, flat_p, keys=("f",))[0]
        return vw.view_as(xw), vp.view_as(xp)

    def _topology(self, topo: MeshTopology, n_copies: int) -> MeshTopology:
        key = (id(topo), int(n_copies))
        cache = self.__dict__.setdefault("_tiled_cache", {})
        if key not in cache:
            cache[key] = topo if n_copies == 1 else topo.tiled(n_copies)
        return cache[key]

    def _sample(self, feats: dict[str, torch.Tensor], x_crop: torch.Tensor, keys=("coarse", "fine", "raw")) -> list[torch.Tensor]:
        """Sample feature volumes for a (B, M, 3) crop-frame point set -> list of (B*M, C)."""
        b, m, _ = x_crop.shape
        size = torch.as_tensor(self.cfg.crop_shape, dtype=x_crop.dtype, device=x_crop.device)
        norm = (x_crop + 0.5) / size * 2.0 - 1.0
        grid = norm[..., [2, 1, 0]].view(b, 1, 1, m, 3)
        out = []
        for key in keys:
            sampled = F.grid_sample(feats[key], grid, mode="bilinear", padding_mode="border", align_corners=False)
            out.append(sampled[:, :, 0, 0, :].permute(0, 2, 1).reshape(b * m, -1))
        return out

    def _vertex_features(self, feats, x_crop: torch.Tensor, topo: MeshTopology, surface_kind: str, t: float):
        """Per-vertex input features for ``x_crop`` of shape (B, 2, N, 3) [batch, hemi]."""
        b, n_hemi, n, _ = x_crop.shape
        flat = x_crop.reshape(b, n_hemi * n, 3)
        sampled = self._sample(feats, flat)
        size = torch.as_tensor(self.cfg.crop_shape, dtype=x_crop.dtype, device=x_crop.device)
        pos = (flat / size * 2.0 - 1.0).reshape(-1, 3)
        normals = vertex_normals(x_crop.reshape(-1, 3), topo.faces)
        if self.cfg.normal_offsets:
            # One grid_sample call for all offsets (a single gradient buffer in backward).
            n_flat = normals.reshape(b, n_hemi * n, 3)
            offs = torch.cat([flat + float(k) * n_flat for k in self.cfg.normal_offsets], dim=1)
            m = n_hemi * n
            for feat in self._sample(feats, offs, keys=("fine", "raw")):
                sampled.append(feat.reshape(b, len(self.cfg.normal_offsets), m, -1).permute(0, 2, 1, 3).reshape(b * m, -1))
        onehot = torch.zeros(b, n_hemi, n, len(SURFACE_ORDER), device=x_crop.device, dtype=x_crop.dtype)
        for h, hemi in enumerate(("lh", "rh")):
            onehot[:, h, :, SURFACE_INDEX[f"{hemi}.{surface_kind}"]] = 1.0
        tcol = torch.full((b * n_hemi * n, 1), float(t), device=x_crop.device, dtype=x_crop.dtype)
        return torch.cat(sampled + [pos, normals, onehot.reshape(-1, len(SURFACE_ORDER)), tcol], dim=-1), normals

    def _smooth_velocity(self, v: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
        for _ in range(int(self.cfg.velocity_smoothing)):
            v = 0.5 * v + 0.5 * topo.neighbor_mean(v)
        return v

    def _velocities(self, feats, xw, xp, topo, stage: int, t: float):
        fw, nw = self._vertex_features(feats, xw, topo, "white", t)
        vw, hw = self.white_blocks[stage](fw, topo)
        fp, _ = self._vertex_features(feats, xp, topo, "pial", t)
        fp = torch.cat([fp, hw, (xp - xw).reshape(-1, 3), nw], dim=-1)
        vp, _ = self.pial_blocks[stage](fp, topo)
        if self.cfg.normal_refine:
            np_ = vertex_normals(xp.reshape(-1, 3), topo.faces)
            vw = (vw * nw).sum(-1, keepdim=True) * nw
            vp = (vp * np_).sum(-1, keepdim=True) * np_
        vw, vp = self._smooth_velocity(vw, topo), self._smooth_velocity(vp, topo)
        return vw.view_as(xw), vp.view_as(xp)

    def _step(self, feats, xw, xp, topo, stage: int, t: float):
        """One Euler sub-step for all hemispheres/subjects, recomputed in backward when checkpointing."""
        if stage < self.cfg.field_stages:
            return self._field_velocities(feats, xw, xp, stage)
        if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
            def _run(xw_, xp_, coarse, fine, raw):
                return self._velocities({"coarse": coarse, "fine": fine, "raw": raw}, xw_, xp_, topo, stage, t)

            return checkpoint(_run, xw, xp, feats["coarse"], feats["fine"], feats["raw"], use_reentrant=False)
        return self._velocities(feats, xw, xp, topo, stage, t)

    def forward(
        self,
        volume: torch.Tensor,
        crop_origin: torch.Tensor,
        init_vertices: dict[str, torch.Tensor],
        topologies: dict[str, MeshTopology],
        *,
        return_trajectory: bool = True,
    ) -> dict[str, list[torch.Tensor]]:
        """Deform the placed template meshes.

        Parameters
        ----------
        volume : (B, C, D, H, W) crop(s) in RAS-voxel orientation.
        crop_origin : (3,) or (B, 3) RAS-voxel index of each crop's first voxel.
        init_vertices : ``{surface_name: (N, 3) or (B, N, 3)}`` template vertices
            already placed in the subject's RAS-voxel frame.
        topologies : ``{hemi: MeshTopology}`` (both hemispheres share fsaverage
            connectivity; ``topologies["lh"]`` is used for the stacked graph).

        Returns
        -------
        dict mapping surface name to the list of vertex tensors after every
        stage (RAS-voxel frame), shaped like the corresponding input.
        """
        feats = self.encode(volume)
        b = volume.shape[0]
        batched = init_vertices[SURFACE_ORDER[0]].ndim == 3
        origin = crop_origin.to(volume.device, volume.dtype).reshape(-1, 1, 1, 3)
        if origin.shape[0] == 1 and b > 1:
            origin = origin.expand(b, 1, 1, 3)

        def _stack(kind: str) -> torch.Tensor:
            parts = []
            for hemi in ("lh", "rh"):
                v = init_vertices[f"{hemi}.{kind}"].to(volume.device, volume.dtype)
                parts.append(v if v.ndim == 3 else v[None])
            return torch.stack(parts, dim=1) - origin  # (B, 2, N, 3)

        xw, xp = _stack("white"), _stack("pial")
        topo = self._topology(topologies["lh"], b * 2)
        trajectory: dict[str, list[torch.Tensor]] = {name: [] for name in SURFACE_ORDER}
        n_total = self.cfg.n_stages * self.cfg.n_steps
        for stage in range(self.cfg.n_stages):
            is_field = stage < self.cfg.field_stages
            n_steps = self.cfg.field_steps if (is_field and self.cfg.field_steps > 0) else self.cfg.n_steps
            dt = self.cfg.step_size / n_steps
            for step in range(n_steps):
                t = (stage * self.cfg.n_steps + step * self.cfg.n_steps / n_steps) / max(1, n_total - 1)
                vw, vp = self._step(feats, xw, xp, topo, stage, t)
                xw = xw + dt * vw
                xp = xp + dt * vp
            if return_trajectory or stage == self.cfg.n_stages - 1:
                for h, hemi in enumerate(("lh", "rh")):
                    for kind, x in (("white", xw), ("pial", xp)):
                        out = x[:, h] + origin[:, 0]
                        trajectory[f"{hemi}.{kind}"].append(out if batched else out[0])
        return trajectory


__all__ = ["SURFACE_INDEX", "SURFACE_ORDER", "SurfaceNet", "SurfaceNetConfig", "sample_volume"]
