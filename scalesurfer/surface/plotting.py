"""Plot reconstructed cortical surfaces: shaded 3-D views and T1 slices with surface outlines.

Used by :meth:`scalesurfer.ScaleSurfer.plot_surfaces`; works on any FreeSurfer subject folder
(``surf/{lh,rh}.{white,pial}``, ``mri/orig.mgz``), including FreeSurfer's own outputs.

The 3-D views are drawn by a small z-buffered triangle rasteriser in PyTorch (orthographic camera, smooth
vertex normals, supersampled), so a 163,842-vertex surface renders in well under a second on a GPU and in a
few seconds on a CPU. No OpenGL or VTK is needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .geometry import vox2tkr_affine

HEMI_NAMES = {"lh": "left", "rh": "right"}
WHITE_COLOR, PIAL_COLOR = "#ffd23f", "#ff4d4d"  # Freeview's convention: yellow white surface, red pial
_BASE = np.array([0.80, 0.78, 0.74])
_LIGHT = np.array([0.5, 0.3, 0.8])  # in camera space: from the upper right, in front


def _camera(hemi: str, view: str) -> tuple[np.ndarray, np.ndarray]:
    """``(toward_camera, up)`` in RAS for a FreeSurfer-style view of one hemisphere."""
    side = -1.0 if hemi == "lh" else 1.0
    views = {
        "lateral": ((side, 0, 0), (0, 0, 1)),
        "medial": ((-side, 0, 0), (0, 0, 1)),
        "dorsal": ((0, 0, 1), (0, 1, 0)),
        "ventral": ((0, 0, -1), (0, 1, 0)),
        "anterior": ((0, 1, 0), (0, 0, 1)),
        "posterior": ((0, -1, 0), (0, 0, 1)),
    }
    if view not in views:
        raise ValueError(f"view must be one of {sorted(views)}, got {view!r}")
    c, up = (np.asarray(x, float) for x in views[view])
    return c, up


def render_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    hemi: str = "lh",
    view: str = "lateral",
    scalars: np.ndarray | None = None,
    cmap: str = "YlOrRd",
    vmin: float | None = None,
    vmax: float | None = None,
    width: int = 600,
    supersample: int = 2,
    device: str | torch.device | None = None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    cull_backfaces: bool = True,
    pixel_mm: float | None = None,
) -> np.ndarray:
    """Shaded orthographic rendering of a triangle mesh; returns an RGBA float image (transparent background).

    ``scalars`` (one value per vertex) colours the surface with ``cmap`` between ``vmin`` and ``vmax``
    (default: 2nd and 98th percentiles); NaN vertices, and the whole surface without ``scalars``, are neutral
    grey. The image is ``width`` pixels wide, or ``pixel_mm`` mm per pixel when given (so several renderings
    share one scale). ``bounds`` (RAS min and max corners) fixes the framing. ``cull_backfaces`` assumes
    FreeSurfer's outward face orientation; turn it off for meshes with inconsistent winding.
    """
    import matplotlib

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    c, up = _camera(hemi, view)
    right = np.cross(up, c)
    V = torch.as_tensor(np.asarray(vertices, np.float32), device=dev)
    orient = bool(cull_backfaces)
    F = torch.as_tensor(np.asarray(faces, np.int64), device=dev)
    R = torch.as_tensor(np.stack([right, up, c]), dtype=torch.float32, device=dev)
    P = V @ R.T  # camera coordinates: x right, y up, z toward the camera
    lo, hi = (P.min(0).values.cpu().numpy(), P.max(0).values.cpu().numpy()) if bounds is None else (
        np.min(np.asarray(bounds) @ R.cpu().numpy().T, 0), np.max(np.asarray(bounds) @ R.cpu().numpy().T, 0))
    pad = 3.0 if pixel_mm else 0.03 * (hi[:2] - lo[:2]).max()
    x0, x1, y0, y1 = lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad
    W = max(1, int(round((x1 - x0) / pixel_mm))) if pixel_mm else int(width)
    H = max(1, int(round(W * (y1 - y0) / (x1 - x0))))
    Ws, Hs = W * supersample, H * supersample
    px = (x1 - x0) / Ws
    X, Y, Z = (P[:, 0] - x0) / px, (y1 - P[:, 1]) / px, -P[:, 2]  # depth: smaller is nearer
    x, y = X[F], Y[F]
    den = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    zq = ((Z[F] - Z.min()) * 1e4).long()
    empty = torch.iinfo(torch.long).max
    zbuf = torch.full((Hs * Ws,), empty, dtype=torch.long, device=dev)

    def bary(xs, ys, ds, cx, cy):
        l0 = ((ys[:, 1] - ys[:, 2]) * (cx - xs[:, 2]) + (xs[:, 2] - xs[:, 1]) * (cy - ys[:, 2])) / ds
        l1 = ((ys[:, 2] - ys[:, 0]) * (cx - xs[:, 2]) + (xs[:, 0] - xs[:, 2]) * (cy - ys[:, 2])) / ds
        return l0, l1, 1 - l0 - l1

    # Faces seen edge-on or from behind are culled (a cortical surface is closed and oriented: its normals point
    # outward); then every (face, pixel) pair inside a face's bounding box is tested in one vectorised pass.
    fn_cam = torch.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]], dim=1)[:, 2]
    keep = (den.abs() > 1e-12) & ((fn_cam > 0) | ~orient)
    fid_all = torch.nonzero(keep).squeeze(1)
    bx, by = torch.floor(x[fid_all].min(1).values).long(), torch.floor(y[fid_all].min(1).values).long()
    bw = (torch.ceil(x[fid_all].max(1).values).long() - bx).clamp(min=1)
    bh = (torch.ceil(y[fid_all].max(1).values).long() - by).clamp(min=1)
    cnt = bw * bh
    start = 0
    while start < len(fid_all):  # chunks of about 4M (face, pixel) pairs
        csum = torch.cumsum(cnt[start:], 0)
        stop = start + max(1, int(torch.searchsorted(csum, torch.tensor(4_000_000, device=dev)).item()))
        sl = slice(start, stop)
        c = cnt[sl]
        rep = torch.repeat_interleave(torch.arange(stop - start, device=dev), c)
        off = torch.arange(int(c.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
        fi = fid_all[sl][rep]
        px_ = bx[sl][rep] + off % bw[sl][rep]
        py_ = by[sl][rep] + off // bw[sl][rep]
        l0, l1, l2 = bary(x[fi], y[fi], den[fi], px_.to(x.dtype) + 0.5, py_.to(x.dtype) + 0.5)
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (px_ >= 0) & (px_ < Ws) & (py_ >= 0) & (py_ < Hs)
        zf = zq[fi]
        key = ((l0 * zf[:, 0] + l1 * zf[:, 1] + l2 * zf[:, 2]).long() << 22) | fi
        zbuf.scatter_reduce_(0, (py_ * Ws + px_)[ins], key[ins], reduce="amin")
        start = stop
    hit = zbuf != empty
    pidx = torch.nonzero(hit).squeeze(1)
    win = zbuf[hit] & ((1 << 22) - 1)
    l0, l1, l2 = bary(x[win], y[win], den[win], (pidx % Ws).to(x.dtype) + 0.5, (pidx // Ws).to(x.dtype) + 0.5)
    lam = torch.stack([l0, l1, l2], 1).clamp(0, 1)
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    vn = torch.zeros_like(V).index_add_(0, F.reshape(-1), fn.repeat_interleave(3, 0))
    vn = (vn / (vn.norm(dim=1, keepdim=True) + 1e-12)) @ R.T
    n = (vn[F[win]] * lam[..., None]).sum(1)
    n = n / (n.norm(dim=1, keepdim=True) + 1e-12)
    light = torch.as_tensor(_LIGHT / np.linalg.norm(_LIGHT), dtype=torch.float32, device=dev)
    half = light + torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=dev)
    half = half / half.norm()
    shade = (0.30 + 0.70 * (n @ light).abs()).cpu().numpy()[:, None]
    spec = (0.10 * (n @ half).abs() ** 30).cpu().numpy()[:, None]
    if scalars is None:
        base = np.broadcast_to(_BASE, (len(pidx), 3))
    else:  # colour per vertex (NaN = neutral grey), then interpolate the colours
        sc = np.asarray(scalars, np.float64)
        lo_v = np.nanpercentile(sc, 2) if vmin is None else vmin
        hi_v = np.nanpercentile(sc, 98) if vmax is None else vmax
        vc = matplotlib.colormaps[cmap](np.clip((np.nan_to_num(sc) - lo_v) / max(hi_v - lo_v, 1e-9), 0, 1))[:, :3]
        vc[np.isnan(sc)] = _BASE
        vct = torch.as_tensor(vc, dtype=torch.float32, device=dev)
        base = (vct[F[win]] * lam[..., None]).sum(1).cpu().numpy()
    img = np.zeros((Hs * Ws, 4))
    pi = pidx.cpu().numpy()
    img[pi, :3] = np.clip(base * shade + spec, 0, 1)
    img[pi, 3] = 1
    img = img.reshape(Hs, Ws, 4)
    img[..., :3] *= img[..., 3:4]  # downsample with premultiplied alpha
    img = img.reshape(H, supersample, W, supersample, 4).mean((1, 3))
    a = img[..., 3:4]
    img[..., :3] = np.where(a > 0, img[..., :3] / np.maximum(a, 1e-9), 0)
    return img


def _read_surface(surf_dir: Path, hemi: str, kind: str):
    import nibabel as nib

    v, f = nib.freesurfer.read_geometry(str(surf_dir / f"{hemi}.{kind}"))
    return v, f


def _overlay(surf_dir: Path, hemi: str, overlay, n: int):
    import nibabel as nib

    if overlay is None:
        return None
    if isinstance(overlay, dict):
        overlay = overlay[hemi]
    if isinstance(overlay, str) and not (surf_dir / f"{hemi}.{overlay}").exists():
        raise FileNotFoundError(f"{surf_dir / f'{hemi}.{overlay}'} not found (run predict_surfaces with write_measures=True)")
    is_thickness = isinstance(overlay, str) and overlay == "thickness"
    overlay = np.asarray(overlay if not isinstance(overlay, str) else nib.freesurfer.read_morph_data(str(surf_dir / f"{hemi}.{overlay}")), np.float64)
    if overlay.shape != (n,):
        raise ValueError(f"overlay for {hemi} has shape {overlay.shape}, expected ({n},)")
    if is_thickness:
        overlay = np.where(overlay > 0, overlay, np.nan)  # 0 outside cortex (medial wall): drawn grey
    return overlay


def plot_surfaces_3d(
    subject_path: str | Path,
    *,
    surface: str = "pial",
    overlay=None,
    hemis: Sequence[str] = ("lh", "rh"),
    views: Sequence[str] = ("lateral", "medial"),
    cmap: str = "YlOrRd",
    vmin: float | None = None,
    vmax: float | None = None,
    width: int = 520,
    device=None,
    title: str | None = None,
):
    """Grid of shaded 3-D views (rows: hemispheres, columns: views); returns the matplotlib figure.

    ``overlay``: a morphometry name in ``surf/`` (``"thickness"``, ``"curv"``, ``"area"``), per-hemisphere
    arrays as ``{"lh": ..., "rh": ...}``, or None for a plain surface. Thickness 0 (outside cortex) and NaN
    are drawn grey.
    """
    import matplotlib.pyplot as plt

    surf_dir = Path(subject_path) / "surf"
    data = {h: _read_surface(surf_dir, h, surface) for h in hemis}
    maps = {h: _overlay(surf_dir, h, overlay, len(data[h][0])) for h in hemis}
    if overlay is not None and (vmin is None or vmax is None):
        allv = np.concatenate([m for m in maps.values()])
        allv = allv[np.isfinite(allv)]
        vmin = float(np.nanpercentile(allv, 2)) if vmin is None else vmin
        vmax = float(np.nanpercentile(allv, 98)) if vmax is None else vmax
    # one scale for every panel: the widest view of any hemisphere is ``width`` pixels
    ext = 0.0
    for h in hemis:
        for v in views:
            c, up = _camera(h, v)
            ext = max(ext, np.ptp(data[h][0] @ np.cross(up, c)))
    pixel_mm = (ext + 6.0) / width
    imgs = [[render_mesh(*data[h], hemi=h, view=v, scalars=maps[h], cmap=cmap, vmin=vmin, vmax=vmax, pixel_mm=pixel_mm, device=device)
             for v in views] for h in hemis]
    col_w = [max(imgs[i][j].shape[1] for i in range(len(hemis))) for j in range(len(views))]
    row_h = [max(im.shape[0] for im in row) for row in imgs]
    inch = 3.2 / width  # inches per pixel
    fig, axes = plt.subplots(len(hemis), len(views), squeeze=False, layout="constrained",
                             figsize=(inch * sum(col_w) + 0.3, inch * sum(row_h) + (0.9 if overlay is not None else 0.3) + (0.3 if title else 0)),
                             gridspec_kw={"width_ratios": col_w, "height_ratios": row_h})
    for i, h in enumerate(hemis):
        for j, v in enumerate(views):
            ax = axes[i][j]
            ax.imshow(imgs[i][j])
            ax.set_axis_off()
            ax.set_title(f"{HEMI_NAMES.get(h, h)} {v}", fontsize=9)
    if overlay is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
        label = overlay if isinstance(overlay, str) else "overlay"
        fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.04, shrink=0.5, label=f"{label} (mm)" if label == "thickness" else label)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def _plane_segments(v: np.ndarray, f: np.ndarray, axis: int, pos: float) -> np.ndarray:
    """Segments (M, 2, 3) where the mesh crosses the plane ``v[:, axis] == pos``."""
    d = v[:, axis] - pos
    df = d[f]
    pos_ = df > 0
    cross = pos_.any(1) & ~pos_.all(1)
    f, df, pos_ = f[cross], df[cross], pos_[cross]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = pos_[:, a] != pos_[:, b]
        t = np.where(m, df[:, a] / np.where(m, df[:, a] - df[:, b], 1), np.nan)
        pts.append(v[f[:, a]] + t[:, None] * (v[f[:, b]] - v[f[:, a]]))
    pts = np.stack(pts, 1)  # (M, 3 edges, 3); exactly two edges are finite
    ok = ~np.isnan(pts[..., 0])
    keep = ok.sum(1) == 2
    return pts[keep][ok[keep]].reshape(-1, 2, 3)


def plot_surfaces_slices(
    subject_path: str | Path,
    *,
    planes: Sequence[str] = ("coronal", "axial", "sagittal"),
    positions: dict | None = None,
    hemis: Sequence[str] = ("lh", "rh"),
    surfaces: Sequence[str] = ("white", "pial"),
    resolution: float = 0.5,
    title: str | None = None,
):
    """T1 slices (``mri/orig.mgz``) with the white (yellow) and pial (red) outlines; returns the figure.

    ``positions`` maps a plane to its RAS (tkr, FreeSurfer surface) coordinate in mm; default: the centre of
    the pial surfaces (sagittal: the centre of the left hemisphere).
    """
    import matplotlib.pyplot as plt
    import nibabel as nib
    from matplotlib.collections import LineCollection
    from scipy.ndimage import map_coordinates

    subject_path = Path(subject_path)
    t1 = nib.load(str(subject_path / "mri" / "orig.mgz"))
    data = np.asarray(t1.dataobj, np.float32)
    to_vox = np.linalg.inv(vox2tkr_affine(t1))  # not header.get_vox2ras_tkr(): that assumes an LIA orig.mgz
    meshes = {(h, k): _read_surface(subject_path / "surf", h, k) for h in hemis for k in surfaces}
    pial = np.concatenate([meshes[(h, "pial" if "pial" in surfaces else surfaces[-1])][0] for h in hemis])
    lo, hi = pial.min(0) - 6, pial.max(0) + 6
    ctr = (pial.min(0) + pial.max(0)) / 2
    first = meshes[(hemis[0], surfaces[-1])][0]
    default = {"coronal": ctr[1], "axial": ctr[2] + 10, "sagittal": (first[:, 0].min() + first[:, 0].max()) / 2}
    positions = {**default, **(positions or {})}
    spec = {"coronal": (1, 0, 2), "axial": (2, 0, 1), "sagittal": (0, 1, 2)}  # plane axis, image x axis, image y axis
    scale = np.percentile(data[data > 0], 99.5) if (data > 0).any() else 1.0
    fig, axes = plt.subplots(1, len(planes), figsize=(4.2 * len(planes), 4.4), squeeze=False, layout="constrained")
    for ax, plane in zip(axes[0], planes):
        axis, ia, ib = spec[plane]
        a = np.arange(lo[ia], hi[ia], resolution)
        b = np.arange(hi[ib], lo[ib], -resolution)
        A, B = np.meshgrid(a, b)
        ras = np.zeros(A.shape + (3,))
        ras[..., ia], ras[..., ib], ras[..., axis] = A, B, positions[plane]
        vox = np.c_[ras.reshape(-1, 3), np.ones(A.size)] @ to_vox.T
        img = map_coordinates(data, vox[:, :3].T, order=1, mode="constant").reshape(A.shape)
        ax.imshow(np.clip(img / scale, 0, 1), cmap="gray", extent=(lo[ia], hi[ia], lo[ib], hi[ib]), vmin=0, vmax=1, interpolation="bilinear")
        for (h, k), (v, f) in meshes.items():
            seg = _plane_segments(v, f, axis, positions[plane])
            if len(seg):
                ax.add_collection(LineCollection(seg[:, :, [ia, ib]], colors=WHITE_COLOR if k == "white" else PIAL_COLOR, linewidths=0.9))
        ax.set_xlim(lo[ia], hi[ia])
        ax.set_ylim(lo[ib], hi[ib])
        ax.set_axis_off()
        ax.set_title(f"{plane} ({'xyz'[axis]} = {positions[plane]:.0f} mm)", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


__all__ = ["render_mesh", "plot_surfaces_3d", "plot_surfaces_slices"]
