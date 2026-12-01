"""Static renderings of predicted versus FreeSurfer surfaces (slice contours, shaded 3D)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np

from .geometry import SURFACE_NAMES


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plane_contours(vertices: np.ndarray, faces: np.ndarray, axis: int, position: float) -> list[np.ndarray]:
    """Line segments (M, 2, 3) where the mesh crosses the plane ``x[axis] == position``."""
    import trimesh

    mesh = trimesh.Trimesh(np.asarray(vertices, np.float64), np.asarray(faces, np.int64), process=False)
    normal = np.zeros(3)
    normal[axis] = 1.0
    origin = np.zeros(3)
    origin[axis] = float(position)
    segments = trimesh.intersections.mesh_plane(mesh, normal, origin)
    return [np.asarray(segments)] if len(segments) else []


SURFACE_STYLE = {
    "white": {"ref": ("#3b82f6", "-"), "pred": ("#facc15", "-")},
    "pial": {"ref": ("#ef4444", "-"), "pred": ("#22c55e", "-")},
}


def render_slice_overlays(
    t1: np.ndarray,
    predicted: dict[str, tuple[np.ndarray, np.ndarray]],
    reference: dict[str, tuple[np.ndarray, np.ndarray]],
    center: np.ndarray,
    *,
    out_path: str | Path,
    title: str = "",
    half_width: int = 80,
    dpi: int = 110,
) -> Path:
    """Three orthogonal T1 slices with FreeSurfer (blue/red) and predicted (yellow/green) contours.

    All coordinates are in the RAS-voxel frame of ``t1``. ``predicted`` and
    ``reference`` map surface names to ``(vertices, faces)``.
    """
    plt = _mpl()
    center = np.asarray(center, float)
    # Sagittal slice goes through the left hemisphere's cortex, not the midline.
    views = [(2, "axial", (0, 1), 0.0), (1, "coronal", (0, 2), 0.0), (0, "sagittal (left)", (1, 2), -0.4 * half_width)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), facecolor="#111417")
    for ax, (axis, name, (ix, iy), offset) in zip(axes, views):
        k = int(round(center[axis] + offset))
        if axis == 2:
            img = t1[:, :, k]
        elif axis == 1:
            img = t1[:, k, :]
        else:
            img = t1[k, :, :]
        # img indexed [ix, iy]; show with ix horizontal (R/A) and iy vertical (A/S)
        ax.imshow(img.T, cmap="gray", origin="lower", vmin=0, vmax=np.percentile(t1, 99.5), interpolation="nearest")
        for source, meshes in (("ref", reference), ("pred", predicted)):
            for sname, (v, f) in meshes.items():
                kind = sname.split(".")[1]
                color, ls = SURFACE_STYLE[kind][source]
                for seg in plane_contours(v, f, axis, k):
                    segs = seg[:, :, [ix, iy]]
                    from matplotlib.collections import LineCollection

                    ax.add_collection(LineCollection(segs, colors=color, linewidths=0.8 if source == "ref" else 0.9, linestyles=ls, alpha=0.95))
        ax.set_xlim(center[ix] - half_width, center[ix] + half_width)
        ax.set_ylim(center[iy] - half_width, center[iy] + half_width)
        ax.set_aspect("equal")
        ax.set_title(name, color="#d7dde2", fontsize=10)
        ax.axis("off")
    handles = [plt.Line2D([0], [0], color=c, lw=2) for c in ("#3b82f6", "#ef4444", "#facc15", "#22c55e")]
    fig.legend(handles, ["FreeSurfer white", "FreeSurfer pial", "predicted white", "predicted pial"], loc="lower center", ncol=4, frameon=False, labelcolor="#d7dde2", fontsize=9)
    if title:
        fig.suptitle(title, color="#d7dde2", fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.03)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _shade(vertices: np.ndarray, faces: np.ndarray, light=(0.3, -0.4, 0.86)) -> np.ndarray:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.asarray(light, float)
    light /= np.linalg.norm(light)
    return np.clip(0.25 + 0.75 * np.abs(n @ light), 0, 1)


def render_mesh_pair(
    predicted: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    *,
    out_path: str | Path,
    view: str = "lateral-left",
    titles=("predicted", "FreeSurfer"),
    dpi: int = 100,
) -> Path:
    """Shaded orthographic renders of two meshes side by side (painter's algorithm)."""
    plt = _mpl()
    from matplotlib.collections import PolyCollection

    # view: project onto a plane; coordinates are RAS. lateral-left looks from -x.
    if view == "lateral-left":
        proj, depth, flip = (1, 2), 0, True
    elif view == "lateral-right":
        proj, depth, flip = (1, 2), 0, False
    elif view == "superior":
        proj, depth, flip = (0, 1), 2, False
    else:
        proj, depth, flip = (1, 2), 0, True
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), facecolor="#111417")
    both = np.concatenate([predicted[0], reference[0]])
    lo, hi = both[:, list(proj)].min(0) - 5, both[:, list(proj)].max(0) + 5
    for ax, (v, f), title in zip(axes, (predicted, reference), titles):
        v = np.asarray(v, float)
        f = np.asarray(f, np.int64)
        shade = _shade(v, f)
        z = v[f][:, :, depth].mean(1)
        # Painter's algorithm: draw the faces farthest from the viewer first.
        # flip=True means the viewer sits on the negative side of the depth axis.
        order = np.argsort(-z if flip else z)
        polys = v[f][:, :, list(proj)]
        x = polys[:, :, 0]
        if flip:
            x = -x
        polys = np.stack([x, polys[:, :, 1]], axis=-1)
        coll = PolyCollection(polys[order], facecolors=plt.cm.bone(0.35 + 0.6 * shade[order]), edgecolors="none", antialiased=False)
        ax.add_collection(coll)
        xs = (-hi[0], -lo[0]) if flip else (lo[0], hi[0])
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, color="#d7dde2", fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.02)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def png_data_uri(path: str | Path, *, max_width: int | None = None) -> str:
    """Base64 data URI for a PNG, optionally downscaled with Pillow."""
    path = Path(path)
    data = path.read_bytes()
    if max_width is not None:
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
            if img.width > max_width:
                img = img.resize((max_width, int(img.height * max_width / img.width)))
                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=True)
                data = buf.getvalue()
        except ImportError:
            pass
    return "data:image/png;base64," + base64.b64encode(data).decode()


__all__ = ["SURFACE_NAMES", "plane_contours", "png_data_uri", "render_mesh_pair", "render_slice_overlays"]
