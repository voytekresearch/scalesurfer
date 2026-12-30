"""Build the surface-model training cache from FreeSurfer subjects.

For every subject under ``--tensors-root`` (default ``data/tensors_gcloud``)
this writes to ``--cache-root/<subject>/``:

* ``aparc+aseg_pred.pt``  int16 FreeSurfer labels predicted by the FS8 volume
  checkpoint (what the surface model sees at inference time);
* ``surfaces.pt``         ground-truth ``?h.white`` / ``?h.pial`` vertices in
  the RAS-voxel tensor frame plus faces, read from the FreeSurfer subjects.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scalesurfer.data import build_label_lut, default_aparc_aseg_label_values  # noqa: E402
from scalesurfer.inference._io import save_torch_zip_deflated  # noqa: E402
from scalesurfer.models.volume import TransUNet3D  # noqa: E402
from scalesurfer.surface.geometry import SURFACE_NAMES, read_fs_surface, tkr_from_ras_voxel_affine, apply_affine  # noqa: E402
from scalesurfer.surface.data import DATA_ROOT  # noqa: E402
from scalesurfer.training.volume.utils import strip_compile_prefix  # noqa: E402


def load_volume_model(checkpoint: Path | None, device: str) -> TransUNet3D:
    """A training ``.pt`` checkpoint, a release ``.safetensors``, or (None) the released FS8 volume model."""
    if checkpoint is None or Path(checkpoint).suffix == ".safetensors":
        from scalesurfer.inference._models import load_volume_model_config, load_volume_state_dict, resolve_volume_checkpoint_path

        path = Path(checkpoint) if checkpoint is not None else Path(resolve_volume_checkpoint_path(8))
        model = TransUNet3D(**load_volume_model_config(path))
        model.load_state_dict(load_volume_state_dict(path))
        return model.to(device).eval()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = TransUNet3D(
        n_classes=int(ckpt["n_classes"]),
        base_shape=tuple(ckpt["base_volume_shape"]),
        patch_size=tuple(ckpt["patch_size"]),
        **dict(ckpt["model_cfg"]),
    )
    model.load_state_dict(strip_compile_prefix(ckpt["model_state"]))
    return model.to(device).eval()


def convert_surfaces(fs_subject_dir: Path, out_path: Path) -> None:
    header_img = nib.load(str(fs_subject_dir / "mri" / "aparc+aseg.mgz"))
    affine = np.linalg.inv(tkr_from_ras_voxel_affine(header_img))
    payload = {"frame": "ras_voxel", "tkr_from_ras_voxel": torch.as_tensor(np.linalg.inv(affine))}
    for name in SURFACE_NAMES:
        verts, faces = read_fs_surface(fs_subject_dir / "surf" / name)
        payload[name] = {
            "vertices": torch.as_tensor(apply_affine(affine, verts), dtype=torch.float32),
            "faces": torch.as_tensor(faces, dtype=torch.int32),
        }
    tmp = out_path.with_suffix(".tmp")
    save_torch_zip_deflated(payload, tmp)  # lossless, ~half the size (2026-11-26); torch.load reads both formats
    tmp.replace(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensors-root", default=str(DATA_ROOT / "tensors_gcloud"))
    parser.add_argument("--fs-root", default=str(DATA_ROOT / "fs8_freesurfer_stats_cache"), help="FreeSurfer subjects (<fs-root>/<subject>/surf/?h.white ...)")
    parser.add_argument("--cache-root", default=str(DATA_ROOT / "surface_cache"))
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="volume model whose segmentations the surface model trains on: a training .pt or release .safetensors "
        "(default: the released FreeSurfer 8 model, rphammonds/scalesurfer-v8, which is what release 1.1 used)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-segmentation", action="store_true")
    parser.add_argument("--skip-surfaces", action="store_true")
    parser.add_argument("--subjects", nargs="*", default=None, help="restrict to these subject ids (default: all under --tensors-root)")
    args = parser.parse_args()

    tensors_root, fs_root, cache_root = Path(args.tensors_root), Path(args.fs_root), Path(args.cache_root)
    subjects = sorted(p.name for p in tensors_root.iterdir() if (p / "mri" / "orig.pt").exists())
    if args.subjects:
        wanted = set(args.subjects)
        subjects = [s for s in subjects if s in wanted]
    print(f"{len(subjects)} subjects under {tensors_root}")
    cache_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_surfaces:
        n_done = 0
        for sid in tqdm(subjects, desc="GT surfaces"):
            out = cache_root / sid / "surfaces.pt"
            if out.exists() and not args.overwrite:
                continue
            fs_dir = fs_root / sid
            if not all((fs_dir / "surf" / name).exists() for name in SURFACE_NAMES):
                print(f"[skip] missing surfaces for {sid}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                convert_surfaces(fs_dir, out)
            except Exception as exc:  # truncated/corrupt download: skip this subject, keep the batch going
                print(f"[skip] unreadable surfaces for {sid}: {exc}")
                with open(cache_root / "unreadable_subjects.txt", "a") as fh:
                    fh.write(f"{sid}\t{exc}\n")
                continue
            n_done += 1
        print(f"converted {n_done} surface bundles")

    if not args.skip_segmentation:
        class_values, _ = build_label_lut(default_aparc_aseg_label_values())
        class_values = class_values.to(torch.int16)
        model = load_volume_model(None if args.checkpoint is None else Path(args.checkpoint), args.device)
        todo = [s for s in subjects if (cache_root / s / "surfaces.pt").exists() and (args.overwrite or not (cache_root / s / "aparc+aseg_pred.pt").exists())]
        print(f"predicting aparc+aseg for {len(todo)} subjects")
        with torch.inference_mode():
            for start in tqdm(range(0, len(todo), args.batch_size), desc="aparc+aseg"):
                batch = todo[start : start + args.batch_size]
                xs = []
                for sid in batch:
                    x = torch.load(tensors_root / sid / "mri" / "orig.pt", map_location="cpu", weights_only=True).float()
                    xs.append((x - x.mean()) / x.std().clamp_min(1e-6))
                x = torch.stack(xs).unsqueeze(1).to(args.device)
                dense = model.predict_volume_fast(x, patch_chunk_size=64).cpu().long()
                labels = class_values[dense]
                for sid, lab in zip(batch, labels):
                    out = cache_root / sid / "aparc+aseg_pred.pt"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    save_torch_zip_deflated(lab.contiguous(), out)
    print("done")


if __name__ == "__main__":
    main()
