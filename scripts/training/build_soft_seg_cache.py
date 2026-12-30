#!/usr/bin/env python
"""Cache the volume model's soft segmentation channels for surface training and validation.

The surface network reads the segmentation as ``N_SEG_CHANNELS`` channels (``segmentation_channels``: one per label
group, "other non-zero", hemisphere sign). Built from the argmax labels they are a boundary quantised to voxel faces.
Built from the softmax (each group's channel = the summed probability of its classes; hemisphere = P(left) - P(right))
they keep the volume model's sub-voxel boundary estimate and its uncertainty. Measured on 6 validation subjects: the
0.5 crossing of P(white matter) vs P(cortex) lies a median 0.159 mm from FreeSurfer 8's white surface, the argmax
boundary 0.197 mm (pial 0.214 vs 0.243).

Per subject this writes ``<cache-root>/<sid>/soft_seg.pt``: ``{"origin": (3,) int, "probs": (6, d, h, w) uint8
(probability x 255, channels in segmentation_channels order without the hemisphere), "hemi": (d, h, w) int8
((P_left - P_right) x 127)}``, cropped to the bounding box of non-background probability > 1/255 (outside it every
channel is 0, as for background labels). The argmax of the same pass is checked against ``aparc+aseg_pred.pt``.

    python scripts/training/build_soft_seg_cache.py --subjects-file subjects.txt [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_surface_cache import load_volume_model  # noqa: E402
from scalesurfer.inference._io import save_torch_zip_deflated  # noqa: E402
from scalesurfer.data import build_label_lut, default_aparc_aseg_label_values  # noqa: E402
from scalesurfer.surface.soft_seg import group_matrix, grouped_probabilities, to_payload  # noqa: E402

from scalesurfer.surface.data import DATA_ROOT  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects-file", required=True)
    p.add_argument("--tensors-root", nargs="+", default=[str(DATA_ROOT / "tensors_gcloud"), str(DATA_ROOT / "tensors_new")])
    p.add_argument("--cache-root", default=str(DATA_ROOT / "surface_cache"))
    p.add_argument("--checkpoint", default=None, help="volume model (default: the released FreeSurfer 8 model)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    subjects = [s for s in Path(args.subjects_file).read_text().split() if s]
    roots = [Path(r) for r in args.tensors_root]
    cache = Path(args.cache_root)
    model = load_volume_model(None if args.checkpoint is None else Path(args.checkpoint), args.device)
    class_values, _ = build_label_lut(default_aparc_aseg_label_values())
    cv = class_values.numpy()
    G = group_matrix(cv).to(args.device)
    lut = torch.as_tensor(cv, dtype=torch.int16)
    n_done = n_mismatch = 0
    for i, sid in enumerate(subjects):
        out = cache / sid / "soft_seg.pt"
        if out.exists() and not args.overwrite:
            continue
        root = next((r for r in roots if (r / sid / "mri" / "orig.pt").exists()), None)
        if root is None:
            print(f"{sid}: no orig.pt", flush=True)
            continue
        x = torch.load(root / sid / "mri" / "orig.pt", map_location="cpu", weights_only=True).float()
        x = ((x - x.mean()) / x.std().clamp_min(1e-6))[None, None].to(args.device)
        P, arg = grouped_probabilities(model, x, G)
        # check: the same pass's argmax reproduces the cached hard segmentation the surface model was trained with
        hard_path = cache / sid / "aparc+aseg_pred.pt"
        if hard_path.exists():
            hard = torch.load(hard_path, map_location="cpu", weights_only=True)
            agree = float((lut[arg.cpu()] == hard).float().mean())
            if agree < 0.999:
                n_mismatch += 1
                print(f"{sid}: argmax agrees with aparc+aseg_pred.pt on {agree * 100:.2f} % of voxels", flush=True)
        payload = to_payload(P)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        save_torch_zip_deflated(payload, tmp)
        tmp.replace(out)
        n_done += 1
        if i % 25 == 0:
            print(f"[{i + 1}/{len(subjects)}] {sid} box {tuple(payload['hemi'].shape)}", flush=True)
    print(f"done: {n_done} written, {n_mismatch} with argmax mismatch", flush=True)


if __name__ == "__main__":
    main()
