#!/usr/bin/env python
"""Reconstruct cortical surfaces from T1-weighted MRI with ScaleSurfer.

From a T1 scan, ScaleSurfer writes each hemisphere's white and pial surfaces in FreeSurfer format,
plus vertex-wise thickness and the Desikan-Killiany parcellation. On an RTX 5090 it takes about
2.6 s per scan end to end: conforming 0.6 s, segmentation 0.5 s, surfaces 1.5 s (medians over 48
test scans).

Install
-------
    pip install -e ".[surface]"   # from a clone of this repository; needs PyTorch with CUDA for GPU speed

The models are downloaded from Hugging Face on first use and cached:

* rphammonds/scalesurfer-v8       volume model (FreeSurfer 8 aparc+aseg); its segmentation is the surface model's input
* rphammonds/scalesurfer-surface  surface model (release 1.1): meshnet.safetensors + config.json

For compute nodes without internet, fetch both once on a node that has it:

    python -c "from scalesurfer.models.hub import fetch_all_models; fetch_all_models(fs_versions='surface')"

Usage
-----
    # one or more scans (NIfTI or MGZ); subject names are taken from the file names
    python scripts/predict_surfaces.py sub-01_T1w.nii.gz sub-02_T1w.nii.gz --out results/

    # explicit subject names, one per input file, on the CPU (slow: minutes per scan)
    python scripts/predict_surfaces.py a.nii.gz b.nii.gz --subjects sub-01 sub-02 --out results/ --device cpu

    # every T1 in a folder (names from the file names)
    python scripts/predict_surfaces.py scans/ --out results/

    # a local checkpoint (.safetensors next to its config.json, or a training .pt)
    python scripts/predict_surfaces.py sub-01_T1w.nii.gz --out results/ --checkpoint path/to/meshnet.safetensors

Or from Python:

    from scalesurfer import ScaleSurfer
    surfer = ScaleSurfer(["sub-01_T1w.nii.gz"], ["sub-01"], "results/", fs_version=8)
    surfer.prepare_images()    # conform to 1 mm 256^3 (mri/orig.mgz)
    surfer.predict_volumes()   # aparc+aseg from the FreeSurfer 8 volume model
    surfer.predict_surfaces()  # white and pial surfaces, thickness, parcellation
    surfer.plot_surfaces("sub-01")                  # shaded 3-D views, coloured by thickness
    surfer.plot_surfaces("sub-01", mode="slices")   # T1 slices with white and pial outlines

Existing outputs are reused; pass --overwrite (or overwrite=True) to recompute. Outputs older than
mri/orig.pt or the segmentation are recomputed automatically.

Outputs (FreeSurfer layout, aligned with ``<subject>/mri/orig.mgz``; they load in Freeview)
-------------------------------------------------------------------------------------------
    <out>/<subject>/mri/orig.mgz                       conformed T1
    <out>/<subject>/mri/aparc+aseg.*                   volume segmentation
    <out>/<subject>/surf/{lh,rh}.{white,pial}          surfaces, 163,842 vertices each (fsaverage7 / ico-7 topology)
    <out>/<subject>/surf/{lh,rh}.thickness             cortical thickness (0 outside cortex)
    <out>/<subject>/surf/{lh,rh}.{area,area.pial}      vertex area of the white and pial surfaces
    <out>/<subject>/surf/{lh,rh}.curv                  mean curvature of the white surface
    <out>/<subject>/label/{lh,rh}.aparc.annot          Desikan-Killiany, sampled from the segmentation
    <out>/<subject>/label/{lh,rh}.cortex.label
    <out>/<subject>/scripts/scalesurfer_surfaces.json  provenance: models, segmentation used, timings

    freeview -v results/sub-01/mri/orig.mgz -f results/sub-01/surf/lh.white:edgecolor=yellow results/sub-01/surf/lh.pial:edgecolor=red

The model
---------
MeshNet deforms a smoothed fsaverage template, placed from the segmentation's label centroids,
coarse to fine (ico-1 to ico-7) with a 3-D CNN encoder and a graph network on the mesh. Two
column refiners then search along each vertex normal for the white and pial boundaries.
4.59 M parameters. One pre-registered training run on 17,269 scans from 580 source datasets
with FreeSurfer 5.x, 6, 7.x and 8.2 references.

Held-out test set, 804 scans from 67 institutions, scored against each scan's own FreeSurfer
surfaces: median ASSD 0.153 mm (DeepSurfer 0.179, BrainNet 0.259) and 0.002 % self-intersecting
faces. Its ASSD is lower than DeepSurfer's and BrainNet's in every FreeSurfer version and pooled.

Limits
------
* Trained on research-quality T1 of adults and children (1 mm or finer). Untested on clinical
  scans, other contrasts, lesions, or infants.
* Thickness error is level with DeepSurfer pooled but higher on FreeSurfer 8 and per region.
  Check thickness-based results against FreeSurfer before relying on them.
* For non-commercial academic research only: several training datasets restrict commercial use.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

T1_SUFFIXES = (".nii.gz", ".nii", ".mgz")


def _subject_name(path: Path) -> str:
    name = path.name
    for suffix in T1_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = re.sub(r"_T1w$", "", name)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "subject"


def _collect_inputs(items: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in items:
        p = Path(item).expanduser()
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.name.endswith(T1_SUFFIXES)))
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    if not files:
        raise SystemExit("no T1 files (.nii, .nii.gz, .mgz) found")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="T1 files (.nii, .nii.gz, .mgz) or folders to search")
    parser.add_argument("--out", required=True, help="output folder; one FreeSurfer-style subfolder per subject")
    parser.add_argument("--subjects", nargs="+", default=None, help="subject names, one per input file (default: from the file names)")
    parser.add_argument("--device", default=None, help="cuda, cuda:1, cpu ... (default: cuda when available)")
    parser.add_argument("--checkpoint", default=None, help="local surface checkpoint (default: the released model from Hugging Face)")
    parser.add_argument("--no-measures", action="store_true", help="write only the surfaces (no thickness, area, curvature or labels)")
    parser.add_argument("--overwrite", action="store_true", help="recompute subjects that already have outputs")
    args = parser.parse_args()

    files = _collect_inputs(args.inputs)
    subjects = args.subjects or [_subject_name(f) for f in files]
    if len(subjects) != len(files):
        raise SystemExit(f"{len(files)} input files but {len(subjects)} subject names")
    if len(set(subjects)) != len(subjects):
        raise SystemExit("subject names must be unique; pass --subjects")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone without installing
    from scalesurfer import ScaleSurfer

    # fs_version=8: the surface model reads the FreeSurfer 8 volume model's segmentation, so the
    # volume step's output is reused by the surface step instead of segmenting twice.
    surfer = ScaleSurfer([str(f) for f in files], subjects, args.out, fs_version=8, surface_checkpoint_path=args.checkpoint,
                         device=args.device, overwrite=args.overwrite)
    surfer.prepare_images()
    surfer.predict_volumes()
    results = surfer.predict_surfaces(write_measures=not args.no_measures)

    out = Path(args.out)
    for sid in subjects:
        r = results.get(sid)
        t = (r or {}).get("timings", {})
        note = f"network {t['network_s']:.2f} s, surfaces total {t['total_s']:.2f} s" if "network_s" in t else "existing outputs kept"
        print(f"{sid}: {out / sid / 'surf'}  ({note})")
    (out / "scalesurfer_surfaces_run.json").write_text(json.dumps({s: results.get(s, {}) for s in subjects}, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
