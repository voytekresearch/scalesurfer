# scalesufer

`scalesurfer` is a repository for fast FreeSurfer inference. The volumetric model uses UNet with a Transformer bottleneck. The stats models predict FreeSurfer measures, including cortical thickness, surface area, curvature, and folding index.

## Installation

```bash
pip install scalesurfer
```

## Usage

See the inference [notebook](https://github.com/voytekresearch/scalesurfer/blob/master/docs/notebooks/03_inference/08_inference.ipynb) for additional settings for faster processing.

```python
from scalesurfer import ScaleSurfer

# Anatomical images
adni_dir = "/home/rph/scalesurfer/data/adni_bids"
subjects = ["sub-002S0559", "sub-002S0619"]

anat_files = [
    f"{adni_dir}/sub-002S0559/ses-20060627/anat/sub-002S0559_ses-20060627_T1w.nii.gz",
    f"{adni_dir}/sub-002S0619/ses-20060601/anat/sub-002S0619_ses-20060601_T1w.nii.gz"
]

# Predict aparc+aseg and stats tables
surfer = ScaleSurfer(anat_files, subjects, "/tmp/scalesurfer_subjects", device="cuda")
surfer.prepare_images()
surfer.predict_volumes()
surfer.plot_volume(subjects[0])
df_stats = surfer.predict_stats()

# Cortical surfaces (FreeSurfer-format ?h.white / ?h.pial, thickness, aparc.annot)
surfer.predict_surfaces()
surfer.plot_surfaces(subjects[0])                  # 3-D views, coloured by thickness
surfer.plot_surfaces(subjects[0], mode="slices")   # T1 slices with white and pial outlines
```

### Cortical surface reconstruction

`predict_surfaces()` reconstructs each hemisphere's white and pial surfaces
with MeshNet. It deforms a smoothed fsaverage template, coarse to fine, into
163,842 vertices per surface (fsaverage7 topology). Its input is the T1 plus the
segmentation from the FreeSurfer 8 volume model. It writes FreeSurfer binary
surfaces (`surf/{lh,rh}.{white,pial}`), vertex-wise `?h.thickness`, `?h.area`,
`?h.area.pial` and `?h.curv`, the Desikan-Killiany `label/?h.aparc.annot`,
`label/?h.cortex.label`, and a provenance file
`scripts/scalesurfer_surfaces.json`. Everything is aligned with `mri/orig.mgz`,
so it loads in Freeview. `plot_surfaces()` draws shaded 3-D views (optionally coloured by
thickness or curvature) or T1 slices with the surface outlines. The model,
[`rphammonds/scalesurfer-surface`](https://huggingface.co/rphammonds/scalesurfer-surface)
(release 1.1; release 1.0 is its tag `v1.0`), downloads on first use. For a command-line tool and full usage notes, see
[`scripts/predict_surfaces.py`](scripts/predict_surfaces.py):

```bash
pip install -e ".[surface]"
python scripts/predict_surfaces.py sub-01_T1w.nii.gz --out results/
```

On a held-out test set of 804 scans from 67 institutions, scored against each
scan's own FreeSurfer surfaces:

* **Accuracy:** median average symmetric surface distance is 0.153 mm, against
  0.179 mm for DeepSurfer and 0.259 mm for BrainNet. It is lower than both in
  every FreeSurfer version (5, 6, 7, 8).
* **Self-intersections:** 0.002 % of faces.
* **Speed:** about 2.6 s per scan end to end on an RTX 5090.
* **Thickness:** error is level with DeepSurfer overall but higher on
  FreeSurfer 8 and per region. Check thickness-based results against FreeSurfer.

The model card has the full results and limits. The model is for
non-commercial academic research.

Notes:

* **Two volume models in GPU memory.** Unless `predict_volumes()` ran with
  `fs_version=8`, `predict_surfaces()` also loads the FreeSurfer 8 volume model,
  whose segmentation is the surface model's input. That model stays in GPU memory
  only while `predict_surfaces()` runs. On small GPUs, use `fs_version=8` or lower
  `predict_surfaces(patch_chunk_size=...)`.
* **Reused outputs.** Existing surfaces are reused. They are recomputed when they are
  older than `mri/orig.pt` or the segmentation, and refused when they came from a
  different model. Pass `overwrite=True` to recompute.
* **No internet on compute nodes.** Prefetch the surface model and the FreeSurfer 8
  volume model with `fetch_all_models(fs_versions="surface")`. Add `"default"` to
  the tuple for the default volume and stats models.
* **Retraining.** See [`docs/training.md`](docs/training.md).

## GPU

All models are implemented with pytorch and inference time depends on GPU. CPU-based inference will be much slower. These models were developed on an NVIDIA card with 32 GB of VRAM and 64 RAM. With this hardware, the settings in the inference [notebook](https://github.com/voytekresearch/scalesurfer/blob/master/docs/notebooks/03_inference/08_inference.ipynb) worked well. Please open an issue if inference fails on your hardware.

