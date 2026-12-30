# Training the surface model

This page is for retraining. Inference needs none of it: `predict_surfaces()` downloads the
released model.

The training data are not distributed with this repository. They are FreeSurfer outputs from
public datasets (OpenNeuro, ABIDE I/II, ADHD-200, CoRR, HCP, HBN, Reproducible Brain Charts),
each under its own data-use terms.

## Data layout

Everything lives under one data folder: `data/` in a clone, or `$SCALESURFER_DATA_DIR`.

```
<DATA>/<tensor root>/<subject>/mri/orig.pt          conformed 256^3 1 mm T1 (uint8, RAS voxel order)
<DATA>/<tensor root>/<subject>/mri/aparc+aseg.pt    FreeSurfer aparc+aseg, same grid (int16)
<DATA>/<surface cache>/<subject>/surfaces.pt        FreeSurfer ?h.white / ?h.pial in the RAS-voxel frame
<DATA>/<surface cache>/<subject>/aparc+aseg_pred.pt FS8 volume model's segmentation of orig.pt (the model input)
<DATA>/<surface cache>/<subject>/meta.json          FreeSurfer version of the reference (absent = 8.x)
```

- **Subject ids:** `<dataset>__<subject>__<session>__<pipeline>`. The first field is used to keep
  whole datasets out of training when one of their subjects is held out.
- **Tensor roots:** there can be several (`--tensors-root` plus `--extra-train-root a:b:...`).
- **Surface cache:** there is one.

## Steps

1. **Build the surface cache** from the FreeSurfer subjects and the tensor root:

   ```bash
   python scripts/training/build_surface_cache.py --tensors-root <DATA>/tensors_x \
       --fs-root <FreeSurfer SUBJECTS_DIR> --cache-root <DATA>/surface_cache
   ```

   The default `--checkpoint` is the released FreeSurfer 8 volume model (`scalesurfer-v8`). The
   surface model must be trained on segmentations from the volume model it will read at inference.
   `build_soft_seg_cache.py` adds the optional soft-segmentation input. Release 1.1 does not use it.

2. **Train** with `scripts/training/train_meshnet.py`. Every `MeshNetConfig` and `MeshTrainConfig`
   field is a command-line flag.

   `scripts/training/train_surface_release_1_1.sh` is the release 1.1 recipe: three stages and
   94,000 steps, taking about 53 h on one RTX 5090. It contains the exact flags of the run, with
   paths replaced by `DATA`, `LISTS` and `RUN`:

   ```bash
   DATA=data LISTS=path/to/lists RUN=runs/surface bash scripts/training/train_surface_release_1_1.sh
   ```

   A stage stopped part-way continues with `--resume <RUN>/<stage>/meshnet_last.pt`.

3. **Export** the final checkpoint as a release bundle (`meshnet.safetensors` + `config.json`):

   ```python
   from scalesurfer.surface import export_meshnet_checkpoint
   export_meshnet_checkpoint("runs/surface/s2b/meshnet_last.pt", "release/")
   ```

   Point `ScaleSurfer(..., surface_checkpoint_path="release/meshnet.safetensors")` at it, or set
   `SCALESURFER_SURFACE_MODEL_DIR=release/`.

## Held-out data

- **Split file:** `--split-file` fixes the validation and test subjects.
- **Extra training roots:** these never add a held-out subject, or any subject from a held-out
  subject's dataset.
- **Validation and test sets:** release 1.1 was validated on 344 scans and tested on 804 scans
  from 67 institutions. None of these subjects was used in training.
