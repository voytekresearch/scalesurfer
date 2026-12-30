import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

import scalesurfer.scalesurfer as scalesurfer_module
from scalesurfer import ScaleSurfer
from scalesurfer.surface.export import write_fs_label_fast
from scalesurfer.surface.geometry import (
    conformed_tkr_from_ras_voxel,
    tkr_from_ras_voxel_affine,
    vox2tkr_affine,
    write_fs_label,
)
from scalesurfer.surface.inference import dense_class_values, segmentation_to_fs_labels


# --------------------------------------------------------------------------- #
# Surface frame (tkr) for orig.mgz stored RAS (nibabel conform) and LIA (mri_convert)
# --------------------------------------------------------------------------- #
def _conformed_pair(n=32):
    data = (np.random.default_rng(0).random((n, n, n)) * 255).astype(np.uint8)
    affine = np.eye(4)
    affine[:3, 3] = [-n / 2, -n / 2 + 3, -n / 2 - 5]
    ras = nib.MGHImage(data, affine)
    lia = ras.as_reoriented(ornt_transform(io_orientation(ras.affine), axcodes2ornt(("L", "I", "A"))))
    return ras, nib.MGHImage(np.asarray(lia.dataobj), lia.affine)


@pytest.mark.parametrize("storage", ["RAS", "LIA"])
def test_tkr_frame_is_a_translation_of_scanner_space_for_any_storage(storage):
    ras, lia = _conformed_pair()
    image = ras if storage == "RAS" else lia
    assert nib.aff2axcodes(image.affine) == tuple(storage)
    tkr_from_ras_voxel = tkr_from_ras_voxel_affine(image)
    # canonical RAS voxel -> scanner RAS, via the image's own affine
    scanner_from_ras_voxel = nib.as_closest_canonical(image).affine
    # FreeSurfer's tkr space is scanner space shifted to the volume centre: no rotation and no reflection
    np.testing.assert_allclose(tkr_from_ras_voxel[:3, :3], scanner_from_ras_voxel[:3, :3], atol=1e-9)
    # and Freeview's tkr -> scanner map (vox2ras @ inv(vox2tkr)) lands every point on its voxel
    scanner_from_tkr = image.affine @ np.linalg.inv(vox2tkr_affine(image))
    p = np.array([5.0, 20.0, 11.0, 1.0])
    np.testing.assert_allclose(scanner_from_tkr @ tkr_from_ras_voxel @ p, scanner_from_ras_voxel @ p, atol=1e-6)
    assert np.linalg.det(tkr_from_ras_voxel[:3, :3]) > 0


def test_vox2tkr_matches_freesurfer_header_for_lia_volumes():
    # training references are LIA FreeSurfer volumes: the frame used to build the training cache must not change
    _, lia = _conformed_pair()
    np.testing.assert_allclose(vox2tkr_affine(lia), lia.header.get_vox2ras_tkr(), atol=1e-6)
    conformed = nib.MGHImage(np.zeros((256, 256, 256), np.uint8), np.array(
        [[-1, 0, 0, 128], [0, 0, 1, -128], [0, -1, 0, 128], [0, 0, 0, 1]], dtype=float))
    np.testing.assert_allclose(tkr_from_ras_voxel_affine(conformed), conformed_tkr_from_ras_voxel(), atol=1e-9)


# --------------------------------------------------------------------------- #
# Small output helpers
# --------------------------------------------------------------------------- #
def test_write_fs_label_fast_matches_write_fs_label_byte_for_byte(tmp_path):
    rng = np.random.default_rng(1)
    vertices = rng.normal(scale=40, size=(500, 3))
    ids = np.sort(rng.choice(500, 321, replace=False))
    slow = write_fs_label(tmp_path / "slow.label", ids, vertices, subject="s")
    fast = write_fs_label_fast(tmp_path / "fast.label", ids, vertices, subject="s")
    assert slow.read_bytes() == fast.read_bytes()


def test_segmentation_to_fs_labels_accepts_dense_indices_and_freesurfer_labels():
    values = dense_class_values()
    dense = torch.arange(values.numel()).reshape(1, -1, 1, 1) % values.numel()
    fs = segmentation_to_fs_labels(dense)
    assert torch.equal(fs.long(), values[dense.squeeze()].long())
    # a FreeSurfer label volume (cortical labels >= 1000) is returned unchanged
    assert torch.equal(segmentation_to_fs_labels(fs).long(), fs.long())


def test_released_surface_model_is_the_public_entry_point(monkeypatch):
    import scalesurfer.surface as surface

    assert {"load_surface_predictor", "MeshPredictor", "resolve_meshnet_checkpoint_path"} <= set(surface.__all__)
    monkeypatch.delenv("SCALESURFER_SURFACE_MODEL_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="load_surface_predictor"):
        surface.SurfacePredictor()


# --------------------------------------------------------------------------- #
# predict_surfaces: reuse, overwrite and stale outputs (stub predictor, no model)
# --------------------------------------------------------------------------- #
class _StubPredictor:
    calls = 0

    def __init__(self, checkpoint_path):
        self.checkpoint_path = Path(checkpoint_path)

    def predict_subject(self, subjects_dir, subject, *, write=False, seg_filename="aparc+aseg.pt"):
        type(self).calls += 1
        return type("P", (), {"timings": {}, "subject": subject})()

    def write_subject_outputs(self, prediction, subject_dir, *, write_measures=True, provenance=None):
        subject_dir = Path(subject_dir)
        names = [f"surf/{h}.{k}" for h in ("lh", "rh") for k in ("white", "pial")]
        if write_measures:
            names += [f"surf/{h}.{m}" for h in ("lh", "rh") for m in ("thickness", "area", "curv")]
            names += [f"label/{h}.{m}" for h in ("lh", "rh") for m in ("aparc.annot", "cortex.label")]
        written = {}
        for name in names:
            path = subject_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
            written[name] = path
        prov = subject_dir / "scripts" / "scalesurfer_surfaces.json"
        prov.parent.mkdir(parents=True, exist_ok=True)
        prov.write_text(json.dumps({"checkpoint_path": str(self.checkpoint_path), **(provenance or {})}))
        return written


def _surfer(tmp_path, monkeypatch, surface_checkpoint):
    v8 = tmp_path / "v8.safetensors"
    v8.touch()
    monkeypatch.setattr(scalesurfer_module, "resolve_volume_checkpoint_path", lambda *a, **k: v8)
    monkeypatch.setattr(scalesurfer_module, "load_surface_predictor", lambda path, **k: _StubPredictor(path))
    surfer = ScaleSurfer(["t1.nii.gz"], ["sub-01"], tmp_path / "subjects", fs_version=8, volume_checkpoint_path=v8,
                         surface_checkpoint_path=surface_checkpoint, device="cpu", progress=False, verbose=False)
    mri = surfer.subject_dir / "sub-01" / "mri"
    for name in ("orig.pt", "aparc+aseg.pt"):
        (mri / name).write_bytes(b"x")
    old = (mri / "orig.pt").stat().st_mtime - 100
    for name in ("orig.pt", "aparc+aseg.pt"):
        os.utime(mri / name, (old, old))
    return surfer


def test_predict_surfaces_reuses_only_current_complete_outputs(tmp_path, monkeypatch):
    ckpt_a = tmp_path / "a.safetensors"
    ckpt_a.touch()
    surfer = _surfer(tmp_path, monkeypatch, ckpt_a)
    _StubPredictor.calls = 0

    assert set(surfer.predict_surfaces(write_measures=False)) == {"sub-01"}
    assert surfer.predict_surfaces(write_measures=False) == {}  # reused
    # surfaces exist but the measures were never written: compute them
    assert set(surfer.predict_surfaces(write_measures=True)) == {"sub-01"}
    assert surfer.predict_surfaces() == {}
    assert set(surfer.predict_surfaces(overwrite=True)) == {"sub-01"}
    # orig.pt re-prepared after the surfaces were written: they are stale
    orig = surfer.subject_dir / "sub-01" / "mri" / "orig.pt"
    later = (surfer.subject_dir / "sub-01" / "surf" / "lh.white").stat().st_mtime + 10
    os.utime(orig, (later, later))
    assert set(surfer.predict_surfaces()) == {"sub-01"}
    assert _StubPredictor.calls == 4


def test_predict_surfaces_refuses_outputs_from_another_surface_model(tmp_path, monkeypatch):
    ckpt_a, ckpt_b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    ckpt_a.touch()
    ckpt_b.touch()
    _surfer(tmp_path, monkeypatch, ckpt_a).predict_surfaces()
    surfer_b = _surfer(tmp_path, monkeypatch, ckpt_b)
    with pytest.raises(ValueError, match="checkpoint"):
        surfer_b.predict_surfaces()
    assert set(surfer_b.predict_surfaces(overwrite=True)) == {"sub-01"}
