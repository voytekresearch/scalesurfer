from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from scalesurfer import ScaleSurfer
from scalesurfer.convert import export_subject_to_mgz, export_subject_to_nii
from scalesurfer.data import build_label_lut, default_aparc_aseg_label_values
from scalesurfer.inference._models import load_volume_state_dict
from scalesurfer.training.volume.utils import strip_compile_prefix


def _write_subject(subjects_dir: Path, subject: str) -> tuple[np.ndarray, nib.spatialimages.SpatialImage]:
    mri_dir = subjects_dir / subject / "mri"
    mri_dir.mkdir(parents=True)
    shape = (4, 4, 4)
    native_affine = np.array([
        [-1.0, 0.0, 0.0, 3.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    orig_native = nib.MGHImage(np.zeros(shape, dtype=np.uint8), native_affine)
    nib.save(orig_native, mri_dir / "orig.mgz")

    dense_ras = np.zeros(shape, dtype=np.uint8)
    dense_ras[0, 1, 2] = 1
    dense_ras[3, 2, 1] = 117
    torch.save(torch.from_numpy(dense_ras), mri_dir / "aparc+aseg.pt")
    return dense_ras, orig_native


def _decoded(dense: np.ndarray) -> np.ndarray:
    class_values, _ = build_label_lut(default_aparc_aseg_label_values())
    return class_values[torch.from_numpy(dense).long()].numpy().astype(np.int32)


def test_standalone_volume_exports_preserve_geometry_and_labels(tmp_path):
    subjects_dir = tmp_path / "subjects"
    dense_ras, orig_native = _write_subject(subjects_dir, "sub-one")
    expected_ras = _decoded(dense_ras)

    mgz_path = export_subject_to_mgz(subjects_dir, "sub-one")
    mgz = nib.load(mgz_path)
    assert mgz_path.name == "aparc+aseg.mgz"
    assert np.allclose(mgz.affine, orig_native.affine)
    assert np.array_equal(np.asarray(nib.as_closest_canonical(mgz).dataobj), expected_ras)

    nii_path = export_subject_to_nii(subjects_dir, "sub-one")
    nii = nib.load(nii_path)
    assert nii_path.name == "aparc+aseg.nii.gz"
    assert nib.aff2axcodes(nii.affine) == ("R", "A", "S")
    assert np.array_equal(np.asarray(nii.dataobj), expected_ras)
    assert int(np.asarray(nii.dataobj).max()) == 2035


def test_scale_surfer_export_volumes_single_and_all(tmp_path):
    subjects_dir = tmp_path / "subjects"
    _write_subject(subjects_dir, "sub-one")
    _write_subject(subjects_dir, "sub-two")

    surfer = object.__new__(ScaleSurfer)
    surfer.subject_dir = subjects_dir
    surfer.subjects = ["sub-one", "sub-two"]
    surfer.n_jobs = 1
    surfer._tqdm = lambda iterable, *args, **kwargs: iterable

    single = surfer.export_volumes(format="mgz", subject="sub-one", n_jobs_cpu=2)
    assert single == [subjects_dir / "sub-one" / "mri" / "aparc+aseg.mgz"]
    assert not (subjects_dir / "sub-two" / "mri" / "aparc+aseg.mgz").exists()

    all_paths = surfer.export_volumes(format="nii.gz", n_jobs_cpu=2)
    assert all_paths == [
        subjects_dir / "sub-one" / "mri" / "aparc+aseg.nii.gz",
        subjects_dir / "sub-two" / "mri" / "aparc+aseg.nii.gz",
    ]


def test_scale_surfer_export_volumes_rejects_unknown_subject(tmp_path):
    surfer = object.__new__(ScaleSurfer)
    surfer.subject_dir = tmp_path
    surfer.subjects = ["sub-one"]

    try:
        surfer.export_volumes(subject="missing")
    except ValueError as exc:
        assert "Unknown subject" in str(exc)
    else:
        raise AssertionError("Expected unknown subject to fail")


def test_compiled_volume_checkpoint_keys_are_normalized_for_strict_loading(tmp_path):
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    checkpoint = tmp_path / "compiled.pt"
    torch.save({"model_state": {"_orig_mod.layer.weight": tensor}}, checkpoint)

    state = load_volume_state_dict(checkpoint)

    assert list(state) == ["layer.weight"]
    assert torch.equal(state["layer.weight"], tensor)


def test_compile_prefix_normalization_rejects_key_collisions():
    state = {"layer.weight": torch.zeros(1), "_orig_mod.layer.weight": torch.ones(1)}
    try:
        strip_compile_prefix(state)
    except ValueError as exc:
        assert "collision" in str(exc).lower()
    else:
        raise AssertionError("Expected normalized state-dict collision to fail")
