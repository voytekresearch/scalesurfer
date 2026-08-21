import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import scalesurfer as scalesurfer_package
import scalesurfer.experiments.segmentation as segmentation

from scalesurfer.experiments.segmentation import (
    BRAINCHOP_DKATLAS_FS_IDS,
    CONFORM_AFFINE,
    ComparisonCase,
    common_ontology_labels,
    decode_brainchop_dkatlas,
    load_test_cases,
    materialize_case,
    resolve_benchmark_device,
    score_arrays,
    score_confusion,
)


def test_common_ontology_is_one_stable_intersection_for_all_methods():
    labels = set(common_ontology_labels())

    assert len(labels) == 91
    assert len([value for value in labels if 1000 <= value <= 2035]) == 62
    assert len([value for value in labels if not 1000 <= value <= 2035]) == 29
    assert {3, 24, 30, 42, 62, 72, 77, 80, 85, 1000, 2000}.isdisjoint(labels)
    for spec in segmentation.METHOD_SPECS.values():
        assert labels.issubset(set(spec.supported_labels))


def test_brainchop_dkatlas_mapping_has_expected_freesurfer_ids():
    assert len(BRAINCHOP_DKATLAS_FS_IDS) == 104
    assert BRAINCHOP_DKATLAS_FS_IDS[:6] == (0, 1001, 1002, 1003, 1005, 1006)
    assert BRAINCHOP_DKATLAS_FS_IDS[69:75] == (10, 49, 11, 50, 12, 51)
    assert BRAINCHOP_DKATLAS_FS_IDS[-5:] == (251, 252, 253, 254, 255)


def test_decode_brainchop_dkatlas_preserves_geometry(tmp_path):
    raw_path = tmp_path / "raw.nii.gz"
    output_path = tmp_path / "decoded.nii.gz"
    indices = np.asarray([0, 1, 34, 35, 68, 69, 103], dtype=np.uint8).reshape(1, 1, 7)
    nib.save(nib.Nifti1Image(indices, CONFORM_AFFINE), raw_path)

    decode_brainchop_dkatlas(raw_path, output_path)

    decoded = nib.load(output_path)
    assert np.array_equal(
        np.asarray(decoded.dataobj).ravel(),
        np.asarray([BRAINCHOP_DKATLAS_FS_IDS[i] for i in indices.ravel()]),
    )
    assert np.allclose(decoded.affine, CONFORM_AFFINE)


def test_decode_brainchop_dkatlas_rejects_unknown_channel(tmp_path):
    raw_path = tmp_path / "raw.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray([[[104]]], dtype=np.uint8), np.eye(4)), raw_path)

    try:
        decode_brainchop_dkatlas(raw_path, tmp_path / "decoded.nii.gz")
    except ValueError as exc:
        assert "outside [0, 103]" in str(exc)
    else:
        raise AssertionError("Expected out-of-range BrainChop channel to be rejected")


def test_score_arrays_identity_is_one():
    true = np.asarray([[[0, 2], [1001, 2001]]], dtype=np.int16)
    summary, regions = score_arrays(true, true)

    assert summary["macro_dice_common"] == 1.0
    assert summary["macro_dice_all"] == 1.0
    assert summary["micro_dice_common"] == 1.0
    assert summary["foreground_dice"] == 1.0
    assert summary["unknown_pred_voxels"] == 0
    assert set(regions.loc[regions["reference_voxels"] > 0, "dice"]) == {1.0}


def test_score_arrays_reports_common_and_full_ontology_separately():
    true = np.asarray([[[2, 1000]]], dtype=np.int16)
    pred = np.asarray([[[2, 0]]], dtype=np.int16)
    summary, regions = score_arrays(true, pred, supported_labels=[0, 2])

    assert summary["macro_dice_common"] == 1.0
    assert summary["macro_dice_all"] == 0.5
    assert summary["micro_dice_common"] == 1.0
    row_1000 = regions.loc[regions["fs_id"] == 1000].iloc[0]
    assert row_1000["dice"] == 0.0
    assert not bool(row_1000["in_common_ontology"])


def test_confusion_scoring_is_exactly_equivalent_to_array_scoring():
    true = np.asarray([0, 2, 2, 1001, 1001, 2001, 2035, 9999], dtype=np.int16)
    pred = np.asarray([0, 2, 41, 1001, 0, 2002, 2035, 2], dtype=np.int16)
    expected_summary, expected_regions = score_arrays(true, pred, supported_labels=[0, 2, 1001, 2001])
    confusion, _ = segmentation._confusion(true, pred)
    actual_summary, actual_regions = score_confusion(
        confusion, supported_labels=[0, 2, 1001, 2001]
    )

    assert actual_summary == expected_summary
    pd.testing.assert_frame_equal(actual_regions, expected_regions)


def test_scalesurfer_benchmark_dataset_matches_training_cache_transform(tmp_path, monkeypatch):
    image_path = tmp_path / "x.pt"
    reference_path = tmp_path / "y.pt"
    image = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    torch.save(image, image_path)
    torch.save(torch.zeros_like(image, dtype=torch.int16), reference_path)
    case = ComparisonCase("case", "study", image_path, reference_path)
    monkeypatch.setattr(segmentation, "CONFORM_SHAPE", image.shape)

    index, actual = segmentation._ScaleSurferBenchmarkDataset([case])[0]
    expected = ((image - image.mean()) / image.std().clamp_min(1e-6)).to(torch.float16)

    assert index == 0
    assert actual.dtype == torch.float16
    assert torch.equal(actual, expected)


def test_materialize_case_preserves_tensor_values_and_geometry(tmp_path):
    image_path = tmp_path / "orig.pt"
    reference_path = tmp_path / "aparc+aseg.pt"
    image = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    reference = torch.zeros((2, 3, 4), dtype=torch.int16)
    reference[1, 2, 3] = 2035
    torch.save(image, image_path)
    torch.save(reference, reference_path)
    case = ComparisonCase("case", "study", image_path, reference_path)

    paths = materialize_case(case, tmp_path / "comparison")
    image_nii = nib.load(paths["image"])
    reference_nii = nib.load(paths["reference"])

    assert np.array_equal(np.asarray(image_nii.dataobj), image.numpy())
    assert np.array_equal(np.asarray(reference_nii.dataobj), reference.numpy())
    assert np.allclose(image_nii.affine, CONFORM_AFFINE)
    assert np.allclose(reference_nii.affine, CONFORM_AFFINE)


def test_load_test_cases_uses_only_manifest_test_split(tmp_path):
    def paths(prefix, n):
        return [str(tmp_path / f"{prefix}-{index}.pt") for index in range(n)]

    split = {
        "x_train": paths("x-train", 2),
        "y_train": paths("y-train", 2),
        "x_val": paths("x-val", 1),
        "y_val": paths("y-val", 1),
        "x_test": paths("x-test", 3),
        "y_test": paths("y-test", 3),
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"splits": {"train_notebook_split": split}}),
        encoding="utf-8",
    )

    cases = load_test_cases(manifest, limit=2)

    assert len(cases) == 2
    assert all("x-test" in str(case.image_tensor) for case in cases)
    assert all("y-test" in str(case.reference_tensor) for case in cases)
    assert cases[0].case_id != cases[1].case_id


def test_resolve_benchmark_device_rejects_cpu_when_cuda_is_required():
    try:
        resolve_benchmark_device("cpu", require_cuda=True)
    except RuntimeError as exc:
        assert "requires CUDA" in str(exc)
    else:
        raise AssertionError("Expected a required-CUDA benchmark to reject CPU")


def test_resolve_benchmark_device_canonicalizes_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    assert resolve_benchmark_device("cuda") == "cuda:0"
    assert resolve_benchmark_device("cuda:1") == "cuda:1"


def test_scalesurfer_runner_batches_native_tensors_and_writes_final_outputs(
    tmp_path, monkeypatch
):
    cases = [
        ComparisonCase(f"case-{index}", "study", tmp_path / f"x-{index}.pt", tmp_path / f"y-{index}.pt")
        for index in range(2)
    ]
    for index, case in enumerate(cases):
        torch.save(torch.arange(8, dtype=torch.float32).reshape(2, 2, 2) + index, case.image_tensor)
        torch.save(torch.zeros((2, 2, 2), dtype=torch.int16), case.reference_tensor)
    monkeypatch.setattr(segmentation, "CONFORM_SHAPE", (2, 2, 2))
    checkpoint = tmp_path / "custom.pt"
    checkpoint.touch()
    calls = {"batches": []}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n_classes = len(segmentation.APARC_ASEG_LABELS)

        def predict_volume_fast(self, images, patch_chunk_size):
            calls["batches"].append((tuple(images.shape), patch_chunk_size, images.dtype))
            return torch.zeros(images.shape[0], *images.shape[2:], dtype=torch.int16)

    monkeypatch.setattr(segmentation, "TransUNet3D", lambda **kwargs: FakeModel())
    monkeypatch.setattr(segmentation, "load_volume_model_config", lambda path: {})
    monkeypatch.setattr(segmentation, "load_volume_state_dict", lambda path: {})
    monkeypatch.setattr(segmentation, "_device_name", lambda device: "test GPU")

    rows = segmentation._run_scalesurfer(
        cases,
        tmp_path,
        device="cpu",
        batch_size=2,
        volume_dtype="float32",
        threads=4,
        overwrite=True,
        fs_version=6,
        checkpoint_path=checkpoint,
        model_version="macro-epoch-10",
    )

    assert calls["batches"] == [((2, 1, 2, 2, 2), 192, torch.float32)]
    assert len(rows) == 2
    assert all(row["runtime_sec"] >= row["inference_sec"] >= 0 for row in rows)
    assert {row["prepare_sec"] for row in rows} == {0.0}
    assert {row["batch_dimension"] for row in rows} == {"subjects"}
    assert sum(row["timing_observation"] for row in rows) == 1
    assert {row["batch_n_subjects"] for row in rows} == {2}
    assert sum(row["batch_elapsed_sec"] for row in rows if row["timing_observation"]) > 0
    assert {row["model_version"] for row in rows} == {"macro-epoch-10"}
    assert all(segmentation.prediction_path(case, "scalesurfer", tmp_path).exists() for case in cases)
    assert segmentation._scalesurfer_confusion_cache_path(tmp_path).exists()


def test_selected_method_benchmark_preserves_static_timing_rows(tmp_path, monkeypatch):
    output_root = tmp_path / "benchmark"
    output_root.mkdir()
    pd.DataFrame([
        {
            "method": "fastsurfer", "case_id": "case-0", "runtime_sec": 12.5,
            "device": "cpu", "device_name": "CPU", "batch_size": 16,
            "batch_dimension": "2D slices", "timing_mode": "original",
            "status": "ok", "error": "",
        }
    ]).to_csv(output_root / "timings.csv", index=False)
    case = ComparisonCase("case-0", "study", tmp_path / "x.pt", tmp_path / "y.pt")

    monkeypatch.setattr(segmentation, "resolve_benchmark_device", lambda device: "cpu")
    monkeypatch.setattr(segmentation, "_device_name", lambda device: "CPU")
    monkeypatch.setattr(
        segmentation,
        "_run_scalesurfer",
        lambda *args, **kwargs: [{
            "method": "scalesurfer", "case_id": "case-0", "runtime_sec": 1.25,
            "device": "cpu", "device_name": "CPU", "batch_size": 1,
            "batch_dimension": "subjects", "timing_mode": "refreshed",
            "status": "ok", "error": "", "model_version": "new",
            "model_checkpoint": "/checkpoint.pt",
        }],
    )

    timing = segmentation.run_benchmark(
        [case], methods=["scalesurfer"], output_root=output_root, device="cpu",
        overwrite=True, continue_on_error=False, preserve_unselected=True,
    )

    assert set(timing.method) == {"fastsurfer", "scalesurfer"}
    static = timing.loc[timing.method.eq("fastsurfer")].iloc[0]
    assert static.runtime_sec == 12.5
    assert static.timing_mode == "original"


def test_selected_method_evaluation_preserves_static_metric_rows(tmp_path):
    output_root = tmp_path / "comparison"
    output_root.mkdir()
    image_path = tmp_path / "orig.pt"
    reference_path = tmp_path / "aparc+aseg.pt"
    torch.save(torch.zeros((2, 2, 2), dtype=torch.float32), image_path)
    reference = torch.tensor([0, 2, 1001, 2001, 0, 2, 1001, 2001], dtype=torch.int16).reshape(2, 2, 2)
    torch.save(reference, reference_path)
    case = ComparisonCase("case-new", "study", image_path, reference_path)
    prediction = segmentation.prediction_path(case, "scalesurfer", output_root)
    prediction.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(reference.numpy(), segmentation.CONFORM_AFFINE), prediction)

    pd.DataFrame([{
        "method": "fastsurfer", "display_name": "FastSurferCNN", "case_id": "case-static",
        "study": "static-study", "macro_dice_common": 0.875, "n_common_labels": 91,
    }]).to_csv(output_root / "sample_metrics.csv", index=False)
    pd.DataFrame([{
        "method": "fastsurfer", "display_name": "FastSurferCNN", "case_id": "case-static",
        "study": "static-study", "fs_id": 2, "dice": 0.75,
    }]).to_csv(output_root / "region_metrics.csv", index=False)

    samples, regions = segmentation.evaluate_benchmark(
        [case], methods=["scalesurfer"], output_root=output_root,
        ontology_methods=segmentation.DEFAULT_METHODS, preserve_unselected=True,
        display_name_overrides={"scalesurfer": "ScaleSurfer (new)"},
        method_metadata={"scalesurfer": {"model_version": "new"}},
    )

    assert set(samples.method) == {"fastsurfer", "scalesurfer"}
    static_sample = samples.loc[samples.method.eq("fastsurfer")].iloc[0]
    static_region = regions.loc[regions.method.eq("fastsurfer")].iloc[0]
    assert static_sample.macro_dice_common == 0.875
    assert static_region.dice == 0.75
    refreshed = samples.loc[samples.method.eq("scalesurfer")].iloc[0]
    assert refreshed.display_name == "ScaleSurfer (new)"
    assert refreshed.model_version == "new"
    assert refreshed.n_common_labels == 91


def test_scalesurfer_evaluation_uses_valid_tensor_confusion_cache(tmp_path, monkeypatch):
    output_root = tmp_path / "comparison"
    image_path = tmp_path / "orig.pt"
    reference_path = tmp_path / "aparc+aseg.pt"
    checkpoint = tmp_path / "model.pt"
    torch.save(torch.zeros((2, 2, 2), dtype=torch.float32), image_path)
    reference = np.asarray([0, 2, 1001, 2001, 0, 2, 1001, 2001], dtype=np.int16).reshape(2, 2, 2)
    torch.save(torch.from_numpy(reference), reference_path)
    checkpoint.touch()
    case = ComparisonCase("case", "study", image_path, reference_path)
    output = segmentation.prediction_path(case, "scalesurfer", output_root)
    output.parent.mkdir(parents=True)
    output.touch()
    confusion, _ = segmentation._confusion(reference, reference)
    segmentation._write_scalesurfer_confusion_cache(
        output_root,
        [case],
        {case.case_id: (confusion, output.stat().st_mtime_ns)},
        checkpoint_path=checkpoint,
        fs_version=7,
    )
    monkeypatch.setattr(nib, "load", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("NIfTI reopened")))

    samples, _ = segmentation.evaluate_benchmark(
        [case],
        methods=["scalesurfer"],
        output_root=output_root,
        ontology_methods=segmentation.DEFAULT_METHODS,
        preserve_unselected=False,
        method_metadata={"scalesurfer": {"model_checkpoint": str(checkpoint)}},
    )

    assert samples.macro_dice_common.tolist() == [1.0]


def test_benchmark_dispatches_brainchop_as_one_subject_batch(tmp_path, monkeypatch):
    cases = [
        ComparisonCase(f"case-{index}", "study", tmp_path / f"x-{index}.pt", tmp_path / f"y-{index}.pt")
        for index in range(2)
    ]
    observed = {}

    def fake_run(cases_arg, output_root, *, device, batch_size):
        observed["case_ids"] = [case.case_id for case in cases_arg]
        observed["batch_size"] = batch_size
        return {
            "elapsed_sec": 8.0,
            "batches": [{"case_ids": ["case-0", "case-1"], "elapsed_sec": 6.0}],
        }

    monkeypatch.setattr(segmentation, "_run_brainchop", fake_run)
    monkeypatch.setattr(segmentation, "resolve_benchmark_device", lambda device: "cpu")
    monkeypatch.setattr(segmentation, "_device_name", lambda device: "CPU")

    timing = segmentation.run_benchmark(
        cases,
        methods=["brainchop"],
        output_root=tmp_path / "benchmark",
        device="cpu",
        batch_sizes={"brainchop": 2},
        overwrite=True,
        continue_on_error=False,
    )

    assert observed == {"case_ids": ["case-0", "case-1"], "batch_size": 2}
    assert timing.runtime_sec.tolist() == [4.0, 4.0]
    assert timing.batch_size.tolist() == [2, 2]
    assert timing.batch_dimension.tolist() == ["subjects", "subjects"]
    assert timing.timing_observation.tolist() == [True, False]
    assert timing.batch_elapsed_sec.dropna().tolist() == [8.0]


def test_runtime_statistics_uses_batches_not_duplicated_subject_rows():
    timings = pd.DataFrame(
        [
            {"method": "model", "case_id": "a", "runtime_sec": 2.0,
             "inference_sec": 1.5, "batch_id": "b0", "batch_n_subjects": 2,
             "batch_elapsed_sec": 4.0, "batch_inference_elapsed_sec": 3.0,
             "timing_observation": True},
            {"method": "model", "case_id": "b", "runtime_sec": 2.0,
             "inference_sec": 1.5, "batch_id": "b0", "batch_n_subjects": 2,
             "batch_elapsed_sec": np.nan, "batch_inference_elapsed_sec": np.nan,
             "timing_observation": False},
            {"method": "model", "case_id": "c", "runtime_sec": 4.0,
             "inference_sec": 3.0, "batch_id": "b1", "batch_n_subjects": 1,
             "batch_elapsed_sec": 4.0, "batch_inference_elapsed_sec": 3.0,
             "timing_observation": True},
        ]
    )

    observations = segmentation.timing_observations(timings)
    stats = segmentation.runtime_statistics(timings).loc["model"]

    assert observations.case_id.tolist() == ["a", "c"]
    assert stats["count"] == 2
    assert stats["n_subjects"] == 3
    assert stats["mean"] == 8.0 / 3.0
    assert stats["std"] == np.sqrt(2.0)
    assert stats["inference_mean"] == 2.0
