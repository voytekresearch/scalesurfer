from pathlib import Path

import numpy as np
import pandas as pd

from scalesurfer.experiments.segmentation import ComparisonCase
from scalesurfer.experiments.surface import (
    canonical_feature,
    evaluate_feature_predictions,
    load_cortexmorph_predictions,
    load_fastsurfer_subjects,
    load_reference_features,
    load_wide_predictions,
    normalize_long_features,
)


def _long(method, values):
    rows = []
    for case_id, feature_values in values.items():
        for feature, value in feature_values.items():
            rows.append({"method": method, "case_id": case_id, "feature": feature, "value": value})
    return pd.DataFrame(rows)


def test_evaluate_feature_predictions_exact_match_and_coverage():
    thickness = canonical_feature("lh.aparc", "bankssts", "ThickAvg")
    volume = canonical_feature("aseg", "Left-Hippocampus", "Volume_mm3")
    reference = _long(
        "freesurfer_reference",
        {"a": {thickness: 2.0, volume: 3000.0}, "b": {thickness: 3.0, volume: 5000.0}},
    )
    prediction = _long("scalesurfer", {"a": {thickness: 2.0}, "b": {thickness: 3.0}})

    observations, per_feature, summary = evaluate_feature_predictions(reference, prediction)

    assert len(observations) == 2
    assert per_feature.iloc[0]["mae"] == 0.0
    assert per_feature.iloc[0]["ccc"] == 1.0
    assert summary.iloc[0]["feature_coverage"] == 0.5
    assert bool(summary.iloc[0]["directly_predicts_stats"])


def test_normalize_long_features_rejects_duplicate_targets():
    frame = pd.DataFrame(
        {
            "case_id": ["a", "a"],
            "feature": ["lh.aparc__bankssts__ThickAvg"] * 2,
            "value": [2.0, 2.1],
        }
    )
    try:
        normalize_long_features(frame, "method")
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Expected duplicate predictions to be rejected")


def test_load_wide_predictions_requires_explicit_noncanonical_mapping(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame({"case_id": ["a"], "left bankssts": [2.2]}).to_csv(path, index=False)

    try:
        load_wide_predictions(path, "herstonnet")
    except ValueError as exc:
        assert "feature_mapping" in str(exc)
    else:
        raise AssertionError("Expected non-canonical columns to require a mapping")

    loaded = load_wide_predictions(
        path,
        "herstonnet",
        feature_mapping={"left bankssts": "lh.aparc__bankssts__ThickAvg"},
    )
    assert loaded.iloc[0]["feature"] == "lh.aparc__bankssts__ThickAvg"


def test_load_cortexmorph_predictions_maps_dkt_thickness(tmp_path):
    path = tmp_path / "thickness_stats.csv"
    pd.DataFrame(
        {
            "case_id": ["a"],
            "lh-bankssts": [2.2],
            "rh-insula": [2.8],
            "lh-MeanThickness": [2.5],
            "voxel_volume": [1.0],
        }
    ).to_csv(path, index=False)

    loaded = load_cortexmorph_predictions(path)

    assert set(loaded["feature"]) == {
        "lh.aparc__bankssts__ThickAvg",
        "rh.aparc__insula__ThickAvg",
        "lh.aparc__global__MeanThickness",
    }


def test_load_fastsurfer_subjects_aliases_dkt_stats(tmp_path):
    stats_dir = tmp_path / "case-a/stats"
    stats_dir.mkdir(parents=True)
    aparc = """# Title lh.aparc.DKTatlas.stats
# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd
precentral 10 20 30 2.5 0.1 0.2 0.3 1.0 0.4
"""
    (stats_dir / "lh.aparc.DKTatlas.mapped.stats").write_text(aparc)

    loaded = load_fastsurfer_subjects(tmp_path, ["case-a"])

    assert set(loaded["feature"]) == {
        "lh.aparc__precentral__NumVert",
        "lh.aparc__precentral__SurfArea",
        "lh.aparc__precentral__GrayVol",
        "lh.aparc__precentral__ThickAvg",
        "lh.aparc__precentral__ThickStd",
        "lh.aparc__precentral__MeanCurv",
        "lh.aparc__precentral__GausCurv",
        "lh.aparc__precentral__FoldInd",
        "lh.aparc__precentral__CurvInd",
    }


def test_load_reference_features_resolves_openneuro_cache(tmp_path):
    tensor_root = tmp_path / "tensors"
    image = tensor_root / "ds000001/derivatives/freesurfer/sub-01/mri/orig.pt"
    reference = image.with_name("aparc+aseg.pt")
    image.parent.mkdir(parents=True)
    image.touch()
    reference.touch()
    stats_dir = tmp_path / "stats/ds000001/derivatives/freesurfer/sub-01/stats"
    stats_dir.mkdir(parents=True)
    aseg = """# Title Segmentation Statistics\n# ColHeaders  Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax normRange\n  1  17  100  1234.0  Left-Hippocampus  0 0 0 0 0\n"""
    aparc = """# Title lh.aparc.stats\n# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd\nbankssts 10 20 30 2.5 0.1 0.2 0.3 1.0 0.4\n"""
    (stats_dir / "aseg.stats").write_text(aseg)
    (stats_dir / "lh.aparc.stats").write_text(aparc)
    (stats_dir / "rh.aparc.stats").write_text(aparc)
    case = ComparisonCase("case", "ds000001", Path(image), Path(reference))

    loaded = load_reference_features(
        [case],
        tensor_root=tensor_root,
        openneuro_stats_root=tmp_path / "stats",
        fs8_stats_root=tmp_path / "fs8",
    )

    assert "aseg__Left-Hippocampus__Volume_mm3" in set(loaded["feature"])
    assert "lh.aparc__bankssts__ThickAvg" in set(loaded["feature"])
