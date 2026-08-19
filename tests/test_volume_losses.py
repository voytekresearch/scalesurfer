import torch

from scalesurfer.training.volume.losses import (
    boundary_mask_6n,
    fastsurfer_gradient_boundary_mask,
    median_frequency_class_weights,
    segmentation_loss_from_features,
)
from scalesurfer.training.volume.train import batch_loss_global


class _LogitModel:
    task_type = "classification"
    n_classes = 3
    patch_size = (2, 2, 2)

    def __init__(self):
        self.classifier = torch.nn.Identity()

    def features_to_patch_features(self, features):
        b, c, d, h, w = features.shape
        pd, ph, pw = self.patch_size
        gd, gh, gw = d // pd, h // ph, w // pw
        patches = features.reshape(b, c, gd, pd, gh, ph, gw, pw)
        patches = patches.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        return patches.reshape(b, gd * gh * gw, pd * ph * pw, c)

    def _iter_patch_logits(self, patch_features, patch_chunk_size):
        size = patch_features.shape[1] if patch_chunk_size is None else int(patch_chunk_size)
        for start in range(0, patch_features.shape[1], size):
            end = min(start + size, patch_features.shape[1])
            yield start, end, patch_features[:, start:end]


class _CallbackModel(torch.nn.Module):
    patch_size = (2, 2, 2)

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward_features(self, x):
        return x * self.scale

    def loss_from_features(self, features, labels, patch_chunk_size=None):
        return features.sum() * 0 + 99.0


def _perfect_logits(labels):
    logits = torch.full((labels.shape[0], 3, *labels.shape[1:]), -7.0)
    logits.scatter_(1, labels.unsqueeze(1), 7.0)
    return logits.requires_grad_()


def test_boundary_mask_marks_both_sides_of_label_transition():
    labels = torch.zeros((1, 4, 4, 4), dtype=torch.long)
    labels[:, 2:] = 1
    boundary = boundary_mask_6n(labels)
    assert boundary[:, 1].all()
    assert boundary[:, 2].all()
    assert not boundary[:, 0].any()
    assert not boundary[:, 3].any()


def test_fastsurfer_gradient_boundary_matches_numpy_gradient_semantics():
    # At the centre of [0, 1, 0], NumPy's centered difference is zero even
    # though both immediate neighbours differ. A 6-neighbour mask marks all
    # three voxels, while FastSurfer's gradient mask marks only the endpoints.
    labels = torch.zeros((1, 3, 2, 2), dtype=torch.long)
    labels[:, 1] = 1
    boundary = fastsurfer_gradient_boundary_mask(labels)
    assert boundary[:, 0].all()
    assert not boundary[:, 1].any()
    assert boundary[:, 2].all()


def test_median_frequency_weights_are_capped_and_favour_rare_class():
    labels = torch.zeros((1, 4, 4, 4), dtype=torch.long)
    labels[:, 0, 0, 0] = 1
    weights = median_frequency_class_weights(labels, 3, max_weight=5)
    assert weights.shape == (1, 3)
    assert weights[0, 1] > weights[0, 0]
    assert weights[0, 1] == 5
    assert weights[0, 2] == 0


def test_synthseg_macro_dice_is_chunk_invariant_and_differentiable():
    labels = torch.arange(64).reshape(1, 4, 4, 4).remainder(3)
    model = _LogitModel()
    logits = _perfect_logits(labels)
    one_chunk = segmentation_loss_from_features(
        model, logits, labels, objective="synthseg_dice", patch_chunk_size=None
    )
    many_chunks = segmentation_loss_from_features(
        model, logits, labels, objective="synthseg_dice", patch_chunk_size=1
    )
    assert torch.allclose(one_chunk.loss, many_chunks.loss, atol=1e-6)
    assert one_chunk.loss < 1e-4
    one_chunk.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_checkpointed_classifier_chunks_match_regular_loss_and_gradients():
    labels = torch.arange(64).reshape(1, 4, 4, 4).remainder(3)
    model = _LogitModel()
    regular_logits = _perfect_logits(labels)
    checkpointed_logits = regular_logits.detach().clone().requires_grad_()
    regular = segmentation_loss_from_features(
        model,
        regular_logits,
        labels,
        objective="fastsurfer_combined",
        patch_chunk_size=1,
    )
    checkpointed = segmentation_loss_from_features(
        model,
        checkpointed_logits,
        labels,
        objective="fastsurfer_combined",
        patch_chunk_size=1,
        checkpoint_classifier_chunks=True,
    )
    assert torch.allclose(regular.loss, checkpointed.loss, atol=1e-6)
    regular.loss.backward()
    checkpointed.loss.backward()
    assert torch.allclose(regular_logits.grad, checkpointed_logits.grad, atol=1e-6)


def test_fastsurfer_combined_reports_components_and_prediction():
    labels = torch.arange(64).reshape(1, 4, 4, 4).remainder(3)
    model = _LogitModel()
    logits = _perfect_logits(labels)
    result = segmentation_loss_from_features(
        model,
        logits,
        labels,
        objective="fastsurfer_combined",
        patch_chunk_size=1,
        return_prediction=True,
    )
    assert torch.allclose(result.loss, result.weighted_ce + result.macro_dice_loss)
    assert torch.equal(result.prediction.long(), labels)
    assert result.ce < 1e-4


def test_fastsurfer_v254_3d_matches_reference_channel_reduction():
    labels = torch.arange(128).reshape(2, 4, 4, 4).remainder(3)
    model = _LogitModel()
    logits = _perfect_logits(labels)
    result = segmentation_loss_from_features(
        model,
        logits,
        labels,
        objective="fastsurfer_combined_v254_3d",
        patch_chunk_size=1,
    )

    probabilities = torch.softmax(logits.float(), dim=1)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=3).movedim(-1, 1)
    numerator = 2 * (probabilities * one_hot).sum(dim=(0, 2, 3, 4))
    denominator = (probabilities + one_hot).sum(dim=(0, 2, 3, 4)) + 0.001
    expected_dice_loss = 1 - (numerator / denominator).sum() / 3
    assert torch.allclose(result.macro_dice_loss, expected_dice_loss, atol=1e-6)
    assert torch.allclose(result.loss, result.weighted_ce + expected_dice_loss, atol=1e-6)


def test_family_dice_averages_families_before_weighting():
    labels = torch.arange(64).reshape(1, 4, 4, 4).remainder(3)
    model = _LogitModel()
    logits = _perfect_logits(labels)
    result = segmentation_loss_from_features(
        model,
        logits,
        labels,
        objective="ce_family_dice",
        class_groups={"aparc": [1], "aseg": [2]},
        group_weights={"aparc": 1.0, "aseg": 2.0},
        include_background=False,
    )
    assert set(result.group_dice) == {"aparc", "aseg"}
    assert result.group_dice["aparc"] > 0.999
    assert result.group_dice["aseg"] > 0.999


def test_training_runtime_global_loss_uses_explicit_objective_callback():
    model = _CallbackModel()
    image = torch.ones((1, 4, 4, 4))
    labels = torch.zeros_like(image, dtype=torch.long)
    calls = []

    def objective_callback(model_, features, labels_, patch_chunk_size):
        calls.append((model_, patch_chunk_size, tuple(labels_.shape)))
        return features.mean()

    loss = batch_loss_global(
        model,
        image,
        labels,
        patch_chunk_size=7,
        patch_size=(2, 2, 2),
        loss_fn=objective_callback,
    )
    loss.backward()

    assert calls == [(model, 7, (1, 4, 4, 4))]
    assert torch.allclose(loss, torch.tensor(2.0))
    assert torch.allclose(model.scale.grad, torch.tensor(1.0))
