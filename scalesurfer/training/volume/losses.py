"""Chunked segmentation objectives for full-resolution ScaleSurfer training.

The classifier has 118 channels over a 256^3 volume, so materialising one
dense logit tensor is unnecessarily expensive.  These objectives accumulate
cross-entropy and soft-Dice sufficient statistics over classifier chunks while
preserving one full-volume Dice calculation (rather than averaging Dice over
chunks).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .utils import patches_to_volume, volume_to_patches


SUPPORTED_SEGMENTATION_OBJECTIVES = (
    "ce",
    "synthseg_dice",
    "ce_synthseg_dice",
    "fastsurfer_combined",
    "fastsurfer_combined_v254_3d",
    "ce_family_dice",
)


@dataclass
class SegmentationLossResult:
    """Differentiable loss components and an optional hard prediction."""

    loss: torch.Tensor
    ce: torch.Tensor
    weighted_ce: torch.Tensor
    macro_dice_loss: torch.Tensor
    soft_dice_per_class: torch.Tensor
    group_dice: dict[str, torch.Tensor]
    prediction: torch.Tensor | None = None

    def scalars(self) -> dict[str, float]:
        out = {
            "loss": float(self.loss.detach()),
            "ce": float(self.ce.detach()),
            "weighted_ce": float(self.weighted_ce.detach()),
            "macro_soft_dice": float(1.0 - self.macro_dice_loss.detach()),
        }
        out.update({f"soft_dice_{key}": float(value.detach()) for key, value in self.group_dice.items()})
        return out


def boundary_mask_6n(labels: torch.Tensor) -> torch.Tensor:
    """Return voxels touching a differently labelled 6-connected neighbour."""

    if labels.ndim != 4:
        raise ValueError(f"labels must have shape [B,D,H,W], got {tuple(labels.shape)}")
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    for axis in (1, 2, 3):
        left = [slice(None)] * 4
        right = [slice(None)] * 4
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        different = labels[tuple(left)] != labels[tuple(right)]
        boundary[tuple(left)] |= different
        boundary[tuple(right)] |= different
    return boundary


def fastsurfer_gradient_boundary_mask(labels: torch.Tensor) -> torch.Tensor:
    """Match FastSurfer v2.5.4's ``np.gradient(label) != 0`` edge mask.

    FastSurfer creates this mask on each complete 3D mapped segmentation before
    extracting 2D training slices.  NumPy uses centered differences internally
    and one-sided differences at each volume boundary; reproducing that detail
    matters because it is not equivalent to a 6-connected transition mask.
    """

    if labels.ndim != 4:
        raise ValueError(f"labels must have shape [B,D,H,W], got {tuple(labels.shape)}")
    values = labels.float()
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    for axis in (1, 2, 3):
        if int(labels.shape[axis]) < 2:
            continue
        gradient = torch.zeros_like(values)

        first = [slice(None)] * 4
        second = [slice(None)] * 4
        first[axis] = 0
        second[axis] = 1
        gradient[tuple(first)] = values[tuple(second)] - values[tuple(first)]

        last = [slice(None)] * 4
        previous = [slice(None)] * 4
        last[axis] = -1
        previous[axis] = -2
        gradient[tuple(last)] = values[tuple(last)] - values[tuple(previous)]

        if int(labels.shape[axis]) > 2:
            interior = [slice(None)] * 4
            ahead = [slice(None)] * 4
            behind = [slice(None)] * 4
            interior[axis] = slice(1, -1)
            ahead[axis] = slice(2, None)
            behind[axis] = slice(None, -2)
            gradient[tuple(interior)] = (
                values[tuple(ahead)] - values[tuple(behind)]
            ) / 2.0
        boundary |= gradient != 0
    return boundary


def median_frequency_class_weights(
    labels: torch.Tensor,
    n_classes: int,
    *,
    max_weight: float = 5.0,
) -> torch.Tensor:
    """FastSurfer-style per-volume median-frequency weights.

    Only classes present in a volume participate in its median.  Missing
    classes receive zero because no target voxel can gather their weight.
    """

    if labels.ndim != 4:
        raise ValueError(f"labels must have shape [B,D,H,W], got {tuple(labels.shape)}")
    rows = []
    for target in labels:
        counts = torch.bincount(target.reshape(-1).long(), minlength=int(n_classes)).float()
        present = counts > 0
        weights = torch.zeros_like(counts)
        # NumPy (used by FastSurfer) averages the two central values for an
        # even-length vector; torch.median returns the lower one.
        median = torch.quantile(counts[present], 0.5)
        weights[present] = (median / counts[present]).clamp(max=float(max_weight))
        rows.append(weights)
    return torch.stack(rows, dim=0)


def _normalise_indices(
    indices: Sequence[int] | torch.Tensor | None,
    *,
    n_classes: int,
    device: torch.device,
    include_background: bool,
) -> torch.Tensor:
    if indices is None:
        start = 0 if include_background else 1
        out = torch.arange(start, int(n_classes), device=device, dtype=torch.long)
    else:
        out = torch.as_tensor(indices, device=device, dtype=torch.long).reshape(-1)
        if not include_background:
            out = out[out != 0]
    if out.numel() == 0:
        raise ValueError("Dice class selection is empty")
    if int(out.min()) < 0 or int(out.max()) >= int(n_classes):
        raise ValueError(f"Dice class indices must be within [0, {int(n_classes) - 1}]")
    return torch.unique(out, sorted=True)


def segmentation_loss_from_features(
    model,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    patch_chunk_size: int | None = 96,
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
    dice_class_indices: Sequence[int] | torch.Tensor | None = None,
    include_background: bool = True,
    class_groups: Mapping[str, Sequence[int] | torch.Tensor] | None = None,
    group_weights: Mapping[str, float] | None = None,
    max_class_weight: float = 5.0,
    edge_weight: float = 5.0,
    epsilon: float | None = None,
    return_prediction: bool = False,
    checkpoint_classifier_chunks: bool = False,
) -> SegmentationLossResult:
    """Compute CE, macro Dice, or released-comparator-inspired objectives.

    ``synthseg_dice`` uses the squared-probability denominator from SynthSeg.
    ``fastsurfer_combined`` is the original ScaleSurfer analogue: it uses
    linear-denominator soft Dice plus CE weighted by capped per-volume median
    frequency and a 6-neighbour boundary bonus. It is retained unchanged for
    reproducibility. ``fastsurfer_combined_v254_3d`` more faithfully translates
    FastSurfer v2.5.4 to 3D: Dice is pooled over batch and space, its 0.001
    epsilon is denominator-only, and the edge map reproduces ``np.gradient``.
    ``ce_family_dice`` averages Dice inside named groups before applying group
    weights; this prevents a family with more labels from dominating.
    ``checkpoint_classifier_chunks`` recomputes each classifier/softmax chunk
    during backward so full-volume Dice does not retain one probability tensor
    per chunk. It changes training memory/runtime, not the objective.
    """

    objective = str(objective).strip().lower()
    if objective not in SUPPORTED_SEGMENTATION_OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}; expected one of {SUPPORTED_SEGMENTATION_OBJECTIVES}"
        )
    if getattr(model, "task_type", None) != "classification":
        raise ValueError("Segmentation objectives require a classification model")
    if labels.ndim != 4:
        raise ValueError(f"labels must have shape [B,D,H,W], got {tuple(labels.shape)}")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels have different batch sizes")

    labels = labels.long()
    n_classes = int(model.n_classes)
    batch_size = int(labels.shape[0])
    labels_patch = volume_to_patches(labels, model.patch_size)
    patch_features = model.features_to_patch_features(features)

    use_weighted_ce = objective in {
        "fastsurfer_combined",
        "fastsurfer_combined_v254_3d",
    }
    exact_fastsurfer_v254 = objective == "fastsurfer_combined_v254_3d"
    class_weights = None
    boundary_patch = None
    if use_weighted_ce:
        class_weights = median_frequency_class_weights(
            labels, n_classes, max_weight=max_class_weight
        )
        if float(edge_weight) != 0:
            edge_mask = (
                fastsurfer_gradient_boundary_mask(labels)
                if exact_fastsurfer_v254
                else boundary_mask_6n(labels)
            )
            boundary_patch = volume_to_patches(edge_mask, model.patch_size)

    zero = features.new_zeros((), dtype=torch.float32)
    ce_sum = zero
    weighted_ce_sum = zero
    n_voxels = 0
    intersection = features.new_zeros((batch_size, n_classes), dtype=torch.float32)
    target_sum = features.new_zeros((batch_size, n_classes), dtype=torch.float32)
    prediction_sum = features.new_zeros((batch_size, n_classes), dtype=torch.float32)
    prediction_square_sum = features.new_zeros((batch_size, n_classes), dtype=torch.float32)
    prediction_patches = [] if return_prediction else None

    n_patches = int(patch_features.shape[1])
    chunk_size = n_patches if patch_chunk_size is None else int(patch_chunk_size)
    if chunk_size <= 0:
        raise ValueError("patch_chunk_size must be positive or None")

    for start in range(0, n_patches, chunk_size):
        end = min(start + chunk_size, n_patches)
        chunk_features = patch_features[:, start:end]
        target = labels_patch[:, start:end].long()
        target_by_batch = target.reshape(batch_size, -1)
        target_sum = target_sum + torch.zeros_like(target_sum).scatter_add(
            1, target_by_batch, torch.ones_like(target_by_batch, dtype=torch.float32)
        )

        voxel_weights = None
        if use_weighted_ce:
            voxel_weights = class_weights.gather(1, target_by_batch).reshape_as(target)
            if boundary_patch is not None:
                voxel_weights = voxel_weights + float(edge_weight) * boundary_patch[:, start:end].float()

        def chunk_stats_from_logits(chunk_logits, chunk_target, chunk_weights):
            flat_logits = chunk_logits.reshape(-1, n_classes)
            flat_target = chunk_target.reshape(-1)
            ce_map = F.cross_entropy(
                flat_logits, flat_target, reduction="none"
            ).reshape_as(chunk_target).float()
            chunk_ce = ce_map.sum()
            chunk_weighted_ce = (
                chunk_ce if chunk_weights.numel() == 0 else (ce_map * chunk_weights).sum()
            )

            probabilities = torch.softmax(chunk_logits.float(), dim=-1).reshape(
                batch_size, -1, n_classes
            )
            target_flat = chunk_target.reshape(batch_size, -1)
            correct_probability = probabilities.gather(
                2, target_flat.unsqueeze(-1)
            ).squeeze(-1)
            chunk_intersection = torch.zeros_like(intersection).scatter_add(
                1, target_flat, correct_probability
            )
            return (
                chunk_ce,
                chunk_weighted_ce,
                chunk_intersection,
                probabilities.sum(dim=1),
                probabilities.square().sum(dim=1),
            )

        def differentiable_chunk_stats(chunk, chunk_target, chunk_weights):
            return chunk_stats_from_logits(
                model.classifier(chunk), chunk_target, chunk_weights
            )

        empty_weights = features.new_empty((0,), dtype=torch.float32)
        weights_arg = voxel_weights if voxel_weights is not None else empty_weights
        checkpoint_chunk = (
            bool(checkpoint_classifier_chunks)
            and torch.is_grad_enabled()
            and bool(chunk_features.requires_grad)
            and not return_prediction
        )
        if checkpoint_chunk:
            chunk_outputs = checkpoint(
                differentiable_chunk_stats,
                chunk_features,
                target,
                weights_arg,
                use_reentrant=False,
            )
            logits = None
        else:
            logits = model.classifier(chunk_features)
            chunk_outputs = chunk_stats_from_logits(logits, target, weights_arg)

        chunk_ce, chunk_weighted_ce, chunk_intersection, chunk_prediction, chunk_prediction_square = (
            chunk_outputs
        )
        ce_sum = ce_sum + chunk_ce
        weighted_ce_sum = weighted_ce_sum + chunk_weighted_ce
        intersection = intersection + chunk_intersection
        prediction_sum = prediction_sum + chunk_prediction
        prediction_square_sum = prediction_square_sum + chunk_prediction_square
        n_voxels += int(target.numel())

        if prediction_patches is not None:
            assert logits is not None
            prediction_patches.append(logits.argmax(dim=-1).to(torch.uint8))

    if n_voxels == 0:
        raise ValueError("Cannot compute a segmentation loss for an empty target")
    ce = ce_sum / n_voxels
    weighted_ce = weighted_ce_sum / n_voxels

    if objective in {"synthseg_dice", "ce_synthseg_dice", "ce_family_dice"}:
        denominator = prediction_square_sum + target_sum
    else:
        denominator = prediction_sum + target_sum
    if exact_fastsurfer_v254:
        # FastSurfer sums N,H,W before calculating a channel Dice, uses a
        # denominator-only epsilon, and then averages channels. Keep a leading
        # singleton dimension so downstream class/group selection stays shared.
        smoothing = 0.001 if epsilon is None else float(epsilon)
        pooled_intersection = intersection.sum(dim=0, keepdim=True)
        pooled_denominator = denominator.sum(dim=0, keepdim=True)
        soft_dice = (2.0 * pooled_intersection) / (pooled_denominator + smoothing)
    else:
        smoothing = 1e-5 if epsilon is None else float(epsilon)
        soft_dice = (2.0 * intersection + smoothing) / (denominator + smoothing)

    selected = _normalise_indices(
        dice_class_indices,
        n_classes=n_classes,
        device=features.device,
        include_background=include_background,
    )
    macro_dice_loss = 1.0 - soft_dice.index_select(1, selected).mean()

    group_dice: dict[str, torch.Tensor] = {}
    group_loss = None
    if class_groups:
        weighted_group_losses = []
        weights = []
        for name, indices in class_groups.items():
            group_indices = _normalise_indices(
                indices,
                n_classes=n_classes,
                device=features.device,
                include_background=include_background,
            )
            dice_value = soft_dice.index_select(1, group_indices).mean()
            group_dice[str(name)] = dice_value
            weight = float((group_weights or {}).get(str(name), 1.0))
            if weight < 0:
                raise ValueError("group weights must be non-negative")
            weighted_group_losses.append(weight * (1.0 - dice_value))
            weights.append(weight)
        if sum(weights) <= 0:
            raise ValueError("At least one family Dice weight must be positive")
        group_loss = sum(weighted_group_losses) / sum(weights)

    if objective == "ce":
        loss = ce
    elif objective == "synthseg_dice":
        loss = float(dice_weight) * macro_dice_loss
    elif objective == "ce_synthseg_dice":
        loss = float(ce_weight) * ce + float(dice_weight) * macro_dice_loss
    elif objective in {"fastsurfer_combined", "fastsurfer_combined_v254_3d"}:
        loss = float(ce_weight) * weighted_ce + float(dice_weight) * macro_dice_loss
    else:
        if group_loss is None:
            raise ValueError("ce_family_dice requires non-empty class_groups")
        macro_dice_loss = group_loss
        loss = float(ce_weight) * ce + float(dice_weight) * group_loss

    prediction = None
    if prediction_patches is not None:
        prediction_patch = torch.cat(prediction_patches, dim=1)
        prediction = patches_to_volume(
            prediction_patch,
            tuple(int(value) for value in labels.shape[1:]),
            patch_size=model.patch_size,
        )

    return SegmentationLossResult(
        loss=loss,
        ce=ce,
        weighted_ce=weighted_ce,
        macro_dice_loss=macro_dice_loss,
        soft_dice_per_class=soft_dice,
        group_dice=group_dice,
        prediction=prediction,
    )
