"""Training loop for :class:`SurfaceNet`."""

from __future__ import annotations

import os

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_TENSORS_ROOT,
    PreparedSubject,
    SurfaceSubjectDataset,
    collate_list,
    prepare_batch,
    surface_split,
)
from .geometry import HEMIS, sample_points_on_mesh
from .losses import DEFAULT_LOSS_WEIGHTS, label_chamfer_loss, surface_losses, thickness_loss, white_pial_hinge
from .model import SURFACE_ORDER, SurfaceNet, SurfaceNetConfig
from .template import DEFAULT_TEMPLATE_PATH, SurfaceTemplate, load_template


@dataclass
class TrainConfig:
    output_dir: str = "docs/notebooks/02_surface/checkpoints_surface/run"
    epochs: int = 60
    batch_size: int = 2
    lr: float = 1e-4
    min_lr: float = 1e-6
    warmup_steps: int = 300
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 4
    seed: int = 1337
    gt_points_final: int = 100_000       # GT samples used as reference (pred -> GT)
    gt_points_intermediate: int = 30_000
    gt_queries_final: int = 40_000       # GT samples queried in the GT -> pred direction
    gt_queries_intermediate: int = 15_000
    pred_samples_final: int = 20_000
    pred_samples_intermediate: int = 0
    early_stopping_patience: int = 15    # epochs without validation improvement
    chamfer_mode: str = "mesh"           # "mesh": exact point-to-surface distances; "points": point-cloud Chamfer
    label_chamfer_weight: float = 0.0
    thickness_weight: float = 0.0        # supervise predicted white->pial distance with FreeSurfer ?h.thickness
    select_thickness_weight: float = 0.0  # checkpoint selection / early stopping on val ASSD + w * val thickness MAE
    thickness_samples: int = 0           # vertices per hemisphere for the training thickness loss (0 = all; validation always uses all)    # anchors template vertices to their own DK parcel on the subject's surface (final stage)
    val_sif_subjects: int = 4            # validation subjects on which self-intersecting faces are counted each epoch
    edge_ratio_weight: float = 0.0       # edge-length change relative to the template
    edge_ratio_hinge_hi: float | None = None  # when set, only ratios above/below the hinges are penalised
    edge_ratio_hinge_lo: float | None = None
    stage_weights: str = "linear"       # "linear" => (s+1)/S, "final" => last stage only
    hinge_margin: float = 0.5
    loss_weights: dict = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))
    augment: bool = True
    max_train_subjects: int | None = None
    max_val_subjects: int | None = None
    val_every: int = 1
    log_every: int = 20
    tensors_root: str = str(DEFAULT_TENSORS_ROOT)
    cache_root: str = str(DEFAULT_CACHE_ROOT)
    template_path: str = str(DEFAULT_TEMPLATE_PATH)
    split_file: str | None = None       # reuse a previous run's split.json (keeps val/test fixed when adding data)
    extra_train_root: str | None = None  # tensors root with additional training subjects (all cached ones are added to train)
    resume: str | None = None
    init_from: str | None = None        # warm start: load matching model weights only (new blocks stay fresh)
    max_steps: int | None = None        # debugging only

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def compute_step_losses(
    outputs: dict[str, list[torch.Tensor]],
    prepared: PreparedSubject,
    template: SurfaceTemplate,
    cfg: TrainConfig,
    *,
    batch_index: int | None = None,
    generator: torch.Generator | None = None,
    full_thickness: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted multi-stage loss for one subject; returns (total, logged scalars).

    ``outputs`` may hold batched ``(B, N, 3)`` stages; ``batch_index`` selects
    the subject that ``prepared`` describes.
    """
    if batch_index is not None:
        outputs = {name: [stage[batch_index] for stage in stages] for name, stages in outputs.items()}
    weights = cfg.loss_weights
    n_stages = len(next(iter(outputs.values())))
    total = outputs[SURFACE_ORDER[0]][0].new_zeros(())
    logs: dict[str, float] = {}
    gt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for stage in range(n_stages):
        final = stage == n_stages - 1
        if cfg.stage_weights == "final" and not final:
            continue
        sw = 1.0 if (final or cfg.stage_weights == "final") else (stage + 1) / n_stages
        n_gt = cfg.gt_points_final if final else cfg.gt_points_intermediate
        n_gt_q = cfg.gt_queries_final if final else cfg.gt_queries_intermediate
        n_pred = cfg.pred_samples_final if final else cfg.pred_samples_intermediate
        for name in SURFACE_ORDER:
            hemi = name[:2]
            topo = template[hemi].topology
            key = (name, n_gt)
            if key not in gt_cache:
                mesh = prepared.gt[name]
                gt_cache[key] = sample_points_on_mesh(mesh["vertices"], mesh["faces"], n_gt, generator=generator)
            gt_pts, gt_n = gt_cache[key]
            mesh = prepared.gt[name]
            gt_mesh = (mesh["vertices"], mesh["faces"], mesh["vertex_faces"]) if cfg.chamfer_mode == "mesh" else None
            terms = surface_losses(
                outputs[name][stage],
                topo,
                gt_pts,
                gt_n,
                reference_vertices=prepared.init_vertices[name],
                n_samples=n_pred,
                n_gt_queries=min(n_gt_q, n_gt),
                generator=generator,
                gt_mesh=gt_mesh,
                edge_ratio_hinges=(cfg.edge_ratio_hinge_hi, cfg.edge_ratio_hinge_lo) if (cfg.edge_ratio_hinge_hi or cfg.edge_ratio_hinge_lo) else None,
            )
            if final and cfg.label_chamfer_weight > 0 and "labels" in mesh:
                lab_loss, lab_dist = label_chamfer_loss(outputs[name][stage], template[hemi].aparc, mesh["vertices"], mesh["labels"])
                total = total + cfg.label_chamfer_weight * lab_loss
                logs[f"label_dist/{name}"] = float(lab_dist)
            for term, value in terms.items():
                if term == "assd":
                    if final:
                        logs[f"assd/{name}"] = float(value)
                    continue
                w = weights.get(term, 0.0)
                if w:
                    total = total + sw * w * value
                if final:
                    logs[f"{term}/{name}"] = float(value)
        for hemi in HEMIS:
            hinge = white_pial_hinge(
                outputs[f"{hemi}.white"][stage], outputs[f"{hemi}.pial"][stage], template[hemi].topology, margin=cfg.hinge_margin
            )
            total = total + sw * weights.get("hinge", 0.0) * hinge
            gt_white = prepared.gt[f"{hemi}.white"]
            if final and cfg.thickness_weight > 0 and "thickness" in gt_white:
                cortex = template[hemi].cortex
                mask = cortex.to(outputs[f"{hemi}.white"][stage].device) if cortex.shape[0] == outputs[f"{hemi}.white"][stage].shape[0] else None
                th_loss, th_err = thickness_loss(
                    outputs[f"{hemi}.white"][stage], outputs[f"{hemi}.pial"][stage], template[hemi].topology,
                    gt_white["vertices"], gt_white["thickness"], mask=mask,
                    n_samples=None if (full_thickness or not cfg.thickness_samples) else int(cfg.thickness_samples),
                )
                total = total + cfg.thickness_weight * th_loss
                logs[f"thick_err/{hemi}"] = float(th_err)
            if final:
                logs[f"hinge/{hemi}"] = float(hinge)
    logs["loss"] = float(total)
    logs["assd/mean"] = float(np.mean([v for k, v in logs.items() if k.startswith("assd/")]))
    return total, logs


def cosine_lr(step: int, total_steps: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: SurfaceNet, loader: DataLoader, template: SurfaceTemplate, cfg: TrainConfig, device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    sif_values: list[float] = []
    topos = {hemi: template[hemi].topology for hemi in HEMIS}
    for samples in loader:
        batch = prepare_batch(samples, template, crop_shape=model.cfg.crop_shape, device=device, augment=False)
        outputs = model(batch.volume, batch.crop_origin, batch.init_vertices, topos, return_trajectory=False)
        for i, prepared in enumerate(batch.subjects):
            _, logs = compute_step_losses(outputs, prepared, template, cfg, batch_index=i, full_thickness=True)
            for key, value in logs.items():
                sums[key] = sums.get(key, 0.0) + value
            if n < cfg.val_sif_subjects:
                try:
                    from .metrics import self_intersecting_faces

                    for name in SURFACE_ORDER:
                        faces = template[name[:2]].faces.cpu().numpy()
                        sif_values.append(self_intersecting_faces(outputs[name][-1][i].detach().cpu().numpy(), faces)[1])
                except Exception as exc:  # pymeshlab missing or failing must not stop training
                    print(f"[surface-train] self-intersection check skipped: {exc}")
            n += 1
    model.train()
    out = {key: value / max(1, n) for key, value in sums.items()}
    if sif_values:
        out["sif_pct"] = float(np.mean(sif_values))
    return out


def save_checkpoint(path: Path, model: SurfaceNet, optimizer, step: int, epoch: int, best: float, cfg: TrainConfig, history: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.cfg.to_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": int(step),
            "epoch": int(epoch),
            "best_val_assd": float(best),
            "train_config": cfg.to_dict(),
            "history": history,
        },
        tmp,
    )
    tmp.replace(path)


def train(model_cfg: SurfaceNetConfig, cfg: TrainConfig, device: str = "cuda") -> Path:
    set_seed(cfg.seed)
    if cfg.edge_ratio_weight:
        cfg.loss_weights["edge_ratio"] = float(cfg.edge_ratio_weight)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps({"model": model_cfg.to_dict(), "train": cfg.to_dict()}, indent=2))

    template = load_template(cfg.template_path, device=device)
    if int(model_cfg.template_subdivisions) > 0:
        template = template.subdivided(int(model_cfg.template_subdivisions))
        print(f"[surface-train] template subdivided x{model_cfg.template_subdivisions}: {template['lh'].n_vertices} vertices per surface")
    if cfg.split_file:
        split = {k: list(v) for k, v in json.loads(Path(cfg.split_file).read_text()).items() if k in ("train", "val", "test")}
    else:
        split = surface_split(cfg.tensors_root, cfg.cache_root, seed=cfg.seed)
    tensors_roots = [cfg.tensors_root]
    if cfg.extra_train_root:
        # one or several roots (os.pathsep-separated); extra subjects only ever join the training set
        held_out = set(split["val"]) | set(split["test"])
        held_out_ds = {s.split("__")[0] for s in held_out}
        extra_all: list[str] = []
        for root in str(cfg.extra_train_root).split(os.pathsep):
            extra_root = Path(root)
            extra = sorted(
                p.name for p in extra_root.iterdir()
                if p.is_dir() and (p / "mri" / "orig.pt").exists() and all((Path(cfg.cache_root) / p.name / f).exists() for f in ("surfaces.pt", "aparc+aseg_pred.pt"))
                and p.name not in held_out and p.name.split("__")[0] not in held_out_ds and p.name not in split["train"] and p.name not in extra_all
            )
            extra_all += extra
            tensors_roots.append(str(extra_root))
            print(f"[surface-train] added {len(extra)} extra training subjects from {extra_root}")
        split["train"] = split["train"] + extra_all
        split["extra_train"] = extra_all
    train_ids = split["train"][: cfg.max_train_subjects] if cfg.max_train_subjects else split["train"]
    val_ids = split["val"][: cfg.max_val_subjects] if cfg.max_val_subjects else split["val"]
    (out_dir / "split.json").write_text(json.dumps({**split, "train_used": train_ids, "val_used": val_ids}, indent=2))
    cpu_template = load_template(cfg.template_path)  # placement only needs the reference extents, not the subdivided mesh
    train_ds = SurfaceSubjectDataset(train_ids, tensors_root=tensors_roots, cache_root=cfg.cache_root, template=cpu_template)
    val_ds = SurfaceSubjectDataset(val_ids, tensors_root=tensors_roots, cache_root=cfg.cache_root, template=cpu_template)
    loader_kwargs = dict(batch_size=max(1, int(cfg.batch_size)), collate_fn=collate_list, num_workers=cfg.num_workers, pin_memory=True)
    if cfg.num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) >= 2 * cfg.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    print(f"[surface-train] train={len(train_ds)} val={len(val_ds)} device={device} out={out_dir}")

    model = SurfaceNet(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[surface-train] parameters: {n_params / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    step, start_epoch, best = 0, 0, float("inf")
    best_epoch = -1
    history: list[dict] = []
    if cfg.init_from and not cfg.resume:
        init = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        state = init["model_state"] if "model_state" in init else init
        own = model.state_dict()
        compatible = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in compatible]
        model.load_state_dict(compatible, strict=False)
        print(f"[surface-train] warm start from {cfg.init_from}: {len(compatible)} tensors loaded, {len(missing)} left at init")
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        step, start_epoch, best = int(ckpt["step"]), int(ckpt["epoch"]) + 1, float(ckpt["best_val_assd"])
        history = list(ckpt.get("history", []))
        print(f"[surface-train] resumed from {cfg.resume} at epoch {start_epoch} step {step}")

    topos = {hemi: template[hemi].topology for hemi in HEMIS}
    rng = np.random.default_rng(cfg.seed)
    log_path = out_dir / "log.jsonl"
    model.train()
    for epoch in range(start_epoch, cfg.epochs):
        t_epoch = time.time()
        running: dict[str, float] = {}
        n_running = 0
        window: list[dict[str, float]] = []
        for samples in train_loader:
            lr = cosine_lr(step, total_steps, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            t0 = time.time()
            batch = prepare_batch(samples, template, crop_shape=model.cfg.crop_shape, device=device, augment=cfg.augment, rng=rng)
            outputs = model(batch.volume, batch.crop_origin, batch.init_vertices, topos)
            loss = None
            logs_batch: list[dict[str, float]] = []
            for i, prepared in enumerate(batch.subjects):
                loss_i, logs_i = compute_step_losses(outputs, prepared, template, cfg, batch_index=i)
                loss = loss_i if loss is None else loss + loss_i
                logs_batch.append(logs_i)
            loss = loss / len(batch.subjects)
            if not torch.isfinite(loss):
                print(f"[surface-train] non-finite loss on {[s.subject for s in samples]}; skipping step")
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1
            n_running += 1
            logs = {k: float(np.mean([l[k] for l in logs_batch])) for k in logs_batch[0]}
            logs["grad_norm"] = float(grad_norm)
            logs["step_time"] = time.time() - t0
            for key, value in logs.items():
                running[key] = running.get(key, 0.0) + value
            window.append(logs)
            if step % cfg.log_every == 0:
                recent = window[-cfg.log_every:]
                avg = {k: float(np.mean([r[k] for r in recent])) for k in recent[0]}
                print(
                    f"[surface-train] ep {epoch} step {step} lr {lr:.2e} loss {avg['loss']:.4f} "
                    f"assd {avg['assd/mean']:.3f} chamfer(lh.white) {avg['chamfer/lh.white']:.4f} "
                    f"hinge {avg['hinge/lh']:.4f} {avg['step_time']:.2f}s/step ({cfg.batch_size} subj)",
                    flush=True,
                )
            if cfg.max_steps and step >= cfg.max_steps:
                break
        epoch_avg = {k: v / max(1, n_running) for k, v in running.items()}
        record = {"epoch": epoch, "step": step, "lr": lr, "epoch_time": time.time() - t_epoch, "train": epoch_avg}
        if (epoch + 1) % cfg.val_every == 0 or epoch == cfg.epochs - 1 or (cfg.max_steps and step >= cfg.max_steps):
            val = evaluate(model, val_loader, template, cfg, device)
            record["val"] = val
            val_assd = val["assd/mean"]
            thick_keys = [k for k in val if k.startswith("thick_err/")]
            val_thick = float(np.mean([val[k] for k in thick_keys])) if thick_keys else None
            val_score = val_assd + (cfg.select_thickness_weight * val_thick if (cfg.select_thickness_weight and val_thick is not None) else 0.0)
            record["val_score"] = val_score
            print(
                f"[surface-train] epoch {epoch} done in {record['epoch_time']/60:.1f} min | train assd {epoch_avg['assd/mean']:.3f} "
                f"| val assd {val_assd:.3f} (" + " ".join(f"{n}={val[f'assd/{n}']:.3f}" for n in SURFACE_ORDER) + ")"
                + (f" | sif {val['sif_pct']:.2f}%" if "sif_pct" in val else "")
                + (f" | label dist {np.mean([v for k, v in val.items() if k.startswith('label_dist/')]):.3f}" if any(k.startswith("label_dist/") for k in val) else "")
                + (f" | thick err {val_thick:.3f}" if val_thick is not None else "")
                + (f" | score {val_score:.4f}" if cfg.select_thickness_weight else ""),
                flush=True,
            )
            if val_score < best:
                best = val_score
                best_epoch = epoch
                save_checkpoint(out_dir / "surfacenet_best.pt", model, optimizer, step, epoch, best, cfg, history + [record])
            record["best_val_assd"] = best
            record["best_epoch"] = best_epoch
        history.append(record)
        with open(log_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        save_checkpoint(out_dir / "surfacenet_last.pt", model, optimizer, step, epoch, best, cfg, history)
        if cfg.max_steps and step >= cfg.max_steps:
            break
        if cfg.early_stopping_patience and best_epoch >= 0 and epoch - best_epoch >= cfg.early_stopping_patience:
            print(f"[surface-train] early stopping: no validation improvement for {cfg.early_stopping_patience} epochs (best {'score' if cfg.select_thickness_weight else 'val assd'} {best:.4f} at epoch {best_epoch})", flush=True)
            break
    print(f"[surface-train] finished; best val assd {best:.4f}; checkpoints in {out_dir}")
    return out_dir / "surfacenet_best.pt"


__all__ = ["TrainConfig", "compute_step_losses", "cosine_lr", "evaluate", "save_checkpoint", "train"]
