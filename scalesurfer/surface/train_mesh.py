"""Training loop for the coarse-to-fine mesh network (``meshnet.MeshNet``).

Curriculum (TopoFit / BrainNet): the output order rises in phases (e.g. ico-5 -> ico-6 -> ico-7);
each phase continues from the previous weights, the learning rate is multiplied by
``lr_phase_decay`` at every phase change, and the mesh-quality weights are relaxed per phase.
From phase ``nll_from_phase`` on, the data term switches from the squared distance (Chamfer) to the
Gaussian NLL with the network's per-vertex sigma (an adaptive, robust data weight).

Data, splits, augmentation and the template placement affine come from the same pipeline as
SurfaceNet (``data.py``); only the template is the fsaverage icosphere (``icosphere.py``).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .collisions import penetration_loss, ray_gaps, self_intersecting_mask
from .data import DEFAULT_CACHE_ROOT, DEFAULT_TENSORS_ROOT, N_INPUT_CHANNELS, SurfaceSubjectDataset, collate_list, prepare_subject, surface_split
from .geometry import HEMIS, apply_affine, sample_points_on_mesh
from .icosphere import ICO_TEMPLATE_PATH, IcoHierarchy, n_vertices
from .losses import nearest_neighbor, thickness_loss
from .inference import segmentation_to_fs_labels
from .mesh_losses import coarse_boost, distance_terms, edge_cv_loss, label_anchor_distance, normal_angle_loss, tangential_only, taubin_loss, triangle_quality_loss
from .meshnet import MeshNet, MeshNetConfig
from .placement import centroid_affine
from .template import DEFAULT_TEMPLATE_PATH, load_template


@dataclass
class MeshTrainConfig:
    output_dir: str = "docs/notebooks/02_surface/checkpoints_surface/meshnet_run"
    phases: str = "5:20000,6:30000,7:50000"   # out_order:steps, ...
    lr: float = 1e-4
    lr_phase_decay: float = 0.5
    warmup_steps: int = 300
    weight_decay: float = 0.01
    grad_clip: float = 10.0
    amp: bool = True                          # bf16 autocast for the volume U-Net only
    pred_samples: int = 100_000
    distance_mode: str = "exact"              # "exact" point-to-triangle | "points" (BrainNet point clouds)
    distance_loss: str = "squared"            # warm-up data term: "squared" (Chamfer) | "l1" (mean distance = ASSD)
    nll: str = "gauss"                        # "gauss" | "laplace"
    gt_points: int = 100_000
    nll_from_phase: int = 1                   # -1: never
    nll_weight: float = 0.5
    chamfer_weight_after_nll: float = 0.0
    beta_nll: float = 0.0
    nll_detach: bool = False                  # NLL on detached distances (sigma only); location from distance_loss at weight 1
    w_taubin_white: float = 40.0
    w_taubin_pial: float = 20.0
    w_edge_white: str = "5,2,1"
    w_edge_pial: str = "2.5,1,0.5"
    w_tri: str = "2.5,1,0.5"
    w_angle: float = 1.0
    w_penetration: float = 0.0                # exact self-intersection penetration depth (collisions.penetration_loss), finest order only
    w_flip_white: float = 0.0                 # fold penalty: mean max(0, -cos(face normal, closest reference face normal)), white surface
    w_flip_pial: float = 0.0
    edge_medial_scale: float = 1.0            # target edge length of the template's medial wall relative to cortex (sqrt(area share / vertex share), ~0.77)
    edge_cortex_only: bool = False            # edge-uniformity term over cortex edges only: lets the medial wall's triangles shrink
    reg_tangential: bool = False              # mesh-quality terms (Taubin, edge, triangle) act only along the surface: gradients projected onto each vertex's tangent plane
    # coarse-mode gradient boost (mesh_losses.coarse_boost): the data term's gradient gets an extra coarse_boost * n * S^k (n . g),
    # its normal component diffused over k = coarse_boost_steps neighbour rounds (64 ~ 7 mm), so whole regions of the wireframe
    # take larger steps along their normals while fine modes keep theirs. Finest order, training only; loss values unchanged.
    coarse_boost: float = 0.0
    coarse_boost_steps: int = 64
    coarse_boost_band_hi: int = 0             # > coarse_boost_steps: boost only the band S^steps - S^band_hi (64 / 256 ~ 7-14 mm)
    # direct column supervision: cross-entropy of each column pass's distribution over its candidate offsets against
    # where the reference boundary of the same bank crosses the column (ray cast along +-normal, only reference faces
    # facing the same way count, so a column is never sent to the opposite bank of a sulcus)
    w_col_ce: float = 0.0
    col_ce_margin: float = 0.5                # targets up to range + margin are clamped to the end bin; farther = no target
    # medial-wall anchor: the template's medial-wall vertices should lie on the subject's medial wall (reference vertices
    # labelled unknown / corpus callosum in labels.pt). Without it ~48 % of them cover real cortex next to the medial wall
    # (temporal pole, entorhinal), crowded and folded, with 3x the cortex error. Hinge: only the part of the distance to
    # the nearest reference medial-wall vertex beyond the margin counts, so the boundary itself is free. Finest order only.
    w_medial_anchor: float = 0.0
    medial_anchor_margin: float = 1.0
    # region anchor: each template cortex vertex should lie in its own Desikan-Killiany region (nearest reference vertex
    # with the same label, labels.pt), hinge beyond the margin. Ties the wireframe to anatomy (only ~69 % of vertices land
    # in their template region otherwise), so outputs are in template correspondence. Finest order only.
    w_region_anchor: float = 0.0
    region_anchor_margin: float = 2.0
    anchor_tangential: bool = False           # both anchors act only along the surface (gradients projected onto each vertex's tangent plane):
                                              # they fix which anatomy a vertex covers, the data term alone sets where the surface is
    thickness_weight: float = 0.0
    thickness_samples: int = 32768
    # vertex-correspondence warm-up (A12): per-phase weight of the squared distance between template vertex i and
    # its sphere.reg-resampled FreeSurfer target (``<cache>/<sid>/corr.pt``, scripts/build_correspondence.py);
    # subjects without corr.pt use the distance terms only. "0" = off.
    corr_weight: str = "0"
    select_thickness_weight: float = 1.0
    augment: bool = True
    placement_noise: bool = False
    val_every: int = 2000
    ckpt_every: int = 0                       # also save meshnet_last.pt every N steps (crash safety); 0 = only at validation
    max_val_subjects: int | None = None
    val_sif_subjects: int = 4
    log_every: int = 20
    num_workers: int = 6
    seed: int = 1337
    tensors_root: str = str(DEFAULT_TENSORS_ROOT)
    cache_root: str = str(DEFAULT_CACHE_ROOT)
    split_file: str | None = None
    extra_train_root: str | None = None
    max_train_subjects: int | None = None
    exclude_subjects_file: str | None = None  # text file of subject ids left out of training (e.g. references screened as not
                                              # matching their image); validation and test are never filtered
    init_from: str | None = None
    resume: str | None = None
    freeze_base: bool = False                 # train only the column refiner(s); the mesh network runs under no_grad
    train_refiners: str = ""                  # with freeze_base: comma list of refiner indices to train (others frozen); "" = all
    # FreeSurfer-version tokens (model n_versions > 0): each training subject is labelled with the version that made its
    # reference surfaces (cache meta.json; no meta = the FreeSurfer 8 tree) and the model gets that token; validation and
    # inference use token 0 (FreeSurfer 8). Subjects of unknown version are left out.
    fs8_share: float = 0.0                    # > 0: sample FreeSurfer 8 subjects with this probability (else uniform over subjects)
    # Balanced sampling (replaces fs8_share when set): a site's sampling mass grows with its subject count only up to
    # site_cap, so one large study counts like one site; version_shares ("8:0.15,7:0.4,6:0.3,5:0.15") fixes the share of
    # each FreeSurfer major version (reference meta.json; none = 8). Sites come from site_map (CSV sid,site), else the
    # sid prefix before "__" (the OpenNeuro dataset).
    site_cap: int = 0
    site_power: float = -1.0  # >= 0: a site's draw mass is n_site ** site_power (0.5 = square root; 1 = no cap), replacing site_cap
    version_shares: str = ""
    site_map: str | None = None
    # site_cycle: same per-subject probabilities as the balanced weights, but a site hands out its subjects in a shuffled
    # cycle (no repeat before every subject of that site was drawn), so a run of N draws covers as many subjects as possible
    site_cycle: bool = False
    # extra validation subjects (CSV sid,group; tensors under extra_val_root). They are validated after the split's own
    # validation subjects and reported per group as "xval/assd_<group>" and "xval/thick_<group>" (medians); assd/median, assd/trimmed, the means, the
    # score and the checkpoint choice stay on the split's validation subjects only, so earlier ceilings keep their meaning
    extra_val_file: str | None = None
    extra_val_root: str | None = None
    version_lr_mult: float = 50.0             # learning-rate multiplier of the (new, zero-initialised) version embeddings

    def to_dict(self) -> dict:
        return asdict(self)

    def phase_list(self) -> list[tuple[int, int]]:
        return [(int(o), int(s)) for o, s in (p.split(":") for p in self.phases.split(","))]


VERSION_TOKENS = {"8": 0, "7": 1, "6": 2, "5": 2}  # FreeSurfer major version -> token (FS5 has 7 subjects: grouped with FS6)


def subject_version(cache_root, sid: str) -> int:
    """Version token of a training subject: 0 = FreeSurfer 8 (no meta.json: the FS8 tree / local FS8 runs), 1 = FS7, 2 = FS6/5,
    -1 = unknown."""
    meta = Path(cache_root) / sid / "meta.json"
    if not meta.exists():
        return 0
    v = str(json.loads(meta.read_text()).get("fs_version", "") or "")
    if v.startswith("freesurfer-local-build-dev-2019"):
        return VERSION_TOKENS["7"]  # 7.0 development build
    return VERSION_TOKENS.get(v[:1], -1)


def subject_major(cache_root, sid: str) -> str:
    """FreeSurfer major version ("8", "7", "6", "5") of a training subject's reference; "?" if unknown."""
    meta = Path(cache_root) / sid / "meta.json"
    if not meta.exists():
        return "8"
    v = str(json.loads(meta.read_text()).get("fs_version", "") or "")
    if v.startswith("freesurfer-local-build-dev-2019"):
        return "7"
    return v[:1] if v[:1] in "5678" and v[:1] else "?"


def balanced_weights(train_ids: list[str], majors: list[str], sites: list[str], site_cap: int, shares: dict[str, float],
                     site_power: float = -1.0) -> np.ndarray:
    """Per-subject sampling weights: within a version, each site gets mass min(n_site, site_cap) (n_site if no cap), or
    n_site ** site_power when site_power >= 0, split equally over its subjects; versions get the given shares (all
    versions present, by mass, when shares is empty)."""
    n = len(train_ids)
    w = np.zeros(n)
    count: dict[tuple[str, str], int] = {}
    for m, s in zip(majors, sites):
        count[(m, s)] = count.get((m, s), 0) + 1
    mass = {k: (float(c) ** site_power if site_power >= 0 else (min(c, site_cap) if site_cap else c)) for k, c in count.items()}
    vmass: dict[str, float] = {}
    for (m, _), x in mass.items():
        vmass[m] = vmass.get(m, 0.0) + x
    total = sum(vmass.values())
    for i, (m, s) in enumerate(zip(majors, sites)):
        share = shares.get(m, 0.0) if shares else vmass[m] / total
        w[i] = share * mass[(m, s)] / vmass[m] / count[(m, s)]
    return w


class SiteCycleSampler(torch.utils.data.Sampler):
    """Draws ``num_samples`` indices per epoch: a group (site) is picked with probability proportional to the summed weight
    of its subjects, then the group's next subject in a shuffled cycle (reshuffled once every subject was drawn). Each
    subject's long-run probability equals its weight (weights within a group must be equal, as in ``balanced_weights``);
    coverage is the most a with-replacement sampler could reach. The cycles carry over between epochs."""

    def __init__(self, weights: np.ndarray, groups: list, num_samples: int, seed: int = 0):
        w = np.asarray(weights, float)
        self.num_samples = int(num_samples)
        self.rng = np.random.default_rng(seed)
        members: dict = {}
        for i, (g, x) in enumerate(zip(groups, w)):
            if x > 0:
                members.setdefault(g, []).append(i)
        self.groups = list(members)
        self.members = [np.asarray(members[g]) for g in self.groups]
        mass = np.array([w[m].sum() for m in self.members])
        self.p = mass / mass.sum()
        self.queues = [self.rng.permutation(m).tolist() for m in self.members]
        self._skip = 0

    def __len__(self) -> int:
        return self.num_samples

    def fast_forward(self, n: int) -> None:
        """Advance as if ``n`` indices had been drawn (a resume at step n: one sample per step). The sequence depends only on
        the seed, so the indices that follow equal those of an uninterrupted run."""
        epochs, self._skip = divmod(int(n), self.num_samples)
        for _ in range(epochs):
            for _ in self._draw(0):
                pass

    def __iter__(self):
        skip, self._skip = self._skip, 0
        return self._draw(skip)

    def _draw(self, skip: int):
        for i, k in enumerate(self.rng.choice(len(self.groups), size=self.num_samples, p=self.p)):
            if not self.queues[k]:
                self.queues[k] = self.rng.permutation(self.members[k]).tolist()
            j = int(self.queues[k].pop())
            if i >= skip:
                yield j


def _per_phase(spec: str, phase: int) -> float:
    vals = [float(v) for v in str(spec).split(",")]
    return vals[min(phase, len(vals) - 1)]


class IcoTemplate:
    """fsaverage icosphere template: smoothed white per hemisphere (tkr mm), DK labels, cortex mask."""

    def __init__(self, path=ICO_TEMPLATE_PATH, device="cpu"):
        d = np.load(path)
        self.white = {h: torch.as_tensor(d[f"{h}_white_smooth"], dtype=torch.float32) for h in HEMIS}
        self.cortex = {h: torch.as_tensor(d[f"{h}_cortex"]).to(device) for h in HEMIS}
        self.aparc = {h: torch.as_tensor(d[f"{h}_aparc"]).long().to(device) for h in HEMIS}
        self.aparc_names = [str(n) for n in d["aparc_names"]]
        self.aparc_ctab = d["aparc_ctab"]

    def start_vertices(self, order: int, affines: dict[str, np.ndarray]) -> torch.Tensor:
        """(2, V_order, 3) template vertices mapped by per-hemisphere tkr -> frame affines."""
        return torch.stack([apply_affine(affines[h], self.white[h][: n_vertices(order)]) for h in HEMIS])


def _placement_noise(rng: np.random.Generator, centre: np.ndarray) -> np.ndarray:
    """Random rotation (+-5 deg), scale (+-5 %), shear (+-0.05) about ``centre`` and +-3 mm shift."""
    ang = np.deg2rad(rng.uniform(-5, 5, 3))
    cx, cy, cz = np.cos(ang)
    sx, sy, sz = np.sin(ang)
    R = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    S = np.diag(rng.uniform(0.95, 1.05, 3))
    Sh = np.eye(3) + np.triu(rng.uniform(-0.05, 0.05, (3, 3)), 1)
    M = np.eye(4)
    M[:3, :3] = R @ S @ Sh
    M[:3, 3] = centre - M[:3, :3] @ centre + rng.uniform(-3, 3, 3)
    return M


class MeshTrainer:
    def __init__(self, model_cfg: MeshNetConfig, cfg: MeshTrainConfig, device: str = "cuda"):
        self.cfg, self.device = cfg, torch.device(device)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "train_config.json").write_text(json.dumps({"model": model_cfg.to_dict(), "train": cfg.to_dict()}, indent=2))
        self.ico = IcoHierarchy.from_npz(max_order=model_cfg.max_order, device=device)
        self.template = IcoTemplate(device=device)
        self.model = MeshNet(model_cfg).to(device)
        self.placement_template = load_template(DEFAULT_TEMPLATE_PATH)  # placement affine (segmentation extents) only
        self._build_data()
        self.model.collect_columns = cfg.w_col_ce > 0
        if cfg.freeze_base:
            self.model.freeze_base = True
            for p in self.model.base_parameters():
                p.requires_grad_(False)
            if cfg.train_refiners:
                keep = {int(i) for i in str(cfg.train_refiners).split(",")}
                for i, ref in enumerate(self.model.refiners):
                    if i not in keep:
                        for p in ref.parameters():
                            p.requires_grad_(False)
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        groups = [{"params": [p for n, p in trainable if "version_" not in n], "lr_mult": 1.0}]
        vparams = [p for n, p in trainable if "version_" in n]
        if vparams:  # new zero-initialised embeddings learn at a higher rate than the fine-tuned network around them
            groups.append({"params": vparams, "lr_mult": float(cfg.version_lr_mult), "weight_decay": 0.0})
        self.opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.step, self.best, self.history = 0, float("inf"), []
        self.rng = np.random.default_rng(cfg.seed)
        if cfg.init_from and not cfg.resume:
            ck0 = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
            state = ck0.get("model_state", ck0)
            own = self.model.state_dict()
            ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
            # More input channels than the checkpoint (a new channel appended after the old ones): the layers that read the
            # input volume get a zero slice for it, inserted after the old input channels, so step 0 equals the checkpoint.
            old_in = int((ck0.get("model_config") or {}).get("in_channels", N_INPUT_CHANNELS))
            add = self.model.cfg.in_channels - old_in
            if add > 0:
                for k, v in state.items():
                    if k in own and k not in ok and v.dim() >= 2 and own[k].dim() == v.dim() and own[k].shape[1] == v.shape[1] + add \
                            and own[k].shape[0] == v.shape[0] and own[k].shape[2:] == v.shape[2:]:
                        z = torch.zeros_like(own[k])
                        z[:, :old_in] = v[:, :old_in]
                        z[:, old_in + add:] = v[:, old_in:]
                        ok[k] = z
                        print(f"[mesh-train] {k}: {tuple(v.shape)} -> {tuple(z.shape)} (zero slice for {add} new input channel(s))", flush=True)
            self.model.load_state_dict(ok, strict=False)
            print(f"[mesh-train] warm start from {cfg.init_from}: {len(ok)}/{len(own)} tensors", flush=True)
        self._resume_rng = None
        if cfg.resume:
            ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model_state"])
            self.opt.load_state_dict(ck["optimizer_state"])
            self.step, self.best, self.history = int(ck["step"]), float(ck["best"]), list(ck.get("history", []))
            # data order: every step draws exactly one training sample, so the sampler is replayed to this step from its seed
            sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(sampler, "fast_forward"):
                sampler.fast_forward(self.step)
                order_msg = f"data order replayed to sample {self.step}"
            else:
                order_msg = "data order NOT replayed (sampler has no fast_forward)"
            rs = ck.get("rng_state")
            if rs is not None:  # exact: augmentation (numpy) and torch streams continue where they stopped
                self.rng.bit_generator.state = rs["numpy"]
                self._resume_rng = rs  # torch states are set in run(), after the data-loader iterator drew its worker seed
                rng_msg = "random state restored from the checkpoint"
            else:  # checkpoint written before random state was saved: fresh streams derived from (seed, step), logged
                ss = np.random.SeedSequence([int(cfg.seed), self.step])
                self.rng = np.random.default_rng(ss)
                torch.manual_seed(int(ss.generate_state(1, dtype=np.uint64)[0]) >> 1)
                rng_msg = f"checkpoint has no random state: augmentation and torch streams reseeded from (seed {cfg.seed}, step {self.step})"
            # log.jsonl is rebuilt from the checkpoint's history (the same records, durable with it): a record lost or torn
            # in a power cut is restored, one written after the checkpoint is dropped and recomputed; the old file is kept
            log_path = self.out_dir / "log.jsonl"
            new = "".join(json.dumps(r) + "\n" for r in self.history)
            old = log_path.read_text(errors="ignore") if log_path.exists() else ""
            if new != old:
                if old:
                    (self.out_dir / f"log.jsonl.before_resume_{self.step}").write_text(old)
                tmp = log_path.with_suffix(".tmp")
                with open(tmp, "w") as fh:
                    fh.write(new)
                    fh.flush()
                    os.fsync(fh.fileno())
                tmp.replace(log_path)
                print(f"[mesh-train] log.jsonl rebuilt from the checkpoint history ({len(self.history)} records; "
                      f"{len(old.splitlines())} lines before)", flush=True)
            print(f"[mesh-train] resumed at step {self.step} from {cfg.resume}; {order_msg}; {rng_msg}", flush=True)
        n_par = sum(p.numel() for p in self.model.parameters())
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[mesh-train] MeshNet {n_par / 1e6:.2f}M parameters ({n_train / 1e6:.2f}M trained); train={len(self.train_ds)} val={len(self.val_ds)}; phases {cfg.phases}", flush=True)

    # ------------------------------------------------------------------ data
    def _build_data(self):
        cfg = self.cfg
        if cfg.split_file:
            split = {k: list(v) for k, v in json.loads(Path(cfg.split_file).read_text()).items() if k in ("train", "val", "test")}
        else:
            split = surface_split(cfg.tensors_root, cfg.cache_root, seed=cfg.seed)
        roots = [cfg.tensors_root]
        if cfg.extra_train_root:
            held = set(split["val"]) | set(split["test"])
            held_ds = {s.split("__")[0] for s in held}
            extra: list[str] = []
            for root in str(cfg.extra_train_root).split(os.pathsep):
                r = Path(root)
                add = sorted(p.name for p in r.iterdir() if p.is_dir() and (p / "mri" / "orig.pt").exists()
                             and all((Path(cfg.cache_root) / p.name / f).exists() for f in ("surfaces.pt", "aparc+aseg_pred.pt"))
                             and p.name not in held and p.name.split("__")[0] not in held_ds and p.name not in split["train"] and p.name not in extra)
                extra += add
                roots.append(str(r))
                print(f"[mesh-train] added {len(add)} extra training subjects from {r}", flush=True)
            split["train"] = split["train"] + extra
        train_ids = split["train"][: cfg.max_train_subjects] if cfg.max_train_subjects else split["train"]
        if cfg.exclude_subjects_file:
            excluded = set(Path(cfg.exclude_subjects_file).read_text().split())
            kept = [s for s in train_ids if s not in excluded]
            print(f"[mesh-train] excluded {len(train_ids) - len(kept)} training subjects listed in {cfg.exclude_subjects_file}", flush=True)
            train_ids = kept
        self.versions: dict[str, int] = {}
        if self.model.cfg.n_versions:
            self.versions = {s: subject_version(cfg.cache_root, s) for s in train_ids}
            unknown = [s for s in train_ids if self.versions[s] < 0]
            train_ids = [s for s in train_ids if self.versions[s] >= 0]
            counts = np.bincount([self.versions[s] for s in train_ids], minlength=self.model.cfg.n_versions)
            print(f"[mesh-train] version tokens: {dict(enumerate(counts.tolist()))} (0 = FS8); {len(unknown)} subjects of unknown version left out", flush=True)
        val_ids = split["val"][: cfg.max_val_subjects] if cfg.max_val_subjects else split["val"]
        self.n_primary_val = len(val_ids)
        self.val_group: dict[str, str] = {}
        val_roots = list(roots)
        if cfg.extra_val_file:
            import csv
            rows = [r for r in csv.DictReader(open(cfg.extra_val_file)) if r["sid"] not in set(val_ids)]
            leak = sorted({r["sid"] for r in rows} & set(train_ids))
            if leak:
                raise ValueError(f"extra validation subjects are also training subjects: {leak[:5]}")
            self.val_group = {r["sid"]: r["group"] for r in rows}
            val_ids = val_ids + [r["sid"] for r in rows]
            if cfg.extra_val_root:
                val_roots.append(cfg.extra_val_root)
            print(f"[mesh-train] extra validation: {len(rows)} subjects, groups "
                  + ", ".join(f"{g} {sum(v == g for v in self.val_group.values())}" for g in sorted(set(self.val_group.values()))), flush=True)
        (self.out_dir / "split.json").write_text(json.dumps({**split, "train_used": train_ids, "val_used": val_ids}, indent=2))
        kw = dict(batch_size=1, collate_fn=collate_list, num_workers=cfg.num_workers, pin_memory=True)
        if cfg.num_workers:
            kw.update(persistent_workers=True, prefetch_factor=2)
        self.train_ds = SurfaceSubjectDataset(train_ids, tensors_root=roots, cache_root=cfg.cache_root, template=self.placement_template,
                                              soft_seg=self.model.cfg.soft_seg)
        self.val_ds = SurfaceSubjectDataset(val_ids, tensors_root=val_roots, cache_root=cfg.cache_root, template=self.placement_template,
                                              soft_seg=self.model.cfg.soft_seg)
        if cfg.site_cap or cfg.version_shares:
            smap: dict[str, str] = {}
            if cfg.site_map:
                import csv
                smap = {r["sid"]: r["site"] for r in csv.DictReader(open(cfg.site_map))}
            majors = [subject_major(cfg.cache_root, s) for s in train_ids]
            sites = [smap.get(s, s.split("__")[0]) for s in train_ids]
            shares = {k: float(v) for k, v in (x.split(":") for x in cfg.version_shares.split(",") if x)} if cfg.version_shares else {}
            w = balanced_weights(train_ids, majors, sites, cfg.site_cap, shares, cfg.site_power)
            left = sorted({m for m, x in zip(majors, w) if x == 0})
            if left:
                print(f"[mesh-train] versions without a share are not sampled: {left}", flush=True)
            if cfg.site_cycle:
                sampler = SiteCycleSampler(w, list(zip(majors, sites)), num_samples=len(train_ids), seed=cfg.seed)
                print(f"[mesh-train] site-cycle sampling over {len(sampler.groups)} (version, site) groups", flush=True)
            else:
                sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(train_ids), replacement=True,
                                                generator=torch.Generator().manual_seed(cfg.seed))
            self.train_loader = DataLoader(self.train_ds, sampler=sampler, drop_last=True, **kw)
            summ = {}
            for m, s, x in zip(majors, sites, w):
                e = summ.setdefault(m, [0, set(), 0.0])
                e[0] += 1
                e[1].add(s)
                e[2] += x
            tot = sum(e[2] for e in summ.values()) or 1.0
            print(("[mesh-train] balanced sampling (site mass n^%g): " % cfg.site_power if cfg.site_power >= 0 else "[mesh-train] balanced sampling (site cap %d): " % cfg.site_cap)
                  + ", ".join(f"FS{m} {e[0]} subjects / {len(e[1])} sites -> {100 * e[2] / tot:.1f} %" for m, e in sorted(summ.items())), flush=True)
            (self.out_dir / "sampling_weights.json").write_text(json.dumps(dict(zip(train_ids, [float(x) for x in w]))))
        elif cfg.fs8_share > 0:
            # FreeSurfer 8 subjects drawn with probability fs8_share, the rest uniformly over the other subjects
            is8 = np.array([self.versions.get(s, subject_version(cfg.cache_root, s)) == 0 for s in train_ids])
            w = np.where(is8, cfg.fs8_share / max(1, is8.sum()), (1 - cfg.fs8_share) / max(1, (~is8).sum()))
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(train_ids), replacement=True,
                                            generator=torch.Generator().manual_seed(cfg.seed))
            self.train_loader = DataLoader(self.train_ds, sampler=sampler, drop_last=True, **kw)
            print(f"[mesh-train] sampling FS8 subjects ({int(is8.sum())}) with probability {cfg.fs8_share}", flush=True)
        else:
            self.train_loader = DataLoader(self.train_ds, shuffle=True, drop_last=True, **kw)
        self.val_loader = DataLoader(self.val_ds, shuffle=False, **kw)

    def _prepare(self, sample, augment: bool, order: int):
        mc = self.model.cfg
        prep = prepare_subject(sample, self.placement_template, crop_shape=mc.crop_shape, device=self.device, augment=augment, rng=self.rng,
                               tissue_norm=mc.in_channels > N_INPUT_CHANNELS)
        aug = prep.affine.numpy().astype(np.float64)
        base = prep.init_affines
        if mc.placement == "centroids":  # depends only on the subject's segmentation: computed once per subject (exact)
            cache = self.__dict__.setdefault("_centroid_cache", {})
            A0 = cache.get(sample.subject)
            if A0 is None:
                A0 = cache[sample.subject] = centroid_affine(segmentation_to_fs_labels(sample.seg).to(self.device))
            base = {h: A0 for h in HEMIS}
        affines = {}
        for h in HEMIS:
            A = aug @ base[h]
            if augment and self.cfg.placement_noise:
                centre = apply_affine(A, self.template.white[h][: n_vertices(mc.start_order)]).mean(0).numpy()
                A = _placement_noise(self.rng, centre) @ A
            affines[h] = A
        start = self.template.start_vertices(mc.start_order, affines).to(self.device) - prep.crop_origin.to(self.device)
        volume = prep.volume if mc.in_channels == prep.volume.shape[1] else prep.volume[:, : mc.in_channels]
        return prep, volume, start

    def _forward(self, volume, start, order, subject: str | None = None):
        version = self.versions.get(subject, 0) if subject is not None else 0  # validation / inference: FreeSurfer 8
        return self.model(volume, start, self.ico, order, amp=self.cfg.amp, version=version)

    def _load_corr(self, subject: str) -> dict | None:
        path = Path(self.cfg.cache_root) / subject / "corr.pt"
        if not path.exists():
            return None
        c = torch.load(path, map_location="cpu", weights_only=False)
        return {h: {"face": c[h]["face"].to(self.device).long(), "bary": c[h]["bary"].to(self.device).float()} for h in HEMIS if h in c}

    def _edge_scale(self, hemi: str, order: int):
        """Per-edge target length: 1 between cortex vertices, edge_medial_scale inside the template's medial wall."""
        r = float(self.cfg.edge_medial_scale)
        if r == 1.0:
            return None
        cache = self.__dict__.setdefault("_edge_scale_cache", {})
        if (hemi, order) not in cache:
            e = self.ico.topologies[order].edges
            med = ~self.template.cortex[hemi][: n_vertices(order)]
            k = med[e[:, 0]].float() + med[e[:, 1]].float()  # 0, 1 or 2 medial endpoints
            cache[(hemi, order)] = r ** (k / 2)
        return cache[(hemi, order)]

    # ------------------------------------------------------------------ loss
    def losses(self, out, prep, order: int, phase: int, *, full_thickness: bool = False) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        topo = self.ico.topologies[order]
        origin = prep.crop_origin.to(self.device)
        use_nll = cfg.nll_from_phase >= 0 and phase >= cfg.nll_from_phase and "white_sigma" in out
        w_chamfer = cfg.chamfer_weight_after_nll if (use_nll and not cfg.nll_detach) else 1.0
        total = torch.zeros((), device=self.device)
        logs: dict[str, float] = {}
        w_corr = _per_phase(cfg.corr_weight, phase) if self.model.training else 0.0
        corr = self._load_corr(prep.subject) if w_corr else None
        for h, hemi in enumerate(HEMIS):
            surf = {"white": out["white"][h] + origin, "pial": out["pial"][h] + origin}
            cortex = self.template.cortex[hemi][: n_vertices(order)]
            for kind in ("white", "pial"):
                gt = prep.gt[f"{hemi}.{kind}"]
                gt_pts = sample_points_on_mesh(gt["vertices"], gt["faces"], cfg.gt_points, return_normals=False)
                sig = out.get(f"{kind}_sigma")
                xd = surf[kind]
                if cfg.coarse_boost and self.model.training and order == self.model.cfg.max_order:
                    xd = coarse_boost(xd, topo, cfg.coarse_boost, cfg.coarse_boost_steps, cfg.coarse_boost_band_hi)
                terms = distance_terms(xd, topo, gt, gt_pts, sigma=None if sig is None else sig[h], n_samples=cfg.pred_samples, beta=cfg.beta_nll,
                                       mode=cfg.distance_mode if self.model.training else "exact", nll=cfg.nll, detach_nll=cfg.nll_detach)
                if w_chamfer:
                    total = total + w_chamfer * terms["l1" if cfg.distance_loss == "l1" else "chamfer"]
                if use_nll:
                    total = total + cfg.nll_weight * terms["nll"]
                if corr is not None and hemi in corr:
                    n = surf[kind].shape[0]  # ico-k vertices are the first n of ico-7
                    tri = gt["faces"].long()[corr[hemi]["face"][:n]]
                    target = (corr[hemi]["bary"][:n, :, None] * gt["vertices"][tri]).sum(1)
                    d2 = ((surf[kind] - target) ** 2).sum(-1)
                    total = total + w_corr * d2.mean()
                    logs[f"corr/{hemi}.{kind}"] = float(d2.detach().mean().sqrt())
                wt = cfg.w_taubin_white if kind == "white" else cfg.w_taubin_pial
                we = _per_phase(cfg.w_edge_white if kind == "white" else cfg.w_edge_pial, phase)
                wq = _per_phase(cfg.w_tri, phase)
                xr = tangential_only(surf[kind], topo.faces) if cfg.reg_tangential else surf[kind]
                reg = wt * taubin_loss(xr, topo) + we * edge_cv_loss(xr, topo, mask=cortex if cfg.edge_cortex_only else None, scale=self._edge_scale(hemi, order)) + wq * triangle_quality_loss(xr, topo)
                total = total + reg
                if cfg.w_penetration and self.model.training and order == self.model.cfg.max_order:
                    pen = penetration_loss(surf[kind], topo.faces)
                    total = total + cfg.w_penetration * pen
                    logs[f"pen/{hemi}.{kind}"] = float(pen.detach())
                if order == self.model.cfg.max_order and "labels" in gt:
                    xa = tangential_only(surf[kind], topo.faces) if cfg.anchor_tangential else surf[kind]
                    ref_med = (gt["labels"] == 0) | (gt["labels"] == 4)
                    if int(ref_med.sum()) > 100:
                        q = xa[~cortex]
                        r = gt["vertices"][ref_med]
                        _, nn_i = nearest_neighbor(q.detach(), r)
                        d_med = (q - r[nn_i]).norm(dim=-1)
                        if cfg.w_medial_anchor:
                            total = total + cfg.w_medial_anchor * torch.relu(d_med - cfg.medial_anchor_margin).mean()
                        logs[f"medspill/{hemi}.{kind}"] = float((d_med.detach() > cfg.medial_anchor_margin).float().mean()) * 100
                    if cfg.w_region_anchor or not self.model.training:
                        tl = self.template.aparc[hemi][: n_vertices(order)]
                        d_reg = label_anchor_distance(xa[cortex], tl[cortex], gt["vertices"], gt["labels"].to(tl.dtype))
                        if cfg.w_region_anchor:
                            total = total + cfg.w_region_anchor * torch.relu(d_reg - cfg.region_anchor_margin).mean()
                        logs[f"regoff/{hemi}.{kind}"] = float((d_reg.detach() > cfg.region_anchor_margin).float().mean()) * 100
                w_flip = cfg.w_flip_white if kind == "white" else cfg.w_flip_pial
                if w_flip and "flip" in terms:
                    total = total + w_flip * terms["flip"]
                if "flip_share" in terms:
                    logs[f"flip/{hemi}.{kind}"] = float(terms["flip_share"]) * 100
                logs[f"assd/{hemi}.{kind}"] = float(terms["assd"])
                logs[f"chamfer/{hemi}.{kind}"] = float(terms["chamfer"].detach())
                if "sigma_mean" in terms:
                    logs[f"sigma/{hemi}.{kind}"] = float(terms["sigma_mean"])
            if cfg.w_angle:
                total = total + cfg.w_angle * normal_angle_loss(surf["white"], surf["pial"], topo.faces, mask=cortex)
            gtw = prep.gt[f"{hemi}.white"]
            # with zero weight, training thickness is only logged: compute it on logging steps only (~10% of a step)
            want_thick = cfg.thickness_weight or not self.model.training or (self.step + 1) % cfg.log_every == 0
            if "thickness" in gtw and want_thick:
                # log-only thickness must not consume the training random stream (else the run depends on --log-every)
                with (torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else [])
                      if not cfg.thickness_weight else contextlib.nullcontext()):
                    th, err = thickness_loss(surf["white"], surf["pial"], topo, gtw["vertices"], gtw["thickness"], mask=cortex,
                                             n_samples=None if full_thickness else int(cfg.thickness_samples))
                if cfg.thickness_weight:
                    total = total + cfg.thickness_weight * th
                logs[f"thick_err/{hemi}"] = float(err)
        if cfg.w_col_ce and out.get("columns"):
            ce, logs_ce = self._column_ce(out["columns"], prep, origin)
            total = total + cfg.w_col_ce * ce * len(HEMIS)
            logs.update(logs_ce)
        total = total / len(HEMIS)
        logs["loss"] = float(total)
        logs["assd/mean"] = float(np.mean([v for k, v in logs.items() if k.startswith("assd/")]))
        return total, logs

    def _column_ce(self, columns, prep, origin):
        """Two-hot cross-entropy of every column pass against the same-bank boundary crossing along its normal."""
        terms, logs = [], {}
        for k, col in enumerate(columns):
            t = col["offsets"].float()
            rng, nb = float(t[-1]), t.numel()
            for h, hemi in enumerate(HEMIS):
                for kind in ("white", "pial"):
                    gt = prep.gt[f"{hemi}.{kind}"]
                    gv, gf = gt["vertices"].float(), gt["faces"].long()
                    x, n = col[kind][h].float() + origin, col[f"n_{kind}"][h].float()
                    cap = rng + float(self.cfg.col_ce_margin)
                    fw = ray_gaps(x, n, gv, gf, max_dist=cap, orient=n)
                    bw = ray_gaps(x, -n, gv, gf, max_dist=cap, orient=n)
                    tgt = torch.where(fw <= bw, fw, -bw).clamp(-rng, rng)
                    valid = torch.minimum(fw, bw) < cap
                    pos = (tgt + rng) / (2 * rng) * (nb - 1)
                    lo = pos.floor().clamp(0, nb - 2).long()
                    frac = (pos - lo).clamp(0, 1)
                    lp = col[f"logp_{kind}"][h].float()
                    nll = -((1 - frac) * lp.gather(-1, lo[:, None])[:, 0] + frac * lp.gather(-1, (lo + 1)[:, None])[:, 0])
                    term = nll[valid].mean() if valid.any() else nll.sum() * 0
                    terms.append(term)
                    logs[f"colce/{k}.{hemi}.{kind}"] = float(term.detach())
                    logs[f"colvalid/{k}.{hemi}.{kind}"] = float(valid.float().mean())
        return torch.stack(terms).mean(), logs

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, order: int, phase: int) -> dict[str, float]:
        # validation draws its own random numbers (point samples): run it on a forked state so the training stream,
        # and therefore the trained model, does not depend on --val-every or the validation list
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            return self._evaluate(order, phase)

    def _evaluate(self, order: int, phase: int) -> dict[str, float]:
        self.model.eval()
        sums, n, sif, per_subject, sif_kind, thick_extra = {}, 0, [], {}, {}, {}
        for samples in self.val_loader:
            prep, volume, start = self._prepare(samples[0], augment=False, order=order)
            out = self._forward(volume, start, order)
            _, logs = self.losses(out, prep, order, phase, full_thickness=True)
            per_subject[samples[0].subject] = logs["assd/mean"]
            if samples[0].subject in self.val_group:  # extra validation subject: per-group summary only
                thick_extra[samples[0].subject] = float(np.mean([v for k, v in logs.items() if k.startswith("thick_err/")]))
                continue
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
            if n < self.cfg.val_sif_subjects:
                faces = self.ico.faces(order)
                for key in ("white", "pial"):
                    for h in range(2):
                        if faces.is_cuda:  # exact GPU detector, same count as MeshLab
                            bad = self_intersecting_mask(out[key][h].float(), faces)
                            pct = float(bad.float().mean() * 100)
                            ctx_faces = self.template.cortex[HEMIS[h]][: n_vertices(order)][faces].all(1)
                            sif_kind.setdefault(f"{key}_cortex", []).append(float(bad[ctx_faces].float().mean() * 100))
                        else:
                            from .metrics import self_intersecting_faces

                            pct = self_intersecting_faces(out[key][h].float().cpu().numpy(), faces.cpu().numpy())[1]
                        sif.append(pct)
                        sif_kind.setdefault(key, []).append(pct)
            n += 1
        self.model.train()
        res = {k: v / max(1, n) for k, v in sums.items()}
        for g in sorted(set(self.val_group.values())):
            ids = [s for s, x in self.val_group.items() if x == g and s in per_subject]
            if ids:
                res[f"xval/assd_{g}"] = float(np.median([per_subject[s] for s in ids]))
                res[f"xval/thick_{g}"] = float(np.median([thick_extra[s] for s in ids]))
        vals = np.sort(np.asarray([v for s, v in per_subject.items() if s not in self.val_group]))
        # robust summaries: a few validation references are broken (every method > 4 mm on them)
        res["assd/median"] = float(np.median(vals))
        res["assd/trimmed"] = float(vals[: max(1, len(vals) - 3)].mean())
        res["per_subject"] = per_subject
        if sif:
            res["sif_pct"] = float(np.mean(sif))
            for key, vals_k in sif_kind.items():
                res[f"sif_pct/{key}"] = float(np.mean(vals_k))
        return res

    def save(self, path: Path, extra: dict | None = None):
        tmp = path.with_suffix(".tmp")
        rng_state = {"numpy": self.rng.bit_generator.state, "torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        with open(tmp, "wb") as fh:  # on disk before the rename, so a power loss leaves the old or the new file, whole
            torch.save({"model_state": self.model.state_dict(), "model_config": self.model.cfg.to_dict(), "optimizer_state": self.opt.state_dict(),
                        "step": self.step, "best": self.best, "train_config": self.cfg.to_dict(), "history": self.history,
                        "rng_state": rng_state, **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        if path.name == "meshnet_last.pt" and path.exists():  # the previous generation stays as a fallback
            prev = path.with_name("meshnet_prev.pt")
            prev.unlink(missing_ok=True)
            os.link(path, prev)
        tmp.replace(path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    # ------------------------------------------------------------------ train
    def run(self) -> Path:
        cfg = self.cfg
        phases = cfg.phase_list()
        bounds = np.cumsum([s for _, s in phases])
        max_order = self.model.cfg.max_order
        log_path = self.out_dir / "log.jsonl"
        window: list[dict] = []
        t_val = time.time()
        it = iter(self.train_loader)
        if self._resume_rng is not None:
            # each persistent data loader draws one worker seed from the torch CPU stream when its iterator is first made;
            # an uninterrupted run had made the validation iterator by its first validation, so it is made here first
            if self.step >= min(cfg.val_every, int(bounds[0])):
                iter(self.val_loader)
            torch.set_rng_state(self._resume_rng["torch"])
            if torch.cuda.is_available() and self._resume_rng["cuda"]:
                torch.cuda.set_rng_state_all(self._resume_rng["cuda"])
        self.model.train()
        while self.step < bounds[-1]:
            phase = int(np.searchsorted(bounds, self.step, side="right"))
            order = phases[phase][0]
            lr = cfg.lr * cfg.lr_phase_decay ** phase * min(1.0, (self.step + 1) / max(1, cfg.warmup_steps))
            for g in self.opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
            try:
                samples = next(it)
            except StopIteration:
                it = iter(self.train_loader)
                samples = next(it)
            t0 = time.time()
            prep, volume, start = self._prepare(samples[0], augment=cfg.augment, order=order)
            out = self._forward(volume, start, order, subject=samples[0].subject)
            loss, logs = self.losses(out, prep, order, phase)
            if not torch.isfinite(loss):
                print(f"[mesh-train] non-finite loss on {samples[0].subject}; skipped", flush=True)
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                continue
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            logs["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip))
            self.opt.step()
            self.step += 1
            logs["step_time"] = time.time() - t0
            window.append(logs)
            if self.step % cfg.log_every == 0:
                avg = {k: float(np.mean([w[k] for w in window if k in w])) for k in window[-1]}
                window = []
                print(f"[mesh-train] step {self.step} phase {phase} ico{order} lr {lr:.2e} loss {avg['loss']:.4f} assd {avg['assd/mean']:.3f} "
                      f"thick {np.mean([v for k, v in avg.items() if k.startswith('thick_err')]):.3f} "
                      + (f"sigma {np.mean([v for k, v in avg.items() if k.startswith('sigma/')]):.3f} " if any(k.startswith('sigma/') for k in avg) else "")
                      + f"{avg['step_time']:.2f}s/step", flush=True)
            end_of_phase = self.step in set(int(b) for b in bounds)
            if self.step % cfg.val_every == 0 or end_of_phase:
                val = self.evaluate(order, phase)
                thick = float(np.mean([v for k, v in val.items() if k.startswith("thick_err/")]))
                per_subject = val.pop("per_subject", {})
                score = val["assd/mean"] + cfg.select_thickness_weight * thick
                rec = {"step": self.step, "phase": phase, "order": order, "lr": lr, "val": val, "val_per_subject": per_subject, "val_score": score, "time": time.time() - t_val}
                t_val = time.time()
                if order == max_order and score < self.best:
                    self.best = score
                    self.save(self.out_dir / "meshnet_best.pt")
                self.history.append(rec)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                print(f"[mesh-train] val step {self.step} ico{order} | assd {val['assd/mean']:.3f} ("
                      + " ".join(f"{h}.{k}={val[f'assd/{h}.{k}']:.3f}" for h in HEMIS for k in ("white", "pial"))
                      + f") median {val['assd/median']:.3f} trimmed {val['assd/trimmed']:.3f} | thick err {thick:.3f}" + (f" | sif {val['sif_pct']:.2f}%" if "sif_pct" in val else "") + f" | score {score:.4f}"
                      + (f" | gpu peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else ""), flush=True)
                self.save(self.out_dir / "meshnet_last.pt")
                if end_of_phase:
                    self.save(self.out_dir / f"meshnet_phase{phase}_ico{order}.pt")
            elif cfg.ckpt_every and self.step % cfg.ckpt_every == 0:
                self.save(self.out_dir / "meshnet_last.pt")
        print(f"[mesh-train] finished at step {self.step}; best score {self.best:.4f}", flush=True)
        return self.out_dir / "meshnet_best.pt"


__all__ = ["IcoTemplate", "MeshTrainConfig", "MeshTrainer"]
