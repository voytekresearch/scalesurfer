#!/usr/bin/env python
"""Train the coarse-to-fine mesh network (scalesurfer.surface.meshnet) on cached FreeSurfer surfaces.

Every MeshNetConfig / MeshTrainConfig field is a flag (``--pial-mode normal``, ``--phases 5:2000,6:3000``,
``--no-amp`` for booleans, etc.). Example (short ablation run on FS8 + OpenNeuro data, frozen split):

    python scripts/training/train_meshnet.py --output-dir docs/notebooks/02_surface/checkpoints_surface/meshnet_a0 \\
        --split-file docs/notebooks/02_surface/checkpoints_surface/surfacenet_v11/split.json \\
        --extra-train-root data/tensors_new:data/tensors_openneuro --phases 5:4000,6:4000,7:4000
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scalesurfer.surface.meshnet import MeshNetConfig  # noqa: E402
from scalesurfer.surface.train_mesh import MeshTrainConfig, MeshTrainer  # noqa: E402


def add_fields(parser: argparse.ArgumentParser, cls, skip=()) -> None:
    for f in dataclasses.fields(cls):
        if f.name in skip:
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default if f.default is not dataclasses.MISSING else None
        if isinstance(default, bool):
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=default)
        elif isinstance(default, tuple):
            parser.add_argument(flag, dest=f.name, nargs="+", type=type(default[0]) if default else float, default=default)
        elif default is None:
            parser.add_argument(flag, dest=f.name, default=None)
        else:
            parser.add_argument(flag, dest=f.name, type=type(default), default=default)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_fields(p, MeshNetConfig)
    add_fields(p, MeshTrainConfig, skip={f.name for f in dataclasses.fields(MeshNetConfig)})
    p.add_argument("--device", default="cuda")
    args = vars(p.parse_args())
    device = args.pop("device")
    names = {f.name for f in dataclasses.fields(MeshNetConfig)}
    model_cfg = MeshNetConfig.from_dict({k: v for k, v in args.items() if k in names})
    train_cfg = MeshTrainConfig(**{k: v for k, v in args.items() if k in {f.name for f in dataclasses.fields(MeshTrainConfig)}})
    if train_cfg.max_val_subjects is not None:
        train_cfg.max_val_subjects = int(train_cfg.max_val_subjects)
    if train_cfg.max_train_subjects is not None:
        train_cfg.max_train_subjects = int(train_cfg.max_train_subjects)
    # the output order must cover the curriculum
    model_cfg.out_order = max(o for o, _ in train_cfg.phase_list())
    MeshTrainer(model_cfg, train_cfg, device=device).run()


if __name__ == "__main__":
    main()
