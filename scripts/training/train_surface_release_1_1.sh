#!/usr/bin/env bash
# Release 1.1 surface model: the three training stages exactly as they were run (2026-11-27 to 2026-11-30),
# with machine paths replaced by variables. See docs/training.md for the data layout.
#   DATA   folder holding the tensor roots (tensors_*) and the surface cache (surface_cache_f2)
#   LISTS  folder holding the frozen subject lists: split.json, train_exclude.txt, site_map.csv, extra_val.csv
#   RUN    output folder (one subfolder per stage)
# About 53 h on one RTX 5090 (s1 13.6 h, s2a 4.6 h, s2b 34.5 h). To continue an interrupted stage, rerun its
# command with --resume "$RUN/<stage>/meshnet_last.pt" (written every 500 steps).
set -euo pipefail
: "${DATA:?set DATA}" "${LISTS:?set LISTS}" "${RUN:?set RUN}"
cd "$(dirname "$0")/../.."

COMMON=(
  --in-channels 8
  --crop-shape 176 240 160
  --enc-channels 16 32 64 128 256
  --convs-per-level 1
  --n-feature-maps 4
  --graph-channels 96
  --graph-depth 4
  --start-order 1
  --max-order 7
  --white-steps 2
  --final-white-steps 1
  --pial-steps 10
  --pial-hidden 32
  --pial-mode pointwise
  --profile-offsets -1.0 1.0 2.0 3.0 4.0
  --no-graph-geometry
  --sigma axis
  --no-feature-align
  --gradient-checkpointing
  --placement centroids
  --no-soft-seg
  --n-versions 0
  --version-min-order 7
  --amp
  --weight-decay 0.01
  --grad-clip 10.0
  --lr-phase-decay 0.5
  --pred-samples 100000
  --gt-points 100000
  --distance-mode exact
  --nll gauss
  --nll-weight 0.5
  --chamfer-weight-after-nll 0.0
  --beta-nll 0.0
  --w-angle 1.0
  --w-flip-white 0.0
  --w-flip-pial 0.0
  --no-edge-cortex-only
  --coarse-boost 0.0
  --coarse-boost-steps 64
  --coarse-boost-band-hi 0
  --w-col-ce 0.0
  --col-ce-margin 0.5
  --no-anchor-tangential
  --thickness-weight 0.0
  --thickness-samples 32768
  --corr-weight 0
  --version-lr-mult 50.0
  --tensors-root "$DATA/tensors_gcloud_f2"
  --cache-root "$DATA/surface_cache_f2"
  --split-file "$LISTS/split.json"
  --extra-train-root "$DATA/tensors_new:$DATA/tensors_openneuro:$DATA/tensors_openneuro_hires:$DATA/tensors_indi:$DATA/tensors_hcp:$DATA/tensors_openneuro2:$DATA/tensors_rbc:$DATA/tensors_indi2"
  --exclude-subjects-file "$LISTS/train_exclude.txt"
  --site-cap 25
  --site-power 0.5
  --site-map "$LISTS/site_map.csv"
  --site-cycle
  --version-shares 8:0.25,7:0.25,6:0.25,5:0.25
  --fs8-share 0.0
  --augment
  --placement-noise
  --extra-val-file "$LISTS/extra_val.csv"
  --extra-val-root "$DATA/tensors_v2val"
  --val-sif-subjects 48
  --log-every 20
  --num-workers 5
  --ckpt-every 500
  --select-thickness-weight 1.0
  --device cuda
  --medial-anchor-margin 1.0
  --region-anchor-margin 2.0
  --train-refiners ''
)

# stage s1
python scripts/training/train_meshnet.py "${COMMON[@]}" \
  --output-dir "$RUN/s1" \
  --seed 20261127 \
  --refine-steps 0 \
  --distance-loss squared \
  --nll-from-phase 1 \
  --no-nll-detach \
  --w-taubin-white 40.0 \
  --w-taubin-pial 20.0 \
  --w-edge-white 5,2,1 \
  --w-edge-pial 2.5,1,0.5 \
  --w-tri 2.5,1,0.5 \
  --no-reg-tangential \
  --edge-medial-scale 1.0 \
  --w-penetration 0.0 \
  --w-medial-anchor 0.0 \
  --w-region-anchor 0.0 \
  --phases 5:10000,6:10000,7:13000,7:10000 \
  --lr 1e-4 \
  --warmup-steps 300 \
  --val-every 2500 \
  --no-freeze-base

# stage s2a
python scripts/training/train_meshnet.py "${COMMON[@]}" \
  --output-dir "$RUN/s2a" \
  --seed 20261128 \
  --init-from "$RUN/s1/meshnet_last.pt" \
  --refine-steps 2 \
  --refine-range 2.0 \
  --refine-ranges 2.0 1.0 \
  --refine-bins 17 \
  --refine-channels 64 \
  --refine-depth 4 \
  --refine-extra-channels 0 \
  --refine-collision-input \
  --refine-gap-bound 0.7 \
  --refine-rollback-iters 4 \
  --refine-mode normals \
  --distance-loss l1 \
  --nll-from-phase 0 \
  --nll-detach \
  --w-taubin-white 0.0 \
  --w-taubin-pial 0.0 \
  --w-edge-white 1 \
  --w-edge-pial 0.5 \
  --w-tri 0.5 \
  --reg-tangential \
  --edge-medial-scale 0.62 \
  --w-penetration 10.0 \
  --w-medial-anchor 0.1 \
  --w-region-anchor 0.1 \
  --phases 7:2000,7:2000,7:2000 \
  --lr 1e-4 \
  --warmup-steps 200 \
  --val-every 1000 \
  --freeze-base

# stage s2b
python scripts/training/train_meshnet.py "${COMMON[@]}" \
  --output-dir "$RUN/s2b" \
  --seed 20261129 \
  --init-from "$RUN/s2a/meshnet_last.pt" \
  --refine-steps 2 \
  --refine-range 2.0 \
  --refine-ranges 2.0 1.0 \
  --refine-bins 17 \
  --refine-channels 64 \
  --refine-depth 4 \
  --refine-extra-channels 0 \
  --refine-collision-input \
  --refine-gap-bound 0.7 \
  --refine-rollback-iters 4 \
  --refine-mode normals \
  --distance-loss l1 \
  --nll-from-phase 0 \
  --nll-detach \
  --w-taubin-white 0.0 \
  --w-taubin-pial 0.0 \
  --w-edge-white 1 \
  --w-edge-pial 0.5 \
  --w-tri 0.5 \
  --reg-tangential \
  --edge-medial-scale 0.62 \
  --w-penetration 10.0 \
  --w-medial-anchor 0.1 \
  --w-region-anchor 0.1 \
  --phases 7:15000,7:15000,7:15000 \
  --lr 2e-5 \
  --warmup-steps 50 \
  --val-every 3000 \
  --no-freeze-base
