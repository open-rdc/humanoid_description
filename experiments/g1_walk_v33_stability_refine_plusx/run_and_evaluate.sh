#!/usr/bin/env bash
set -euo pipefail
cd /workspace/isaaclab/data_storage/humanoid_description
bash experiments/g1_walk_v33_stability_refine_plusx/train.sh
run_dir=$(ls -td logs/rsl_rl/humanoid_6dof_g1_walk_v33_stability_refine_plusx/* | head -n 1)
cp experiments/g1_walk_v33_stability_refine_plusx/train.sh "$run_dir/train_command.sh"
for iteration in 250 499 750 999 1250 1499; do
 export HUMANOID_EVAL_CHECKPOINT="$run_dir/model_${iteration}.pt"
 export HUMANOID_EVAL_OUT="records/v33_review_20261204/model_${iteration}"
 /isaac-sim/python.sh scripts/evaluate_humanoid_v32_robust_120s.py
 done
