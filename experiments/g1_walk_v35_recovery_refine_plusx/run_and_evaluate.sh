#!/usr/bin/env bash
set -euo pipefail
cd /workspace/isaaclab/data_storage/humanoid_description
bash experiments/g1_walk_v35_recovery_refine_plusx/train.sh
run_dir=$(ls -td logs/rsl_rl/humanoid_6dof_g1_walk_v35_recovery_refine_plusx/* | head -n 1)
cp experiments/g1_walk_v35_recovery_refine_plusx/train.sh "$run_dir/train_command.sh"
for iteration in 250 499 750 999 1250 1499; do
 export HUMANOID_EVAL_CHECKPOINT="$run_dir/model_${iteration}.pt"
 export HUMANOID_EVAL_OUT="records/v35_review_20261205/model_${iteration}"
 /isaac-sim/python.sh scripts/evaluate_humanoid_v34_robust_120s.py
 done

# Complete the interrupted diagnostic grid on the unchanged baseline.
export HUMANOID_EVAL_CHECKPOINT="logs/rsl_rl/humanoid_6dof_g1_walk_v34_speed_refine_plusx/2026-12-04_11-58-08_368627/model_999.pt"
export HUMANOID_EVAL_OUT="records/v34_case11_analysis_20261205/grid"
/isaac-sim/python.sh scripts/evaluate_humanoid_v34_case11_grid.py
