#!/usr/bin/env bash
set -e
cd /workspace/isaaclab/data_storage/humanoid_description
exec /isaac-sim/python.sh scripts/train_humanoid_6dof.py \
 --task g1 --g1_profile sustain --straight_walk --track_line --robust_walk --recenter_walk --pace_walk --line_refine_walk --conservative_refine --stability_refine --speed_refine --recovery_refine --sustain_curriculum \
 --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v34_speed_refine_plusx/2026-12-04_11-58-08_368627/model_999.pt \
 --stance_file experiments/g1_walk_v24_sustain_plusx/stance.json \
 --landing_states_file experiments/g1_walk_v24_sustain_plusx/landing_states.json \
 --log_dir logs/rsl_rl/humanoid_6dof_g1_walk_v35_recovery_refine_plusx \
 --num_envs 64 --max_iterations 1500 --headless --device cuda:1 \
 --kit_args=--/renderer/multiGpu/enabled=false
