#!/usr/bin/env bash
set -e
cd /workspace/isaaclab/data_storage/humanoid_description
exec /isaac-sim/python.sh scripts/train_humanoid_6dof.py \
 --task g1 --g1_profile sustain --straight_walk --sustain_curriculum \
 --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v24_sustain_plusx/2026-11-26_14-07-41_782895/model_1499.pt \
 --stance_file experiments/g1_walk_v24_sustain_plusx/stance.json \
 --landing_states_file experiments/g1_walk_v24_sustain_plusx/landing_states.json \
 --log_dir logs/rsl_rl/humanoid_6dof_g1_walk_v26_straight_plusx \
 --num_envs 64 --max_iterations 1500 --headless --device cuda:1 \
 --kit_args=--/renderer/multiGpu/enabled=false
