# v16: upright stance support and forward foot placement

No forward-lean bias is added. The original v14 grounded-state bank, robot model,
mass properties, axes/limits, gains, action range, motors, 7.5 Nm torque cap and
1.0/0.8 sole/floor friction are unchanged. External support is absent throughout
rollouts. A completed step changes the goal without resetting physics.

## Diagnosis

The v15 baseline completed one step from each of 16 starts but failed to continue.
After the first step, the other foot did become airborne, while mean tilt over
that phase rose to 17.2 degrees (10.7 degrees before the first completion).
Failures were height/knee related. Lean-only A/B tests did not increase step count.
The next goal is to maintain stance support and place the opposite foot where it
can receive the moving body, rather than add a forward initial tilt.

## New signals and objective

A bounded sagittal placement heuristic uses the actual mass-weighted COM and its
velocity: capture_x = COM_x + COM_vx * sqrt(COM_height / gravity). The goal-foot
centre target is capture_x +5 mm, clamped to 15–60 mm ahead of the supporting foot.
This simple inverted-pendulum estimate is a shaping target, not an exact optimal
landing solution for this articulated robot.

Placement progress is credited only for an airborne foot moving forward from its
liftoff position toward that target, with clearance and at least 60% body-weight
support on the other foot. Holding the same foot position while the target moves
does not earn this credit. A cumulative air-time budget limits hovering credit.
A low-slip stance-support rate and an insufficient-support liftoff cost encourage
load transfer before lifting the next leg. A 0.5 bounded placement-quality event
requires a qualified touchdown, supported swing history and actual receiving load.

Soft penalties discourage sagittal capture position beyond the leading edge of
all currently load-bearing feet and pitch angular speed. Real collision-mesh
support vertices are used for the sagittal leading edge; this is not a complete
2D support-polygon balance guarantee. Existing progress, sliding, knee proximity,
body/joint/action and physical-failure costs remain. A one-time 0.75 bonus on the
second genuinely forward low-slip step encourages continuation. No restrictive
200 ms all-motion stability gate is reintroduced.

The observation grows from 46 to 52: foot-centre x/y relative to COM, sagittal
capture error relative to support-front, and target-minus-goal-foot x. The new
actor input columns start at zero, preserving v15 initial actor outputs exactly.
Critic, optimizer and iteration counter are fresh, with 1500 new PPO updates.
Mirror regularization swaps foot x, swaps/negates foot y, and preserves sagittal
scalar errors. Targets stay in the +X episode frame.

## Validation

164 unit tests passed, including bounds, stationary/contacting/unsupported foot
credit rejection, sliding stance, mirrored inputs/TensorDict batches and
output-preserving actor expansion. All 16 grounded starts restored with finite
52-element observations. Five free zero-action steps produced no false step
credit or immediate reset. Scripted independent step probes verified 15/16 goal
transitions without reset; target bounds and support-free rollouts were checked,
and torque stayed <=7.5 Nm. This does not prove a learned second step.
Report: `logs/diagnostics/catch_walk_validation/report.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile catch --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 \
  --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v15_advance_plusx/2026-11-23_06-48-47_797617/model_1499.pt \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v16_catch_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v16_catch_plusx/`.
Compare noise-free forward steps, episode continuity, displacement before falls,
contact slip and fixed-camera video after the full 1500 updates.

Current run (UTC): `2026-11-23_15-13-25_579948`. Saved runtime settings verified after startup.
