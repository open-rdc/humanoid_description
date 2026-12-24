# v10: learn the opposite step from real first-landing states

This is a separate second-step task. It does not yet constitute continuous walking.
The existing model, six joint axes/limits, mass properties, 48 V DC motors,
7.5 Nm torque cap, PD gains 60/0.2 and action scale 0.25 are retained.
Physical forward is +X. Training starts fresh; the 38-observation policy is not
loaded from earlier 32/36-observation checkpoints.

## Initial states

`landing_states.json` contains 12 actual simulator states: six after each side's
first landing, sampled at 0.40–0.65 s of the verified single-step reference.
Each episode randomly selects one state and aims to move the opposite foot.
Only root XY is translated to the environment origin. Root pose/velocity, joint
position/velocity, filtered actions, previous actions and PD targets are restored.
Contact solver warm-start impulses are not serialized. Reset continuation is
therefore verified with a cold contact solver, not claimed to be bit-exact replay.
The source snapshot is `models/humanoid_joint24_roll_m40_knee_m10_70_20261122`.
A copy of the initial-state bank is saved into every training run.

## Success and rewards

The requested opposite foot must be airborne for at least 0.05 s, reach 8 mm
clearance, advance at least 10 mm from liftoff, land at least 5 mm ahead of the
support foot, then maintain safe double support for 0.05 s. Safe means tilt
under 25 degrees, waist height above 0.26 m and no physical fall condition.
Success terminates the episode on the same frame. Physical failures retain the
height, orientation and knee-contact termination checks. Episodes time out at 2 s.

Success earns 2.0, a qualified touchdown earns 0.3 once, and supported liftoff
with adequate clearance earns 0.1 once. Physical failure costs 1.0 and an
unsuccessful timeout costs 0.5. Continuous rewards encourage supported goal-foot
clearance, forward swing and forward progress. Penalties discourage sliding,
body motion, abrupt actions and excessive air time. There is no survival or
phase-contact-match reward. Event rewards are not scaled by dt; rates are.
The exact implementation and weights are saved with each run.

## Run

From the repository root:

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile landing --num_envs 64 --device cuda:1 \
  --headless --max_iterations 1500 \
  --kit_args=--/renderer/multiGpu/enabled=false
```

The separate diagnostic GUI can remain on GPU 0. Learning runs on GPU 1.
The minimum training target is 1500 PPO iterations, not 1500 episodes.

## Validation

- Unit suite: `/isaac-sim/python.sh -m unittest discover -s tests`
- Physical reset validation: `/isaac-sim/python.sh scripts/validate_humanoid_landing_reset.py`
- Reset report: `logs/diagnostics/landing_reset_validation/report.json`
- Training stdout: `/tmp/humanoid_g1_walk_v10_landing_training.log`
- Checkpoints/configuration: `logs/rsl_rl/humanoid_6dof_g1_walk_v10_landing_plusx/`

After training, evaluate both goal sides and inspect video before attempting
first-step/second-step policy chaining. A successful training reward alone does
not establish stable continuous walking.

## Current run

Started: `2026-11-22_13-42-27_006425` (UTC).
113 unit tests passed. All 12 reset states continued for five control steps
without termination, false success or nonfinite values. Maximum torque was
7.5 Nm; minimum measured sole height was -0.000763 m and maximum tilt was
14.81 degrees in this short reset check. This verifies reset continuation,
not second-step performance.
