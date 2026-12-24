# v15: real torso advance over low-slip supporting feet

Initialized from the final v14 actor/noise, with a fresh critic, optimizer and
iteration count. Same 16 grounded support-free starts, approved model, masses,
axes/limits, motors, gains, torque cap, action range and friction as v14.
There is no external support during learning, no reset after each footstep,
and the 4 s episode continues with alternating goals.

## Why change

The final v14 deterministic policy was probed from all 16 starts. It completed
36 kinematic steps, but only 21 advanced the torso by >=1 cm during that step.
Only one step combined >=1 cm torso advance, <=1.5 cm accumulated support-foot
slip and >=50 ms supported clear-air time. Mean final displacement was -6.4 cm
including motion immediately before falls; this is not a stable walking speed.
Source: `logs/diagnostics/forward_progress/v14.json`.
A recording of the older 1450-update GUI policy is in
`logs/diagnostics/g1_v14_grounded/`; it is a visual reference, not the exact final
policy used for the numerical baseline.

## Objective

The forward command is reduced to +0.05 m/s. Torso advance is measured from the
root position at the previous completed step (or initial reset) along the fixed
episode +X heading. This persists through the 50 ms post-touchdown hold; the
old liftoff-displacement buffer alone would have cleared before completion.

Support-foot contact-point slip speed is integrated over each step. Step quality
increases smoothly from 0 to full at 2 cm net torso advance and is discounted by
exp(-(support_slip/0.025)^2). Positive quality needs >=50 ms of genuine opposite
support with >=8 mm goal-foot clearance. Backward advance earns signed negative
quality, so forward/backward rocking cannot earn repeated positive quality.

A counted forward step requires >=1 cm torso advance, <=1.5 cm support slip and
>=50 ms supported clear-air time. Forward-step tiers are 1, 2 and 3; the reward is
quality-scaled, with only 0.05 flat credit for an in-place kinematic step. Immediate
touchdown credit falls from 0.3 to 0.05, liftoff from 0.4 to 0.15. Lift/swing rates
fall from 1.5 to 0.5. This keeps a small stepping incentive without making
in-place motion the main objective.

Continuous progress rewards torso forward velocity relative to positive
support-foot sliding, requiring actual bearing support and upright posture.
A sliding support foot reduces credit. Backward torso movement is penalized;
velocity tracking uses the same +0.05 m/s command. Existing contact-point slip,
knee proximity, joint, body motion, action-rate and physical-failure penalties
remain. No increased friction or hidden assistance is introduced.

## Validation

153 unit tests passed, covering zero advance, backward cycles, gradual advance,
unsupported hopping, support-foot dragging, legacy behavior and actor loading.
The new profile restored all 16 grounded starts, passed five free zero-action
control steps with no false credit/reset, and verified 15 scripted first-step
goal transitions without terminating or resetting the episode. Support/slip
counters and torso anchors restart only for the new goal. Observations/rewards
were finite and combined motor torque stayed <=7.5 Nm.
Report: `logs/diagnostics/forward_walk_validation/report.json`.
These checks do not claim a learned forward-walking result.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile advance --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 \
  --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v14_grounded_plusx/2026-11-23_05-30-31_516176/model_1499.pt \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v15_advance_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v15_advance_plusx/`.
Check `Walk/forward_step_event`, `Walk/forward_steps_in_episode`,
`Walk/body_advance_on_step_m`, `Walk/support_slip_on_step_m`, root displacement,
physical failures and video. Footstep count alone is insufficient.

Current run (UTC): `2026-11-23_06-48-47_797617`. Saved runtime settings verified after startup.
