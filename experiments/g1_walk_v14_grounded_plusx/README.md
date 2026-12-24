# v14: alternating steps from a grounded, support-free start

The starting condition is the successful grounded-preparation diagnostic, not a
moving first-landing state. A fresh 46-observation policy learns alternating
steps; previous landing-policy checkpoints remain available for replay.

## Initialization

`capture_humanoid_grounded_bank.py` creates real preparation trajectories at the
existing nominal stance: 1 s of bounded torso support and PD position hold,
followed by 0.2 s support taper. The wrench composer is completely cleared.
States are captured after 1, 3, 5 or 7 additional free physics control steps.
Actual velocities and controller memory are retained, not artificially zeroed.
Root XY alone is normalized to the environment origin.

The resulting bank contains 16 starts with balanced first-goal sides. Both feet
carry >5 N each, root speed is <0.05 m/s, and angular speed is <0.3 rad/s. During
learning each reset restores one prepared state, instead of repeating the fixture
simulation. Solver warm-start impulses are not serialized, so cold-contact reset
continuation is explicitly checked. The preparation support never appears in
any learning rollout, and task creation/reset/reward guard against an active
external wrench composer.

Model geometry, masses, joint axes/limits, motor profiles, 7.5 Nm cap, PD gains,
action scales and rates are unchanged. Floor and sole friction remain 1.0 static /
0.8 dynamic, with actual PhysX readback in all environments.

## Alternating-step objective

Uses the v12 supported lift, forward swing, contact-point slip, knee proximity and
weak mirror loss objectives. The regressed v13 200 ms/low-speed success gate is
not used. A qualified foot landing requires >=50 ms airborne, >=8 mm peak
clearance, >=10 mm forward advance, >=5 mm lead and 50 ms safe double support.

Completing a step DOES NOT reset root pose, joints, controller memory, physics
or episode time. The goal switches to the opposite foot; only per-goal reward
memory is cleared. The first completed step earns 1, the second 2, and subsequent
steps 3 each. Qualified touchdown earns 0.3, supported liftoff 0.4 once per goal.
Physical failure costs 2. A no-step timeout costs 0.5; episodes that completed at
least one step receive no timeout cost. Continuous time/slip/motion penalties
remain. Episodes end on physical failure or at the 4 s horizon.

This is training for alternating motion, not evidence of learned walking.

## Validation

145 unit tests passed. All 16 bank states restored exactly in serialized root,
joint and controller fields. Five zero-action control steps produced finite
46-element observations/rewards, no immediate failure, no false step credit and
no external support. A scripted independent first-step probe verified transitions
on 15/16 starts, covering both sides. At those events the goal changed, count
increased and episode time advanced without resetting/terminating the episode.
Torque remained <=7.5 Nm throughout. This does not establish a learned second
step or continuous walking.
Report: `logs/diagnostics/grounded_walk_validation/report.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile grounded --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v14_grounded_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v14_grounded_plusx/`.
Check `Walk/completed_step_event`, `Walk/steps_in_episode`,
`Walk/two_steps_fraction`, physical failures and contact slip. The existing GUI
is the preparation diagnostic; it does not display this headless training.

Current run (UTC): `2026-11-23_05-30-31_516176`. All saved run settings verified after startup.
