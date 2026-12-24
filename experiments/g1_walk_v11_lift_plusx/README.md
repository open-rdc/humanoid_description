# v11: supported opposite-foot lift instead of grounded dragging

Separate fresh training profile `lift`, from the same 12 recorded first-landing
states as v10. The approved model snapshot, masses, joint axes/limits, 48 V DC
motors, 7.5 Nm cap, PD 60/0.2, physics/control rates and 0.25 action scales are
unchanged. v10 retains its original profile, reward module and checkpoints.

## Changes

- Forward progress weight reduced from 1.0 to 0.15; velocity tracking from 0.5
  to 0.05. Both require the goal foot to be out of contact and at least 8 mm
  above the ground, with real opposite-foot support and a safe body pose.
- Supported goal-foot lift and forward swing weights increased to 1.5 each.
- Load-transfer credit is bounded by improvement over the best support fraction
  previously reached in the episode. Holding an unloaded foot earns no stream.
- Swing rewards have a cumulative 0.25 s budget per episode. Excessive air time
  remains penalized. No survival or phase/contact-match reward is used.
- Foot slide penalty uses equal per-contact weighting (3.0), with an additional
  goal-foot drag penalty (2.0). Low normal force cannot hide sliding a foot.
- Supported liftoff event 0.4, qualified forward touchdown 1.0, and successful
  safe double support 4.0. Failure -1.0 and unsuccessful timeout -0.5.
- The 46-element observation adds sole heights, foot air times, forward swing
  displacement, waist height and episode time to the previous 38 features.
- Success still requires opposite-foot air >=50 ms, peak clearance >=8 mm,
  forward swing >=10 mm, landing lead >=5 mm and safe double support >=50 ms.
  This is a second-step task, not a demonstration of continuous walking.

## Validation

121 unit tests passed, including grounded-drag, low-load slip, hopping, hovering
and symmetry checks. All 12 reset states continued for five control steps in
this profile without an immediate reset, false success, nonfinite observations
or a torque above 7.5 Nm. Report:
`logs/diagnostics/landing_lift_reset_validation/report.json`.

A 128-case two-stage action probe on four representative first-landing states
found safe supported >=8 mm lifts for 0.133 s on the left and 0.150 s on the
right, with the original model and 7.5 Nm cap. These are short lift feasibility
checks; neither sustained balance nor a successful second landing is claimed.
Report: `logs/diagnostics/landing_liftoff/report.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile lift --num_envs 64 --device cuda:1 \
  --headless --max_iterations 1500 \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v11_lift_training.log`.
Runs: `logs/rsl_rl/humanoid_6dof_g1_walk_v11_lift_plusx/`.
The run saves its exact source, reward weights, initial-state bank and model
metadata. Verify deterministic replay and video after 1500 PPO updates.

Current run (UTC): `2026-11-23_00-49-57_377457`. Fresh policy, 64 environments, 1500 updates.
