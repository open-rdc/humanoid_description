# v13: stabilize after the opposite-foot landing

A separate second-step profile, `settle`, initialized from the v12 actor.
The approved robot model, mass properties, joint limits/axes, 48 V DC motors,
7.5 Nm cap, gains, action scales and 480/60 Hz rates are unchanged. Floor and
sole friction remain static 1.0 / dynamic 0.8, with per-environment PhysX readback.

## Success

A real opposite-foot swing must still have >=50 ms air time, >=8 mm peak
clearance, >=10 mm forward advance and >=5 mm landing lead. After landing,
consecutive stable double support must last 200 ms instead of 50 ms.

During this stable interval both feet must have valid contact points, each
support >=10% of robot weight, and contact slip <=0.05 m/s. Body angular speed
must be <=1 rad/s, vertical speed <=0.10 m/s, lateral speed <=0.08 m/s and
absolute forward speed <=0.35 m/s. The existing safe-pose gate (tilt <25 degrees,
waist >0.26 m, no physical fall) remains in effect. The condition allows forward
motion; it does not require stopping the robot.

A motion/slip violation restarts the consecutive hold timer. Losing foot contact
or safe posture cancels the attempt. Initial double support cannot start a
landing attempt. Success terminates on the same frame after the full interval.
The episode timeout remains 2 s.

## Objective and inputs

Immediate qualified-touchdown credit is reduced from 1.0 to 0.3. A stable 200 ms
landing retains the 4.0 success event. Post-landing angular motion, vertical and
lateral velocity receive additional continuous penalties. Goal-foot tangential
speed on touchdown receives a bounded event penalty. A bounded 0.5 bonus rewards
improvement in the longest consecutive stable hold reached in an episode, so
repeatedly breaking and rebuilding a short hold cannot farm this bonus.
Existing supported lift/swing, sliding, knee proximity and failure costs remain.

The observation is expanded from 46 to 48 with landing-attempt and hold-progress
features. The old actor's input matrix is expanded with two zero columns, which
preserves its initial outputs exactly. The critic, optimizer and update counter
are fresh. A 48-feature sagittal mirror function keeps both new features
invariant; weak mirror regularization remains enabled.

## Validation and baseline

138 unit tests passed, including strict 200 ms timing, stability interruptions,
contact-loss cancellation, load/slip/motion gates, mirror TensorDict inputs and
actor-output-preserving padding. A physical probe restored all 12 serialized
states with finite 48-element observations and finite rewards, without an
immediate reset or torque above 7.5 Nm.

The unchanged deterministic v12 actor, allowed to run beyond the old early
success termination, reached qualified touchdowns from 11/12 starts but held
the new stable condition for 200 ms in 0/12 cases. It ultimately failed by tilt
(8 cases) or knee contact (4 cases). Across the 69 post-landing pending frames,
mean absolute pitch rate was 2.13 rad/s and mean goal contact-point speed was
0.0844 m/s. This motivates learning post-landing control; it is not a new result.
Report: `logs/diagnostics/landing_settle/report.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile settle --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 \
  --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v12_grip_plusx/2026-11-23_02-31-31_664801/model_1499.pt \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v13_settle_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v13_settle_plusx/`.
This run performs 1500 new PPO updates and retains the existing profiles for
historical checkpoint replay. Evaluate both sides and video before claiming
continuous walking.

Current run (UTC): `2026-11-23_03-51-39_147354`. Initialization and 64-environment material readback verified.
