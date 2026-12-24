# Standing-first training

The default task is now `stand`. Use this stage before introducing forward
commands or alternating stepping. This change does not automatically transition
the policy into walking after a fixed number of iterations.

## Model and nominal posture

Standing uses `usd/humanoid_6dof_stand.usda`, a separate layer over the original
floating-base model. Original URDF/USD joint origins, axes and geometry are
unchanged. Waist mass remains 2 kg; body mass remains 2.81844 kg. Total model
mass is about 9.28228 kg.

The original body_link COM was outside its geometry. With user approval, the
standing layer approximates COM/inertia from the collision mesh. Because that
mesh is open, the assumption is **uniform surface density, thin shell**, not a
solid and not measured CAD/assembly properties. The actual battery, electronics
and payload distribution remain unknown. See
`logs/diagnostics/standing_model/mass_properties.json` for all values.

`standing_task_pose.json` is computed using the provisional COM and waist mass
2 kg. Initial joint angles and zero-action PD targets use the same posture;
height is calculated by forward kinematics to give approximately 1 mm foot
clearance. The old zero-angle `standing_pose.json` is kept for legacy walking.
No static support-torque bias is enabled.

## Standing controller and learning

- GIM8108-8 DC/PD, P=60, D=0.2, physics 480 Hz, policy 60 Hz; GDS68 continuous
  torque cap 7.5 Nm and maximum output speed 320 rpm remain unchanged.
- Small residual joint targets: roll +/-0.12 rad, hip pitch/knee +/-0.20 rad;
  action filter alpha=0.35, target slew limited to 1.5 rad/s.
- No gait-phase progression, forward tracking, alternating-contact, swing,
  forward-landing or feet-air-time reward.
- Positive rates for upright posture, reference height, staying near the start,
  low horizontal speed, two-foot support and COM above actual contact points.
- Costs for tilt, height error, body motion, slip, foot lifting, fast joint motion,
  action changes, knee contact and episode termination.
- Reward/cost rates are multiplied by policy dt; the terminal fall cost is a
  one-time event. This keeps critic scale independent of the step rate.
- 52 observations, including COM/support offset and start-position offset.
  Empirical observation normalization is enabled for actor and critic.
- Fixed learning rate 1e-4, value-loss coefficient 0.5, initial exploration std
  0.20. An early unnormalized pilot was rejected after it failed to improve and
  its adaptive learning rate collapsed to the lower bound.
- Episode limit about 10 s. Height below 0.20 m, tilt above 60 degrees,
  forbidden knee-area ground contact above 1 N, or horizontal drift above
  0.20 m terminate the standing episode.

## Commands

New training from scratch:

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task stand --headless --device cuda:1 --motor_driver GDS68 \
  --num_envs 32 --max_iterations 1500
```

Results are stored under `logs/rsl_rl/humanoid_6dof_stand_v2/<run>/`.
Each run saves task/mass metadata, nominal angles, source snapshots and models.
`--max_iterations` is a **total** iteration target. Resume the same task/model:

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task stand --headless --device cuda:1 --num_envs 32 \
  --resume_checkpoint /absolute/path/to/model_100.pt --max_iterations 1500
```

Stop training before GUI playback to avoid the observed concurrent Kit shader
initialization hang. Replay latest saved standing policy:

```bash
/isaac-sim/python.sh scripts/play_humanoid_6dof.py \
  --task stand --device cuda:0 --motor_driver GDS68
```

Headless evaluation, with metrics captured before automatic resets:

```bash
/isaac-sim/python.sh scripts/play_humanoid_6dof.py \
  --task stand --headless --device cuda:0 --play_steps 1200 \
  --eval_report /tmp/standing_evaluation.json
```

Zero-action check, without a learned controller:

```bash
/isaac-sim/python.sh scripts/diagnose_humanoid_6dof.py \
  --task stand --headless --device cuda:0 --diagnostic_steps 300
```

Legacy walking is only available explicitly through `--task walk`, using its
original model and logs. Its 48-observation models cannot be loaded into this
52-observation standing task. A later low-speed walking curriculum must retain
the validated standing model and use a compatible policy interface; it is not
implemented by silently loading this policy into the legacy walking task.

## What counts as success

Check deterministic replay, not just training reward. Record episode durations,
full-length timeouts versus falls, tilt, drift, speed and double-support ratio.
Several full 10-second episodes with small drift/tilt and consistent foot support
would be an initial target; multiple seeds and disturbances still need testing.
The current implementation/test pass is not proof that stable standing has
already been learned, and the provisional mass model is not hardware-validated.

Behavior tests:

```bash
/isaac-sim/python.sh -m unittest discover -s tests -p 'test_humanoid_*.py' -v
```

## Diagnosing an early reset

Bounded standing replay can optionally use `--eval_ignore_drift` with
`--eval_report`. This disables only the distance cutoff for that diagnostic run,
while recording that the cutoff was exceeded. Height, tilt and knee termination
stay active. It is not available for training and does not count as meeting the
normal standing task's position requirement.

Evaluation reports distinguish physical falls (height/tilt/knee), drift-only
resets, full episode timeouts and the unfinished final episode. Reports include
pre-reset COM/support offset, joint positions/targets/velocities/torques, motor
torque saturation, position-command clipping and filtered foot forces.
