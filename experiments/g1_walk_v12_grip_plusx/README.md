# v12: sole grip, contact slip and opposite-step symmetry

Goal: reduce foot sliding and the left-goal knee-ground contact seen in v11.
This remains a reset-based second-step task, not continuous walking.

## Physics

Soles and floor use static friction 1.0, dynamic friction 0.8, restitution 0,
average combine mode. These are provisional dry/rubber-like assumptions, not
measured hardware values. Previous soles and floor were both 0.5/0.5.
The session USD material is bound before cloning. Since USD binding alone did
not change the effective articulation material, the foot shape properties are
also set through PhysX after startup. Readback must match for every environment;
all non-foot shape materials remain unchanged. Original model USD files are
untouched. Masses, geometry, joint axes/limits, DC motors, PD gains, action scales
and the 7.5 Nm cap remain unchanged.

## Reward and policy

Inherited v11 supported lift, swing, bounded unloading, air-time budget and
landing success criteria are retained. Sliding is measured at the actual contact
point: v_contact = v_link + angular_velocity cross (contact_point - link_position).
If no finite contact point is available, link velocity is used as a fallback.
This avoids treating rotation around a stationary contact point as sliding.

Slip weight is 5, goal-foot drag 3, with an additional penalty for contact slip
above 0.03 m/s. The knee-cover minimum collision-mesh height is computed for all
eight monitored bodies. A smooth proximity penalty begins below 0.02 m, and
physical-failure cost increases from 1 to 2. Knee contact termination is retained.

A weak approximate sagittal mirror loss (coefficient 0.05) discourages left/right
policy bias. This is regularization only; synthetic mirrored rollouts are not
used in PPO. The 46-vector transformation swaps goals, contacts, loads, sole
heights, air times and swing displacements and uses correct vector/joint signs.
The robot has small geometric asymmetries, so symmetry is approximate.

The actor and exploration noise initialize from v11 model_1499. Critic, optimizer
and iteration count are fresh, so this run performs 1500 new PPO updates.

## Validation

130 unit tests passed, including contact-point rotation, material shape indexing,
mirror TensorDict input, knee proximity, actor-only initialization and legacy tests.
Matched physical probes ran the same deterministic v11 policy once from each of
12 real first-landing states. Mean per-case contact slip was 0.082091 m/s before
and 0.079582 m/s after the friction change (about 3.1% lower). Both had 6/12
successful second landings. This is a small physics-only improvement, not proof
that retrained walking will improve. Torque stayed <=7.5 Nm, observations/rewards
were finite, and no trial reset before 0.30 s (old) / 0.35 s (new).
Reports: `logs/diagnostics/grip_comparison/lift.json` and `grip.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile grip --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 \
  --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v11_lift_plusx/2026-11-23_00-49-57_377457/model_1499.pt \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v12_grip_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v12_grip_plusx/`.
The run stores actual sole material readback, assumed friction, reward/symmetry
settings, source code, initialization provenance and the 12-state reset bank.

Current run (UTC): `2026-11-23_02-31-31_664801`. Actor initialized from v11; 1500 new updates.
