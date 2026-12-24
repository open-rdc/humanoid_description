# v17: confirm receiving-foot load before switching the next goal

The original upright grounded-start bank, approved robot/model/masses, joint
axes/limits, motor profile, gains, action scales, 7.5 Nm cap and friction remain
unchanged. No forward-lean bias or external support is added. The v16 actor/noise
initializes this run; critic, optimizer and update count are fresh.

## Diagnosed issue

The v16 probe counted 30 steps across 16 episodes, but only 16 of those receiving
feet subsequently met a 50 ms load/share/slip condition. The second counted
landing often lost contact while the previous leg retained most load. All 16
trials eventually ended by knee contact. Source:
`logs/diagnostics/v16_fall_direction/report.json`.

## New transition

A qualified swing/forward touchdown still needs >=50 ms air time, >=8 mm peak
clearance, >=10 mm advance, >=5 mm lead and safe body posture. It starts a
pending transfer instead of immediately changing the goal after two-foot contact.

The receiving foot must carry >=55% of body weight in absolute normal force,
>=65% of total foot normal load, and slip <=0.06 m/s for 50 consecutive ms.
Only then is the step completed and the next swing goal selected. The previous
foot may unload during this process if the receiving foot genuinely carries the
load. Body/joint/controller states and episode time are never reset on a step.
The gait clock is synchronized to the next goal's initial phase only after
confirmation; it does not apply joint/root impulses or forces.

A contact dropout up to 50 ms retains the qualified landing history but resets
the load-hold timer. No load or success credit is granted without real contact.
Longer loss cancels the attempt and costs 0.25. This handles short contact chatter
without falsely declaring transfer.

## Dense learning signals

Receiving-load quality (absolute force, load share and slip) earns up to 0.5 for
improvement over the best previously achieved quality in that goal. Repeated
unloading/reloading cannot farm this reward. Transfer foot slip and pitch/roll
angular motion are penalized. Existing v16 support, placement, genuine-forward
step and physical-failure objectives remain.

After transfer, the new stance is monitored for up to 150 ms. Maintaining usable
load/share/slip for 100 ms earns a one-time 0.2; early loss costs 0.5 once. Loss
after the successful retention event is not charged again. This targets support
persistence, not mere impact.

Two new observations (pending-transfer flag and normalized load-hold timer) grow
the policy input from 52 to 54. Zero-padded input weights preserve the initial
v16 actor output exactly. Sagittal mirroring leaves both phase features invariant.

## Validation

177 unit tests passed: standing/contact-only rejection, absolute-load and share
thresholds, contiguous hold, old-foot unloading, short-dropout grace, timeout of
lost contact, mirrored TensorDict inputs, actor output preservation and bounded
retention events. Physical checks restore all 16 original starts with finite
54-value observations, finite rewards, no false initial step, no immediate reset,
no external support and torque <=7.5 Nm. Waiting states leave the swing goal
unchanged; phase/goal/count/time invariants are checked on any confirmed event.

The old policy and independent reference did not yet complete a transfer under
this new state machine. Thus the physical checks establish safe reset/waiting
behavior, not a trained transfer or successful walking. Positive load-confirmed
transitions are covered by tensor tests; the new behavior must be learned.
Reports: `logs/diagnostics/load_transfer_validation/report.json` and `reference.json`.

## Train

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py \
  --task g1 --g1_profile transfer --num_envs 64 --device cuda:1 --headless \
  --max_iterations 1500 --initial_pitch_deg 0 \
  --initialize_actor logs/rsl_rl/humanoid_6dof_g1_walk_v16_catch_plusx/2026-11-23_15-13-25_579948/model_1499.pt \
  --kit_args=--/renderer/multiGpu/enabled=false
```

Progress: `/tmp/humanoid_g1_walk_v17_transfer_training.log`.
Checkpoints: `logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/`.
Evaluate load-confirmed transfers, receiving-foot retention, consecutive genuine
forward steps, falls and fixed-camera video after 1500 new PPO updates.

Current run (UTC): `2026-11-24_03-07-02_353800`. Runtime settings verified. Initial stochastic PPO rollouts recorded finite nonzero confirmed-transfer and retention events; this is not a deterministic walking evaluation.
