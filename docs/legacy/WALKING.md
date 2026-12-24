> Current default: standing-first training (`--task stand`). See [STANDING.md](STANDING.md).
> The walking instructions below are legacy; use `--task walk` explicitly to
> reproduce old walking runs. New standing uses a separate provisional mass
> model and 52 observations, so these policies are not interchangeable.

# 6DOF walking, version 4: calibrated nominal posture and forward placement

Start a new run:

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task walk \
  --headless --motor_driver GDS68 --num_envs 32 --max_iterations 1500
```

Replay the latest v4 model:

```bash
/isaac-sim/python.sh scripts/play_humanoid_6dof.py --task walk --motor_driver GDS68
```

The default log root is `logs/rsl_rl/humanoid_6dof_walk_v4`. Earlier runs are
preserved. Old 27- and 34-observation policies cannot be loaded into this task;
its 48 observations include foot locations, progress since liftoff, the last
landing side and heading error. Retraining is necessary. `--log_dir PATH`
selects another root. Runs record task metadata and environment/reward/motor
source snapshots. In-progress training does not pick up code changes.

## Forward-step conditions

A landing receives the new forward-placement reward only when all are true:

- The landing foot actually lifted off after contact, and was airborne for
  0.08–0.45 seconds.
- It alternates with the previous landing; simultaneous landings are excluded.
- The other foot is supporting the body at touchdown.
- The foot advanced at least 2.5 cm from its liftoff position.
- The body advanced at least 1 cm during that swing.
- The landing foot is at least 1.5 cm ahead of the other foot.

Placement reward saturates at 8 cm of foot advance. These distances are measured
along the initial episode heading in world coordinates, independent of torso
pitch or yaw. Increasing them too far can make early successful steps rare.
They are configurable in Humanoid6DofEnvCfg.

Swing shaping uses signed forward increments while the foot is airborne and the
body moves forward. Backward swing undoes credit; waving a foot with a stationary
body earns zero. Feet-air-time credit is now contingent on a valid forward
landing, so lifting a foot and replacing it in place cannot earn that reward.
Forward displacement is measured between physics steps before any reset; reset
teleports cannot count as progress. The forward speed/progress terms use the
initial episode heading instead of the rotating body x-axis.

## Controller and gait

- GIM8108-8 DC motor approximation unchanged: GDS68 48 V, continuous torque cap
  7.5 Nm, stall curve intercept 22 Nm, maximum output speed 320 rpm.
- Simulation position PD: P=60 Nm/rad, D=0.2 Nm/(rad/s), with physics at 480 Hz and policy at 60 Hz. These are tuning values,
  not measured hardware gains.
- Action smoothing alpha=0.35; target changes limited to 2.5 rad/s and clipped
  to joint limits.
- Actions in CONTROLLED_JOINTS order: hip roll L/R +/-0.18 rad, hip pitch L/R
  +/-0.45 rad, knee L/R +/-0.40 rad. Roll range is slightly reduced and pitch
  range slightly increased to allow forward reach without amplifying sway.
- Gait period 0.8 s, opposite foot half a cycle later, stance ratio 60%.
  Brief double support is allowed. The policy chooses its joint commands;
  no joint sine trajectory is imposed.

## Reward balance

Weights are per policy step, rather than per second.

| Term | Weight / behavior |
| --- | --- |
| Forward velocity tracking | 5.0; target 0.5 m/s, sigma=0.30 m/s, zero-speed baseline subtracted |
| Forward progress | 2.0; signed forward speed / target clipped to [-1, 1] |
| Forward landing | 2.0; event reward proportional to advance up to 8 cm |
| Forward swing | 0.30; signed swing increment, gated by actual body motion |
| Alternating phase/contact match | 0.35; gated by forward motion, including low-speed motion |
| Feet air time | 0.5; only valid forward landings receive credit |
| Upright / alive | 0.10 / 0.02 |
| Waist height | 0.30; prefer 0.32 m, retain low-stance penalty below 0.30 m |
| Foot slip | 1.0; horizontal contact-point speed squared while touching ground |
| Both feet airborne | 1.0 |
| Body lateral / vertical speed | 0.8 / 0.5 |
| Roll/pitch tilt | 3.0 plus an extra roll weight of 1.0 |
| Heading error | 0.5 times (1 - alignment with initial heading) |
| Roll/pitch / yaw angular speed | 0.25 / 0.10 |
| Raw action change | 0.04, before smoothing |
| Joint velocity / acceleration | 2e-4 / 1e-7 |
| Fall termination | 2.0; timeouts are excluded |

Joint speed regularization was reduced from 0.002 after v2 logs showed a penalty
around 2.4 dominating rewards. Gait matching no longer requires an already good
velocity-tracking score: that gate was suppressing the early learning signal.
Standing still earns no forward, phase/contact, swing or landing reward.
Swing-foot motion does not count as slip. Contact-point velocity includes the
foot's angular velocity and the lever arm to its actual ground contact point.

Height below 0.20 m, tilt over 60 degrees, and knee-area ground contact still
terminate an episode. Knee contact is forbidden as soon as detected above 1 N.
Motor limits, forbidden knee contact and the smoothness safeguards are retained.

## Evaluation

TensorBoard records each reward/penalty, forward velocity, net episode forward
distance, valid forward landing rate and step advance, foot contacts, slip,
flight fraction, body height and tilt. Inspect playback and compare multiple
seeds. Total reward alone cannot establish good walking, and totals from earlier versions and
v4 are not directly comparable. Short smoke tests validate execution and state
handling, not convergence. 1500 iterations is a starting budget, not a guarantee
of natural walking or safe hardware transfer.

Behavior tests without starting Isaac Sim:

```bash
/isaac-sim/python.sh -m unittest discover -s tests -p test_humanoid_walk.py -v
```

## Current initial stance

The user restored all six initial joint angles and PD references to zero.
Waist mass is 2 kg. The previous calibrated angles are archived in
`logs/diagnostics/stance_search/previous_calibrated_pose.json`. Ground clearance
is still computed from foot geometry, and default initial pitch remains zero.
The retained controller uses 480 Hz physics and D=0.2. The historical measurements
below describe the earlier calibration and do not apply to the restored pose.

## Historical calibrated stance

`standing_pose.json` supplies the six nominal joint angles, used both at reset
and as the zero-action PD reference. Foot clearance is recomputed by USD joint-tree
forward kinematics at those angles. Initial random joint offsets are disabled.
The waist starts around 0.327 m, with COM projection between the feet instead of
approximately 11 cm behind them. Use the default initial pitch of zero; the
previous 3-degree global-lean experiment is not part of this calibration.

The explicit controller now uses 480 Hz physics and D=0.2 to reduce the large
joint oscillations seen at 120 Hz / D=2. This is simulation tuning, not a measured
hardware parameter. Motor torque/speed limits are unchanged. No static support
bias is enabled in the selected posture.

**This is an improved start, not a proven stable standing controller.** A
standalone zero-action check lasted about 1.82 seconds before the unchanged
height reset, compared with 0.25 seconds before calibration. Both-feet-airborne
fraction fell from about 32% to below 1%, and maximum joint speed from 33.5 to
2.84 rad/s. Longer-duration passive standing remains unresolved; the feet have
rounded bottoms and a narrow fore/aft support region.

Run the diagnostic to inspect the baseline without a policy:

```bash
/isaac-sim/python.sh scripts/diagnose_humanoid_6dof.py --diagnostic_steps 300
```

The optional `--stance_file PATH` selects another JSON with exactly six
`joint_positions` in radians; `--initial_pitch_deg` remains available for
experiments. Replay must use the same nominal posture as training. New runs
archive their pose in `standing_pose.json`; old models with a different pose
are rejected rather than silently replayed against different joint references.
See `logs/diagnostics/stance_search/REPORT.md` for measured results and limitations.

## 遊脚の膝曲げ誘導

膝制限を伸展〜90度にした後、歩行報酬へ遊脚の膝曲げを追加。
目標は遊脚の始終10度、中盤45度（モデル角度ではなく推定伸展位置基準）。
予定された遊脚が非接地で反対脚が接地し、前進中・胴体の傾き約26度以内・胴体高さ0.30m以上の場合だけ、最大0.6/stepを与える。
両足接地・両足空中・静止・後退ではこの追加報酬はゼロ。
膝のaction scaleだけ0.40から0.70radへ拡大し、既存のフィルタ・目標角速度制限・物理角度制限・モータートルク制限を維持。
歩行モードの既定設定なので、以前のaction scale=0.40で学習した方策は以前と同じ動作にはならない。保存されたtrain_source.py/task_config.jsonで各実行の設定を確認すること。

実行ログ: `/tmp/humanoid_walk_knee_swing_training.log`
保存先: `logs/rsl_rl/humanoid_6dof_walk_knee_swing/`
