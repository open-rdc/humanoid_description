v26 straight walking / 2026-11-27
Motivation: v25 lasted longer but median final +X displacement 0.027m and median absolute lateral drift 0.983m over the original 16 starts. All 16 drifted to +Y. Initial goal side is balanced 8/8; a mechanical/control cause of the bias has not been conclusively isolated.
Initialize actor and noise from saved v24 model_1499.pt (better original forward behavior), fresh critic/optimizer. Original USD, stance, bank, joint limits, motor, controller, 69 observations, step qualification and contact material retained.
Opt-in --straight_walk selects StraightWalkTask; saved metadata restores this variant on checkpoint replay.
Replace old slip-gated forward reward (saturating at .05m/s) with positive +X speed term (2/s, saturating at .12m/s) and speed tracking term (up to1/s, gated to zero when stationary). Keep original foot-slip penalty and loaded alternating-step bonuses. Add costs for lateral speed, lateral offset from initial line, heading error, backward speed, and low forward speed after2s. All continuous rates multiplied by control dt.
500 updates at8s,500 at12s,500 at20s;1500 new updates. This is a fixed horizon curriculum; improved walking must be evaluated after training, not inferred from reward.
Validation: 5 direction-reward tests,8 sustain/curriculum tests,12 loaded-step tests passed. Runtime:16 environments x120 steps, finite observations/rewards/log terms, no fixed base or external wrench, peak torque7.5Nm.
Run: bash experiments/g1_walk_v26_straight_plusx/train.sh
Log: /tmp/humanoid_g1_walk_v26_straight_training.log
