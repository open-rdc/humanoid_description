# v20: short landing and whole-body COM catch-up

## Evidence

The deterministic final v19 policy was measured from all 16 original grounded states before automatic reset. At the first touchdown, the whole-body COM was behind the receiving sole's projected rear edge in all 16 cases, by 22.8 mm on average. The receiving foot center advanced 48.2 mm while mean COM forward velocity at touchdown was -0.0478 m/s. The simplified sagittal capture estimate was also behind that edge in all 16 cases (mean 32.2 mm). Mean first-episode duration was 0.510 s.

COM and foot positions use the same episode-start coordinate frame. Capture estimate = COM_x + COM_vx * sqrt(COM_height/g); it is a simplified momentum indicator, not proof of 3D stability. Sole bounds are projected collision outlines, not measured contact patches or center of pressure. See logs/diagnostics/v19_com_landing/report.json and com_landing.png. Offscreen side_view.mp4 shows the same final v19 policy from two original starts, with a red whole-body COM marker at 4x slow motion. The marker is visual only; orthographic projection preserves its X/Z position despite shifting camera depth for visibility. The diagnostic deliberately uses diagnostic_capture_x_m to avoid mixing the parent's world-frame capture log with episode-relative foot bounds.

Three matched physical comparisons kept the same final v19 actor and 16 starts per setting. Hip pitch gains 0.7/0.5 and coupled pitch+knee gains 0.8/0.6 increased actual foot advance, rather than reducing it. Hip pitch gains 1.2/1.4 slightly reduced the gap but did not solve the backward COM motion or substantially increase duration. None of these control-scale changes is adopted. Reports are in logs/diagnostics/v19_short_pitch_comparison, v19_coordinated_pitch_comparison and v19_compact_leg_comparison.

## Changes

Keep the approved model, mass/COM, motor curve, 7.5 Nm total torque cap, gains, six 0.25 rad action scales, filters, slew limits, grounded reset bank and upright posture.

Retain v19's short handoff curriculum. Replace its inherited foot placement target with a capture-aware target bounded to 10–20 mm ahead of the lift-off foot center. Remove the inherited reward for moving the swing foot farther ahead relative to the body. Existing placement reward now points to the short target. Positive body-progress reward saturates at the 0.05 m/s command, without adding an overspeed penalty.

Before both the 100 ms double-contact handoff and the 50 ms supported next lift, require whole-body COM_x >= receiving heel -5 mm, COM_x <= receiving front +20 mm, sagittal capture within heel -10 mm to front +20 mm, and COM_vx >= -0.02 m/s. Existing load, slip, tilt, height, downward-velocity and genuine-forward-first-step conditions remain. These are sagittal curriculum gates, not a safety certificate.

After the first valid forward touchdown, pay a bounded +0.75 total for new best forward COM motion toward a fixed receiving-heel anchor. It requires both feet in contact, waist >=0.28 m, >=40% body weight on the receiving side, low receiving-foot slip <=0.03 m/s and no physical fall. The anchor is frozen at touchdown, so foot retreat alone cannot earn this progress. Stationary posture receives no progress stream. No new penalty terms are added.

The policy still has 56 observations. Existing COM-relative foot/capture features provide the geometric feedback. Its Gaussian action mean has a final Tanh (mean in [-1,1]); action sampling, physical clipping and joint control limits remain unchanged. Initialization reuses v17 hidden actor features but resets the final actor mean head to zero and exploration std to 0.5. Critic, optimizer and PPO counter start fresh. This avoids inheriting the large saturated output head that returned in v19. Playback and resume install the same Tanh before loading. Checkpoint state shapes remain compatible within this separate compact profile.

Success remains one forward handoff plus a supported next-foot lift; it terminates the curriculum episode, and does not establish sustained walking or a second landing.

## Validation and run

198 unit tests pass, including short-target bounds and translation invariance; COM/momentum gate rejection; forward-only one-time progress; the integrated handoff/next-lift gate; bounded mean, actor migration, fresh critic/noise/head, and checkpoint round trip.

Physics validation: scripts/validate_humanoid_compact.py, logs/diagnostics/compact_validation/report.json. It restores all 16 real grounded states exactly, checks no false transition from zero actions, then uses the untrained compact head plus std=0.5 action noise to check finite observations/rewards, no external support, load/gait/time continuity at any observed handoff and torque <=7.5 Nm. No success during this untrained smoke test is claimed.

Training: compact profile, 64 environments, GPU 1, 1500 new PPO updates from the v17 representation. Log: /tmp/humanoid_g1_walk_v20_compact_training.log. Compare learned touchdown COM gap, forward velocity, genuine handoffs and supported next lifts, rather than reward totals across profiles.
