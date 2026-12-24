# v18: commanded pace and supported two-step walking

Model, motor torque/speed limits, PD gains, action scale/filter/slew and grounded reset bank remain as in v17. No added forward lean, no stance knee target override, no external support during rollout.

Diagnosis: v17 noiseless 16-start evaluation ended in height failure in all starts (4 also tilt), mean duration 0.914 s and 1 completed load-confirmed step. Mean absolute final lateral displacement was 0.431 m. Examples showed forward speeds around 0.2–0.36 m/s against the 0.05 m/s command, falling waist height, and sometimes knee extension torque at the 7.5 Nm limit. See logs/diagnostics/v17_fall_direction/report.json and video_frames.jpg. Knee target caps of 23 or 20 degrees gave negligible improvement (duration 0.917 / 0.924 s versus 0.915 s), so these control overrides were not adopted; see logs/diagnostics/stance_guard/report.json.

New reward replaces the inherited progress/velocity terms. Progress saturates at the command rather than twice the command. Velocity tracking increases from 0.2 to 0.8. Penalize forward speed above 0.08 m/s, lateral speed above 0.15 m/s, lateral displacement beyond 0.10 m, loaded waist below 0.29 m and loaded downward velocity. Displacement and velocity use the episode's fixed forward/lateral axes. Forward-step event credit is discounted outside the lateral corridor. Existing slip, contact, load-transfer and safety terms remain.

A one-time +2 milestone requires two genuine forward load-confirmed steps, then 100 ms of retained support in the inherited 150 ms retention window, waist >=0.28 m and tilt <20 degrees. This does not terminate or reset the episode, and is not evidence of sustained walking.

Initialize only the actor from v17 model_1499.pt; reset critic, optimizer and PPO update count. 64 environments, GPU 1, 1500 new updates. Observation/action shape remains 54/6.

Validation: 184 unit tests pass. Physics validation report is saved to logs/diagnostics/steady_support_validation/report.json before training launch.
