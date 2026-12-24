# v22: preserve v21 stepping and learn two alternating loaded landings

The v21 model_1499.pt remains unchanged in its original run. Source stepping observations and useful initial states are saved in logs/diagnostics/v21_steps. In the 16-state deterministic diagnostic, seven starts produced one forward step under the diagnostic's stricter clearance/support criteria; continuous alternating walking was not established. Single-environment filmed replays also showed alternating low foot motion with residual slipping.

This new experiment removes the requested-side 85%-load success objective. It learns two alternating forward foot placements, each confirmed by real receiving-foot load for 50ms, followed by 100ms of support after the second landing. This is a short walking curriculum, not proof of sustained walking.

## Keep the learned behavior

Reuse the entire v21 actor and learned action noise. Expand only its first input layer from58 to67 by adding nine zero-weight columns. Keep the final Gaussian-mean Tanh, original model/mass/COM, motor curve and total torque cap7.5Nm, PD60/0.2, action scales(0.6,0.6,0.25,0.25,0.25,0.25), filter0.35 and target slew2.5rad/s. Keep the v21 static motor gravity feedforward and bounded hip-roll load feedback. First58 observation meanings remain compatible. Before the first confirmed step the same original58-vector gives the same source action output. After a confirmed step, the requested support side becomes the receiving side and the feedback target is70%, allowing the other foot to unload. The legacy command observation stays0 for source-actor compatibility; the new fixed forward-progress reward saturates at0.05m/s.

Critic, optimizer and PPO update count start fresh. The actor source path/SHA256 and actual imported action-noise values are saved in the new run metadata. No model file or source checkpoint is overwritten.

## Step proof

Either foot may take the first step. Later steps must alternate. A touchdown candidate requires airborne time>=50ms, peak whole-sole clearance>=4mm, at least2 control frames (33ms) of >=4mm clear air while the opposite foot carries>=35% body weight, cumulative opposite-foot slip<=2cm during the swing, forward foot advance>=1cm, torso advance>=5mm, foot lead>=-5mm, torso tilt<25deg, root height>0.26m and no physical fall. Lower clearance than earlier trials deliberately allows the emerging low foot motion to improve gradually.

The receiving foot must then stay in contact, carry>=35% body weight and>=40% of total foot load, have contact-point speed<=0.06m/s, and meet the same posture/height conditions with downward root speed no worse than0.15m/s, for50 consecutive ms. Candidate contact loss cancels it; dwell restarts if load or slip fails. Pending time is capped at250ms and cumulative receiving-foot slide at1cm. Only one pending foot can complete at a time; an initial standing pose, repeated same-side touchdown or unsupported hop cannot count.

First confirmed step pays+1, opposite-side second step+2. After the second step, require the receiving foot to carry>=50% body weight and>=50% of total load, with the contact/slip/posture conditions, for100ms. Success then pays+4 and terminates the curriculum episode. There is no root/joint reset or teleport between steps. Physical failure or4s timeout also ends the episode.

## Reward changes

Remove v21 load-tracking, COM-to-requested-load-allocation and best-load-progress rewards. Add modest supported forward progress (weight0.5, positive credit capped at0.05m/s) and a small expected-foot clearance reward (weight0.15, limited air-time budget, no grounded or unsupported-hop credit). Preserve the existing posture, angular/vertical motion, height, action-rate, joint-velocity and time costs. Increase contact sliding cost only from2 to3. Physical failure-2; unsuccessful timeout-0.5. No new penalty stack or fixed forward lean is introduced.

## Observations

67-vector: compatible v21 prefix58; expected-next-foot one-hot2 (zero before first step); pending-receiving-foot one-hot2; step count/2; per-foot air ages2; receiving dwell timer; post-second support timer. The mirror function swaps expected/pending side flags and air ages while leaving scalar progress unchanged.

## Validation and training

224 unit tests pass: alternating two-step sequence, three-frame receiving dwell, six-frame second-stance retention, same-side rejection, scrape/hop/low-load/slip rejection, contact-loss cancellation, expected supported clearance, symmetry/TensorDict handling, actor-output/noise preservation with a fresh critic and update counter. Physics report: logs/diagnostics/two_step_validation/report.json. It verifies67 observations, exact original grounded bank restore, matching source actor outputs, no false steps under zero actions, finite rewards, event load/slip/dwell checks, no episode reset at step events, target slew<=2.5rad/s, torque<=7.5Nm, no external support and complete reset isolation. Pre-training source-actor measurements are not a v22 learning result.

Train64 environments on GPU1 for1500 new PPO updates from v21, using profile twostep. Log /tmp/humanoid_g1_walk_v22_twostep_training.log. Judge confirmed alternating steps, landing slip and retained support from original grounded starts; do not compare raw reward totals across tasks.
