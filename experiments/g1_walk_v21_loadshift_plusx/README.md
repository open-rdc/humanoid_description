# v21: learn the transition to near-ground unilateral support

This curriculum learns bilateral grounded stance -> 85% load on a requested side -> qualified hold for 200 ms. It is preparation for walking, not walking or proof of a reachable continuous gait.

## Evidence and scope

Previous geometric search found upright endpoints with support hip roll near -27 degrees. The old +/-0.25 rad command range excluded those endpoints. Initializing at the endpoints with static motor gravity feedforward held the qualified support condition for 1.117 s (left) / 0.450 s (right), but 64 tested motor-driven transitions from the original bilateral bank failed. Transfer trials showed hip-roll tracking errors and saturation at 7.5 Nm. Endpoints require roughly 7.2 Nm and leave little torque reserve. See logs/diagnostics/quasistatic_support.

Keep the approved model, mass/COM, DC motor curve, total 7.5 Nm torque cap, stiffness60/damping0.2, action filter0.35 and target slew2.5 rad/s. Increase only hip-roll command scale to0.6 rad (34.4 degrees); hip-pitch/knee scales remain0.25 rad. Add bounded roll load feedback (gain0.12 rad per load-share error, cap0.06 rad) and a motor gravity feedforward estimate, low-pass0.2 at60Hz. The physical joint limits still clip targets. No external body wrench is applied. The DC actuator clips the sum of PD and feedforward, so compensation cannot add torque beyond the motor limit.

## Controller

Vectorized GPU moment balance uses actual body COM/masses, joint pivots/axes, contact points and normal-load allocation. It is a static approximation, not full inverse dynamics or balance proof. Ignore gravity feedforward when measured foot load is below50% body weight. Feedforward and load-share filters reset on every episode. Feedback uses the empirically measured sign: increase left share with negative left-roll and positive right-roll corrections. Policy residuals can counter or augment the bounded correction.

## Observations and actor

58 observations. Core G1 state32 + contact/load4 + requested support side2 + sole heights2 + root height1 + COM-relative foot XY4 + COM velocityXY2 + requested load share1 + filtered left share1 + hold timer1 + feedforward torques6 + episode time1 + roll-feedback scalar1. Role flags now mean requested SUPPORT side. All extra controller/time states are observed. Sagittal mirror explicitly swaps/complements/signs the new fields. Fresh actor and critic: final Gaussian mean head zero, std0.35, final mean Tanh for bounded mean. No saturated previous actor is imported. Replay/resume installs the same mean Tanh before load.

## Objective

Requested own-foot share ramps smoothly from0.50 to0.85 over1s. Reward load tracking and COM alignment with the desired foot-load allocation. One-time best-load progress pays up to+1. Qualified success pays+4 and terminates the episode. Costs: torso tilt, angular/vertical speed, root-height error, contact slip, action changes, joint velocity and time. Physical failure-2; unsuccessful4s timeout-0.5. No forward-speed, swing-height, touchdown or walking rewards remain in this curriculum.

Success requires: requested support-side contact; own share>=0.85; own normal load>=0.75 body weight; opposite normal load<=0.15 body weight; total foot load>=0.8 body weight; root height>=0.28m; tilt<20deg; abs vertical speed<0.05m/s; root angular speed<0.75rad/s; support contact-point speed<=0.03m/s; opposite sole height<=3mm; no physical failure. These must hold consecutively for200ms after the1s load ramp. No high-lift action is requested.

All episodes start from the original16 real grounded bank states, with their actual released-support states. No endpoint initialization, root correction mid-rollout, success teleport or external support is used.

## Validation / run

213 unit tests pass, including gravity sign/units/translation invariance, contact moment cancellation, load feedback sign/bounds, target ramp, low-load/low-motion success gates, 58-vector/TensorDict symmetry and bounded policy checkpoint round trip. Physics validation: logs/diagnostics/loadshift_validation/report.json.32 trials (16 original starts for zero mean and16 for exploratory std0.35), exact root/joint restoration, finite reward/observations, target slew<=2.5rad/s, max total motor torque7.5Nm, no external wrench, controller-buffer reset isolation. Independent NumPy/USD gravity calculation agrees within3.92e-5Nm at the checked real simulated state. Smoke tests are untrained and do not demonstrate successful load transfer.

Training:64 environments, GPU1,1500 fresh PPO updates. Profile loadshift; experiment g1_walk_v21_loadshift_plusx. Log /tmp/humanoid_g1_walk_v21_loadshift_training.log. Judge learned hold/transfer success from original starts, not endpoint-only support or reward totals across tasks.
