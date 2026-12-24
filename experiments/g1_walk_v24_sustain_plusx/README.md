# v24: preserve v23 and continue for6 seconds

## Baseline before learning

scripts/diagnose_humanoid_v23_continuation.py evaluates the unmodified deterministic v23 actor and its original67 observations/control, changing ONLY goal-success termination. Physical failures and the6s time limit remain. A separate uncapped observer measures extra loaded steps without affecting the policy. All16 original grounded starts are used. Best case:7 loaded alternating steps, about34cm maximum safe torso advance, followed by failure at about1.92s. No6s continuation was demonstrated. Save this comparison in logs/diagnostics/v24_continuation_baseline/report.json. This is distinct from the original goal-terminated v23 runs.

## Continuation training

Remove goal-triggered reset. Keep v23's model/mass/COM, physical joint limits, DC motor curve and combined7.5Nm torque cap, gains60/0.2, action scales(0.6,0.6,0.25,0.25,0.25,0.25), filter0.35, slew2.5rad/s, motor static gravity feedforward and bounded load feedback. Use the same original grounded bank; no endpoint or mid-episode root/joint teleport.

Loaded alternating step detection continues beyond four using the same air/clearance/advance/support/slip/receiving-dwell conditions. Successful new receiving steps keep updating the requested support side. The practical counter limit10000 cannot be reached in6s under the existing50ms air/50ms receiving requirements. Episodes end only at physical failure or the6s timeout.

Preserve all v23 rate costs/rewards and loaded-step credits (+1 first,+2 later). Preserve the four-step/100ms receiving-support milestone as +4 ONCE per episode, without termination. A latched flag prevents per-frame or repeated-hold farming. No new rate reward or penalty stack is introduced. The old -0.5 unsuccessful-timeout cost is refunded only when the full6s horizon is reached without physical failure and with>=4 loaded steps. Physical failure-2 remains. Reaching a milestone or surviving6s does not prove stable walking; evaluate forward displacement and slip as well.

## Actor/observations

Keep the v23 prefix67 unchanged, including count/4 capped at1 and elapsed/6. Add count/12 capped at1 and a milestone-paid flag, giving69 observations. Add two zero first-layer columns when copying the v23 actor/noise; this preserves source outputs for corresponding prefix states. Keep the mean Tanh. Critic, optimizer and PPO counter start fresh. Source checkpoint and SHA256 are recorded; v23 remains unchanged in its own run.

## Verification

236 tests pass, including six loaded steps without goal termination, exactly one milestone payment after repeated/re-entered support, observation prefix preservation, symmetry/TensorDict handling and actor/noise transfer with a fresh critic. Physics validation: logs/diagnostics/sustain_validation/report.json,16 original starts,no PPO updates. It confirms69 observations, matching source actor outputs, no false standing steps, real alternating loaded events, no reset at milestones, finite rewards, motor torque<=7.5Nm, target slew<=2.5rad/s, no external support and reset isolation. No horizon completion occurred in this pre-training smoke test.

Train64 environments on GPU1 for1500 new PPO updates from v23 model_1499.pt. Profile sustain; log /tmp/humanoid_g1_walk_v24_sustain_training.log. Compare all16 original initial states against the termination-only baseline: duration, loaded steps, forward distance, contact slip and physical-failure reasons.
