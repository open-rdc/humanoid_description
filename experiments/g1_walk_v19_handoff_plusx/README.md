# v19: supported handoff before next-foot lift

This is a short curriculum task, not continuous walking. Keep the approved v17 model, grounded 16-state reset bank, mass/COM, 7.5 Nm actuator limit, motor curve, gains, action scale/filter/slew and joint limits. No external support during rollout and no forward lean. Do not use v18 extra overspeed, lateral drift, support-height or descent penalties.

## Diagnosis

From v17's noiseless 16-start trajectories, all 16 first transfer confirmations occurred after the opposite foot was already airborne. In 8/16, the receiving knee reached the 7.5 Nm torque cap within the next 100 ms. About 75% of executed action components were at clipping limits in that archived evaluation. These observations do not establish torque as the sole cause: the earlier loaded-knee target guard did not materially improve survival.

See logs/diagnostics/handoff_validation/v17_transition_analysis.json and logs/diagnostics/v17_fall_direction/report.json.

## Task

A first forward touchdown must still meet the v17 air, clearance, advance, lead and safety conditions. Confirm handoff only while both feet remain in contact, receiving load >=55% body weight, receiving share >=65%, receiving contact-point speed <=0.06 m/s, waist >=0.28 m, tilt <25 degrees and downward root speed no worse than -0.10 m/s, for 100 consecutive ms. Then flip the swing goal without changing root/joints/controller state. Require a genuine forward first step (the inherited >=1 cm advance / <=1.5 cm stance slip / >=50 ms supported clear air proof), then 50 consecutive ms with the new swing foot airborne at >=8 mm clearance and the receiving stance still meeting the stable load/height/slip conditions.

Successful supported next lift terminates this curriculum episode and gets +3 once. Physical failure and 4 s timeout still terminate. This is not proof of a second landing or sustained walking. Positive, bounded progress credits pay only new best double-contact hold and supported next-air durations (+0.5 each at most per episode). Existing transfer-quality shaping is restricted to stable double contact. Inherit v17 costs; add no new penalty terms.

56 observations: v17's 54, with the handoff timer normalized over 100 ms, plus handoff stage and supported next-air timer. Mirror rule preserves the two scalar additions. Added actor input columns start at zero. Critic, optimizer and PPO counter start fresh.

## Actor initialization comparison

Matched 16 starts each, no learning, final actor outputs multiplied by 1.0 / 0.5 / 0.3 (equivalent to scaling its final affine layer):

| Initial gain | Mean duration s | Mean clipped action fraction | Handoffs / next lifts |
|---|---:|---:|---:|
| 1.0 | 0.914 | 0.776 | 0 / 0 |
| 0.5 | 0.960 | 0.563 | 0 / 0 |
| 0.3 | 0.933 | 0.235 | 0 / 0 |

Choose 0.3 for less saturated exploration, not because it already walks better. Reuse v17 representation and scale only the final actor linear layer's weight/bias at initialization; preserve output noise and the physical action mapping/limits. See logs/diagnostics/handoff_initialization/report.json. Diagnostics explicitly request gain 1 before applying each test factor.

## Validation and training

192 tests cover the full contact/hold/next-lift sequence, premature liftoff rejection, falling-waist rejection, observation symmetry and actor migration/scaling with a fresh critic. Physics smoke report: logs/diagnostics/handoff_validation/report.json (16 original starts, finite rewards/observations, exact bank restore, no premature transition, no external support, torque <=7.5 Nm). Old-policy smoke success is not a training result.

Train 64 environments on GPU 1 for 1500 new PPO updates, initialized from v17 model_1499.pt. Logging profile: handoff; experiment: g1_walk_v19_handoff_plusx.
