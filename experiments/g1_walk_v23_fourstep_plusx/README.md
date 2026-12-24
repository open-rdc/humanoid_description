# v23: continue v22 for four loaded alternating steps

The original v22 checkpoint is retained unchanged. A separate16-start replay found one case with four alternating forward touchdown candidates, but no case with three confirmed receiving-load steps under the independent uncapped observer. One case met the original two-step support success and terminated normally, which censors its third-step potential. See logs/diagnostics/v22_three_steps/report.json and four_touch_side_view.mp4. Forward foot touches and load-confirmed steps are reported separately.

## Narrow change

Continue the v22 task to four loaded alternating steps. Extend the episode from4 to6s. Do not terminate at two or three steps; require the same100ms receiving support after the fourth. Preserve the model, motor curve and total7.5Nm cap, gains60/0.2, action scales(0.6,0.6,0.25,0.25,0.25,0.25), filters/slew, motor gravity feedforward/load feedback, original grounded bank,4mm clearance criterion and existing slip/posture costs. No extra friction or penalty changes are introduced.

Keep all v22 touchdown/receiving proof:>=50ms air,>=4mm peak clearance,>=33ms supported clear air,<=2cm stance slip per swing,>=1cm foot advance,>=5mm torso advance, lead>=-5mm, safe posture/height. Each landing needs50 consecutive ms of receiving contact, >=35% body weight and>=40% total foot load, receiving speed<=0.06m/s; cancel on contact loss, pending age>250ms or pending receiving slide>1cm. Steps must alternate.

First loaded step+1; second/third/fourth+2 each. Fourth-stance support success+4. Add only a bounded receiving-progress credit of at most+0.15 per expected step, based on new best receiving-load/low-slip quality during a valid pending landing. Failed/restarted landing candidates do not reset this best-quality budget; only a confirmed step resets it for the next step. Thus repeated contact attempts cannot collect an unbounded stream. Physical failure-2 and unsuccessful timeout-0.5 remain.

This is a four-step curriculum, not proof of sustained walking.

## Preserve the actor

Keep67 observations and the v22 actor/noise. Normalize count by4 instead of2 and episode time by6 instead of4. At migration from v22, multiply first-layer input column62 by2 and column56 by1.5. This preserves the same actor output for corresponding time/count states through the first two steps. Inputs for later steps are new territory. Do not keep the v22 post-second support clock: the terminal support clock remains zero until the fourth step. Critic, optimizer and PPO update count start fresh. Replay/resume use the same final mean Tanh.

## Validation / run

230 unit tests pass, including no early termination at two/three steps, four-step terminal dwell, normalized feature positions, actor output equivalence under feature rescaling, preserved action noise, fresh critic, and receiving-quality contact/load/slip conditions. Physics validation is saved to logs/diagnostics/four_step_validation/report.json:16 original grounded starts, no PPO updates, matching migrated actor output, no false steps under zero actions, real alternating receiving-load events, continuous episode state at landings, finite observations/rewards, target slew<=2.5rad/s, motor torque<=7.5Nm, no external support and reset isolation. Any source-actor outcomes are pre-training measurements.

Train64 environments on GPU1 for1500 new updates from v22 model_1499.pt. Separate profile fourstep; log /tmp/humanoid_g1_walk_v23_fourstep_training.log. Source path, SHA256 and imported noise are saved in run metadata. Evaluate loaded steps, receiving-foot slip and support stability, not merely touchdown count or cross-task reward totals.
