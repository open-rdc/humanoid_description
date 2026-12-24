v27 line tracking / 2026-11-27
Baseline: v26 16-start60s test median41.54s,max51.28s,max7.36m;0 reached60s.15 knee-contact terminations,1 height termination. Lateral drift median0.645m. Source direction information lacked absolute line offset and yaw error.
Initialize v26 actor and noise; append3 zero-weight actor inputs for lateral offset,sin(yaw error),cos(yaw error).69->72 observations. Original elapsed/6 feature capped at20/6 beyond20s to avoid growing old clock inputs. Prefix and action output through20s retained before learning; critic/optimizer fresh.
Keep target0.12m/s,model,actuators,friction,mechanics,control limits and loaded-step criteria. Add bounded line-offset/yaw costs and a quadratic slip cost weighted by measured normal load/body weight. Swing feet with zero load incur no added slip cost. Existing v26 forward/velocity rewards remain, discouraging standing still.
New run1500 updates:500 at20s,500 at40s,500 at60s. No external support. Old v24/v25/v26 runs are preserved. This is a learning experiment; improvement requires evaluation after completion.
Run: bash experiments/g1_walk_v27_line_plusx/train.sh
Log: /tmp/humanoid_g1_walk_v27_line_training.log
