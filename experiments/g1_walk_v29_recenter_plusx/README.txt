v29 recenter walking /2026-11-30
Problem:in matched v27/v28 screening13/16 v28 cases survived120s vs11/16 v27,but paired8 survivor cases had median final absolute lateral offset1.796m vs0.434m. Existing line-offset penalties saturate at0.3m and0.6m; their combined cost cannot distinguish larger offsets. This is a plausible reward limitation,not proven sole cause of drift.
Start from v27 actor/noise because it was straighter,with fresh critic/optimizer. Keep model,motor,6 action scales,72 observation count,forward target0.12m/s,physical termination criteria,loaded-step rewards,and slip costs. Retain v28 mild material/reset variation in half the64 environments; half nominal. No external support or manual motor correction.
Replace two capped offset costs with0.8*SmoothL1(offset/0.10):quadratic near zero,linear unbounded tail. Replace zero-lateral-speed penalty with tracking an inward reference vy=clamp(-0.4*offset,+/-0.03)m/s. Replace strong fixed-heading cost with tracking atan2(vy_ref,0.12),bounded to about14degrees. These are reward targets only. Preserve the mild original cosine heading cost and forward rewards.
Extend line-offset observation range from+/-0.9m to+/-3m,unchanged within original range. Actor weights and noise copy exactly at initialization; no extra input dimensions. Reference and costs are left/right symmetric. No extra survival reward.
500 updates at30s,500 at60s,500 at120s:1500 new updates. Earlier horizons allow centering to be learned before long rollout drift.
Risk:stronger offset costs may reduce forward progress or increase early terminations. Evaluate speed,falls,line offset and slip after training,not reward alone. v27/v28 preserved.
Run:bash experiments/g1_walk_v29_recenter_plusx/train.sh
Log:/tmp/humanoid_g1_walk_v29_recenter_training.log
