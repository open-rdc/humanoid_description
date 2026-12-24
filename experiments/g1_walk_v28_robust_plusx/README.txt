v28 robust same-speed walking / 2026-11-28
Objective: preserve v27 walking while increasing horizon and tolerance to small initial/material differences. Source v27 model_1499.pt,72 observations,actor/noise retained; critic and optimizer fresh. Model, motor, action limits, control and reward remain v27. Target forward speed0.12m/s.
1500 new updates:500 at60s,500 at90s,500 at120s. No external support; physical height/tilt/knee terminations retained.
64 environments: first32 nominal, last32 use robot shape friction factors0.9/1.1 (16each), initialized once and verified by PhysX readback. Ground material unchanged; with average combine, effective foot-ground friction changes by less than10%. Factors preserve original static/dynamic ratios and restitution. These material values are simulation assumptions,not measured hardware friction.
Perturbed half at reset:world-Z yaw uniform +/-1degree,horizontal initial velocity +/-0.01m/s,controlled joint velocity +/-0.02rad/s. Joint angles and root height unchanged. A world-Z rotation preserves every point height; no artificial drop or support. Original episode heading retained so yaw error remains observable. No repeated mid-episode external push. Single-env GUI replay is nominal for comparability.
Prior failure review:original60s test state5 was upright at44s(height0.332m,tilt8.4deg),then collapsed/backward within about1s and hit height termination at46.117s. This does not by itself identify a unique motor/contact cause.
Preflight:4 starts[0,3,5,15] x4 conditions(nominal,yaw+/-1degree,robot friction+/-10%,combined),120s. Results recorded separately in records/v27_robust_120s_20261128.
Tests:friction readback/restition preservation,yaw height invariance,reset position invariance,curriculum global iterations,existing line/sustain/forward tests.
Run:bash experiments/g1_walk_v28_robust_plusx/train.sh
Log:/tmp/humanoid_g1_walk_v28_robust_training.log
