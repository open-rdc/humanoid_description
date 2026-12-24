"""Runtime smoke: v24 actor, v26 reward, original model and grounded bank."""
from pathlib import Path
import sys,runpy,json
ROOT=Path(__file__).resolve().parents[1]
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','sustain','--straight_walk','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/v26_smoke_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='straight_smoke');app=ns['simulation_app']
import torch
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=8.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 from humanoid_sustain_task import initialize_sustain_actor
 from humanoid_straight_walk_task import StraightWalkTask
 assert isinstance(env._landing_task,StraightWalkTask) and not env.robot.is_fixed_base
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v24_sustain_plusx/2026-11-26_14-07-41_782895/model_1499.pt'
 initialize_sustain_actor(runner,source,ns['USD_PATH']);policy=runner.get_inference_policy(device=env.device)
 ids=torch.arange(16,device=env.device);env._reset_idx(ids);env._landing_task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 obs=wrapped.get_observations();peak=0.
 for _ in range(120):
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert obs['policy'].shape==(16,69) and torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not env.robot.permanent_wrench_composer.active
  assert all(torch.isfinite(v) for k,v in env.extras['log'].items() if k.startswith('Straight/'))
  peak=max(peak,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()))
 assert peak<=7.5001
 out=ROOT/'logs/diagnostics/v26_straight_smoke';out.mkdir(parents=True,exist_ok=True)
 report={'passed':True,'steps':120,'num_envs':16,'observation_space':69,'external_support':False,'max_torque_nm':peak,'scope':'Runtime smoke using v24 actor; not a trained v26 result.'}
 (out/'report.json').write_text(json.dumps(report,indent=2));print('STRAIGHT SMOKE PASSED',report,flush=True);env.close()
finally:app.close()
