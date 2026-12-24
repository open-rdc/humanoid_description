"""Verify v21 actor transfer and real loaded alternating events before learning."""
from pathlib import Path
import sys,json,runpy,traceback,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/four_step_validation';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','fourstep','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/two_step_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='two_step_validation_environment');app=ns['simulation_app']
import torch
from humanoid_four_step_task import initialize_four_step_actor
report={'scope':'Transferred deterministic v22 actor with counter/time feature rescaling, no PPO updates. Same original16 grounded starts,6s episodes,four-step terminal objective. Pre-training smoke test, not a learning result.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=6.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v22_twostep_plusx/2026-11-25_14-39-42_260448/model_1499.pt'
 critic=runner.alg.policy.critic[0].weight.detach().clone();initialize_four_step_actor(runner,source,ns['USD_PATH']);torch.testing.assert_close(runner.alg.policy.critic[0].weight,critic);assert runner.current_learning_iteration==0
 policy=runner.get_inference_policy(device=env.device)
 old=copy.deepcopy(runner.alg.policy.actor);linear=torch.nn.Linear(67,old[0].out_features).to(env.device)
 with torch.no_grad():linear.weight.copy_(old[0].weight);linear.weight[:,62].div_(2.);linear.weight[:,56].div_(1.5);linear.bias.copy_(old[0].bias)
 old[0]=linear
 def restore():
  env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 restore();obs=wrapped.get_observations();assert obs['policy'].shape==(16,67)
 mapped=obs['policy'].clone();mapped[:,62]*=2.;mapped[:,56]*=1.5
 with torch.no_grad():torch.testing.assert_close(policy(obs),old(mapped),atol=1e-6,rtol=1e-5)
 expected=task.tensors['root_state'].clone();expected[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected,atol=1e-5,rtol=1e-5)
 for _ in range(5):
  _,reward,done,_=wrapped.step(torch.zeros(16,6,device=env.device));assert torch.isfinite(reward).all() and not done.any() and not task.step_count.any()
 restore();obs=wrapped.get_observations();active=np.ones(16,dtype=bool);rows=[[] for _ in range(16)];peak=0.;max_slew=0.;event_count=0
 keys=['height_m','tilt_deg','height_fail','tilt_fail','knee_fail','forward_distance_m','twostep_count','twostep_loaded_event','twostep_landed_side','twostep_receiving_hold_s','twostep_post_second_hold_s','twostep_success_event']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 keys += [f'joint/{name}/torque_nm' for name in ns['CONTROLLED_JOINTS']]
 for _ in range(360):
  prev=env._joint_targets.clone();old_count=task.step_count.clone();old_side=task.last_side.clone();old_len=env.episode_length_buf.clone()
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  live=torch.tensor(active,device=env.device);ongoing=live&~done.bool()
  if ongoing.any():max_slew=max(max_slew,float((env._joint_targets[ongoing]-prev[ongoing]).abs().max()))
  assert max_slew<=2.5/60+1e-5
  snap=env._eval_snapshot;event=snap['twostep_loaded_event']&live;event_count+=int(event.sum())
  if event.any():
   assert (snap['twostep_receiving_hold_s'][event]>=.05-1e-6).all()
   assert (snap['twostep_count'][event]==old_count[event]+1).all()
   assert ((old_side[event]<0)|(snap['twostep_landed_side'][event]!=old_side[event])).all()
   assert not done[event].any()
   torch.testing.assert_close(env.episode_length_buf[event],old_len[event]+1)
   for side in (0,1):
    mask=event&(snap['twostep_landed_side']==side)
    own=snap[f'foot/{side}/normal_force_z_n'];total=own+snap[f'foot/{1-side}/normal_force_z_n']
    assert (own[mask]>=.35*task.total_weight).all() and (own[mask]/total[mask].clamp(min=1)>=.4).all()
    assert (snap[f'foot/{side}/slip_m_s'][mask]<=.06).all()
  success=snap['twostep_success_event']&live
  if success.any():assert (snap['twostep_count'][success]>=4).all() and (snap['twostep_post_second_hold_s'][success]>=.1-1e-6).all() and done[success].all()
  values=torch.stack([snap[k].float() for k in keys],1).cpu().numpy()
  for i in range(16):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,samples in enumerate(rows):
  peak=max(peak,max(abs(x[f'joint/{n}/torque_nm']) for x in samples for n in ns['CONTROLLED_JOINTS']));assert peak<=7.5001
  report['cases'].append({'state_index':i,'duration_s':len(samples)/60,'loaded_steps':samples[-1]['twostep_count'],'four_step_success':bool(samples[-1]['twostep_success_event']),'samples':samples})
 restore();assert not task.receiving_best.any() and not task.step_count.any() and not task.controller.ff.any() and not task.two_hold.any() and (task.last_side==-1).all()
 report.update(passed=True,observation_shape=[16,67],actor_prefix_output_preserved=True,critic_optimizer_fresh=True,max_torque_nm=peak,max_target_step_rad=max_slew,loaded_step_events=event_count,four_step_successes=sum(c['four_step_success'] for c in report['cases']),external_support=False,reset_isolation=True)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('FOUR STEP VALIDATION PASSED',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
