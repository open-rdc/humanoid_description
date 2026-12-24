"""Physics smoke test of v20 using the v17 actor, with no new training claim."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/diagnostics/compact_validation';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','compact','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/handoff_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='handoff_validation_environment');app=ns['simulation_app']
import torch
from humanoid_compact_handoff_task import initialize_compact_actor
report={'initial_actor_head_scale':0.,'bounded_actor_mean':True,'scope':'V17 hidden features with a fresh zero compact mean head, independent std=0.5 action noise, original 16 grounded states. Physics safety/gating validation, not a learning result.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/2026-11-24_03-07-02_353800/model_1499.pt'
 initialize_compact_actor(runner,source,ns['USD_PATH']);policy=runner.get_inference_policy(device=env.device)
 def restore():
  env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 restore();expected=task.tensors['root_state'].clone();expected[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected,atol=1e-5,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 assert wrapped.get_observations()['policy'].shape==(16,56)
 for _ in range(5):
  _,reward,done,_=wrapped.step(torch.zeros(16,6,device=env.device))
  assert torch.isfinite(reward).all() and not done.any() and not task.completed_steps.any()
 restore();obs=wrapped.get_observations();active=np.ones(16,dtype=bool);samples=[[] for _ in range(16)];peak_torque=0.;waiting=0
 keys=['height_m','tilt_deg','forward_distance_m','completed_steps','forward_completed_steps','height_fail','tilt_fail','knee_fail','handoff_event','handoff_complete','next_lift_supported_air_s','supported_next_lift_event','transfer_pending','transfer_load_ready','transfer_hold_s','compact_com_heel_margin_m','compact_capture_heel_margin_m','compact_com_vx_m_s','compact_com_catchup_progress']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 for step in range(240):
  old_goal=task.goal.clone();old_len=env.episode_length_buf.clone();old_count=task.completed_steps.clone()
  with torch.no_grad():
   mean=policy(obs);assert (mean.abs()<=1).all()
   action=mean+.5*torch.randn_like(mean)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not env.robot.permanent_wrench_composer.active
  peak_torque=max(peak_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert peak_torque<=7.5001
  snap=env._eval_snapshot;live=torch.tensor(active,device=env.device)
  event=snap['handoff_event']&live;success=snap['supported_next_lift_event']&live
  waiting+=int((snap['transfer_pending']&~snap['transfer_load_ready']&live).sum())
  if event.any():
   assert (snap['transfer_hold_s'][event]>=.1-1e-6).all()
   assert (snap['compact_com_heel_margin_m'][event]>=-.005-1e-5).all()
   assert (snap['compact_capture_heel_margin_m'][event]>=-.01-1e-5).all()
   assert (snap['compact_com_vx_m_s'][event]>=-.02-1e-5).all()
   assert (snap['foot/0/contact'][event]&snap['foot/1/contact'][event]).all()
   assert not done[event].any()
   torch.testing.assert_close(task.goal[event],1-old_goal[event])
   torch.testing.assert_close(task.completed_steps[event],old_count[event]+1)
   torch.testing.assert_close(env.episode_length_buf[event],old_len[event]+1)
  unchanged=live&~event&~done.bool()
  torch.testing.assert_close(task.goal[unchanged],old_goal[unchanged])
  if success.any():
   assert (snap['compact_com_heel_margin_m'][success]>=-.005-1e-5).all()
   assert (snap['compact_capture_heel_margin_m'][success]>=-.01-1e-5).all()
   assert done[success].all() and (snap['next_lift_supported_air_s'][success]>=.05-1e-6).all()
   assert (snap['forward_completed_steps'][success]>=1).all()
  values=torch.stack([snap[k].float() for k in keys],1).cpu().numpy()
  for i in range(16):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,rows in enumerate(samples):
  last=rows[-1];report['cases'].append({'state_index':i,'duration_s':len(rows)/60.,'handoffs':last['completed_steps'],'supported_next_lift':bool(last['supported_next_lift_event']),'samples':rows})
 report.update(passed=True,observation_shape=[16,56],max_torque_nm=peak_torque,support_during_rollout=False,
  waiting_frames=waiting,confirmed_handoffs=sum(c['handoffs'] for c in report['cases']),
  successful_next_lifts=sum(c['supported_next_lift'] for c in report['cases']),mean_duration_s=float(np.mean([c['duration_s'] for c in report['cases']])))
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('HANDOFF VALIDATION PASSED',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
